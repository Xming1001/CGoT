"""Vocabulary-only grounding, bidirectional fact indices and single-edge retrieval."""
from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from functools import lru_cache
from itertools import product
from weakref import proxy

from .prompts import MODES
from .schema import NEG_INF, POS_INF, parse_condition


def _tokens(text):
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold())


class _E5:
    """One encoder, two distinct FAISS vocabulary indices. No fact text is encoded."""

    def __init__(self, name, device, batch_size):
        import torch
        from transformers import AutoModel, AutoTokenizer
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device or "cpu")
        dtype = torch.float32
        if self.device.type == "cuda":
            with torch.cuda.device(self.device):
                if torch.cuda.is_bf16_supported(including_emulation=False):
                    dtype = torch.bfloat16
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).to(self.device, dtype=dtype).eval()

        # Share one cache across both vocabularies without keeping old encoders
        # alive. 131072 x 768 FP32 components occupy at most 384 MiB on the host.
        encoder = proxy(self)

        @lru_cache(maxsize=131072)
        def query(text):
            return encoder.encode([text], "query: ").copy()

        self.query = query

    def encode(self, words, prefix):
        import torch
        with torch.inference_mode():
            batch = self.tokenizer([prefix + word.replace("_", " ") for word in words],
                                   padding=True, truncation=True, max_length=512,
                                   return_tensors="pt").to(self.device)
            hidden = self.model(**batch).last_hidden_state.float()
            mask = batch["attention_mask"].unsqueeze(-1)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
            return torch.nn.functional.normalize(pooled, dim=1).cpu().numpy()


class _Vocabulary:
    def __init__(self, words, encoder):
        self.words = sorted(set(words))
        self.ids = {w: i for i, w in enumerate(self.words)}
        self.encoder = encoder
        self.exact, self.inverted = defaultdict(list), defaultdict(set)
        self.bags = []
        for i, w in enumerate(self.words):
            parts = _tokens(w)
            self.exact[" ".join(parts)].append(i)
            self.bags.append(set(parts))
            for t in self.bags[-1]:
                self.inverted[t].add(i)
        if encoder:
            import faiss
            self.index = faiss.IndexFlatIP(encoder.model.config.hidden_size)
            for start in range(0, len(self.words), encoder.batch_size):
                batch = self.words[start:start + encoder.batch_size]
                self.index.add(encoder.encode(batch, "passage: "))

    def rank(self, text, top_k=None, subset=None):
        parts = _tokens(text)
        bag = set(parts)
        exact = set(self.exact.get(" ".join(parts), ()))
        if subset is not None:
            candidates = {self.ids[w] for w in subset}
            if not candidates:
                return []
        else:
            candidates = exact.union(*(self.inverted.get(t, ()) for t in bag))
        query = None
        if self.encoder and parts and not text.startswith("?"):
            query = self.encoder.query(text)
            if subset is None:
                _, neighbors = self.index.search(query, min(top_k, len(self.words)))
                candidates.update(map(int, neighbors[0]))
        ids = sorted(candidates)
        dense = {}
        if query is not None and ids:
            import numpy as np
            # All lexically matching items are included, even outside dense top K.
            for start in range(0, len(ids), 4096):
                chunk = ids[start:start + 4096]
                vectors = self.index.reconstruct_batch(np.asarray(chunk, dtype=np.int64))
                dense.update(zip(chunk, (vectors @ query[0]).tolist()))

        def score(i):
            if i in exact:
                return 1.0
            other = self.bags[i]
            lex = len(bag & other) / max(1, len(bag | other))
            return 0.6 * dense[i] + 0.4 * lex if i in dense else lex

        rows = [(self.words[i], score(i)) for i in ids]
        return sorted(rows, key=lambda p: (-p[1], p[0] != text, p[0]))[:top_k]


class VocabGrounder:
    def __init__(self, entities, relations, *, model_name=None, device=None, batch_size=64):
        encoder = _E5(model_name, device, batch_size) if model_name else None
        self.entities = _Vocabulary(entities, encoder)
        self.relations = _Vocabulary(relations, encoder)
        # Release temporary indexing buffers before the rollout engine starts.
        # Keep E5 on its device. FAISS consumes only the normalized CPU vectors.
        if encoder is not None and encoder.device.type == "cuda":
            import torch
            with torch.cuda.device(encoder.device):
                torch.cuda.empty_cache()

    def ground_entity(self, mention, top_k=8):
        return self.entities.rank(mention, top_k=top_k)

    def rank_relations(self, rel_hint, candidate_rels):
        return self.relations.rank(rel_hint, subset=candidate_rels)


def _filters(payload):
    condition = payload.get("t_cond")
    filt = payload.get("t_filter")
    if isinstance(filt, dict):
        filt = [filt.get("t_min") or "-inf", filt.get("t_max") or "+inf"]
    if isinstance(filt, list) and len(filt) == 2:
        filt = f"overlap [{filt[0]}, {filt[1]}]"
    if isinstance(filt, str) and re.fullmatch(r"[+-]?\d+(-\d+){0,2}", filt):
        filt = f"overlap [{filt}, {filt}]"
    return tuple(parse_condition(v) for v in (condition, filt) if v is not None)


def _opposite(fact, direction):
    return fact.obj if direction == "out" else fact.subj


def _boundary_note(outside, window, direction):
    best = None
    for fact in outside:
        for region in window.regions:
            gap = max(region.ts - fact.span.te, fact.span.ts - region.te,
                      window.min_start - fact.span.ts, fact.span.te - window.max_end)
            if 0 < gap <= 31 and (best is None or gap < best[0]):
                best = (gap, fact)
    if best:
        gap, fact = best
        return f"Boundary note: {gap}d outside {fact.span} -> {_opposite(fact, direction)}"
    return ""


class HybridEngine:
    def __init__(self, facts, *, model_name=None, device=None, batch_size=64):
        self.pair_index = defaultdict(list)
        self.entity_rel_groups = defaultdict(lambda: defaultdict(list))
        relations = set()
        for f in facts:
            self.pair_index[frozenset((f.subj, f.obj))].append(f)
            self.entity_rel_groups[f.subj]["out", f.rel].append(f)
            self.entity_rel_groups[f.obj]["in", f.rel].append(f)
            relations.add(f.rel)
        for groups in self.entity_rel_groups.values():
            for group in groups.values():
                group.sort(key=self._time)
        for group in self.pair_index.values():
            group.sort(key=self._time)
        self.grounder = VocabGrounder(self.entity_rel_groups, relations, model_name=model_name,
                                      device=device, batch_size=batch_size)

    @staticmethod
    def _time(f):
        return f.span.ts, f.span.te, f.fact_id

    def lock_initial(self, graph):
        """The explicitly requested static ablation is the sole top-1 path."""
        for edge in graph.edges.values():
            for slot in ("subj", "obj"):
                mention = getattr(edge, slot)
                if not mention.startswith("?"):
                    candidates = self.grounder.ground_entity(mention, 1)
                    if candidates:
                        setattr(edge, slot, candidates[0][0])
            s, o = edge.subj, edge.obj
            if s.startswith("?") or o.startswith("?"):
                known, direction = (o, "in") if s.startswith("?") else (s, "out")
                relations = {r for d, r in self.entity_rel_groups.get(known, {}) if d == direction}
            else:
                relations = {f.rel for f in self.pair_index.get(frozenset((s, o)), ())
                             if f.subj == s and f.obj == o}
            ranked = self.grounder.rank_relations(edge.rel, relations)
            if ranked:
                edge.rel = ranked[0][0]

    def _pair(self, edge, static):
        k = 1 if static else 8
        left = self.grounder.ground_entity(edge.subj, k)
        right = self.grounder.ground_entity(edge.obj, k)
        for (s, ss), (o, os) in product(left, right):
            pairs = defaultdict(list)
            for f in self.pair_index.get(frozenset((s, o)), ()):
                pairs["out" if f.subj == s else "in", f.rel].append(f)
            for (direction, rel), facts in pairs.items():
                yield s, direction, rel, o, (ss + os) / 2, facts

    def _entity(self, edge, static):
        known, var = ((edge.obj, edge.subj) if edge.subj.startswith("?")
                      else (edge.subj, edge.obj))
        hits = ([(known, 1.0)] if known in self.entity_rel_groups else
                self.grounder.ground_entity(known, 1 if static else 5))
        for name, score in hits:
            for (direction, rel), facts in self.entity_rel_groups[name].items():
                yield name, direction, rel, var, score, facts

    def _slice_source(self, graph, edge, handle):
        key = edge.edge_id
        if handle is not None:
            if not handle.startswith("g"):
                raise ValueError("Expected a group handle for this edge")
            if handle not in graph.evidence_cache.get(key, {}):
                raise ValueError(f"group_id={handle} is not currently available on {key}. "
                                 "A group expires after evolve or another retrieval. Slice a canonical "
                                 "edge without group_id, or probe again before using a new handle.")
            return graph.evidence_cache[key][handle], graph.evidence_directions[key][handle]
        s, r, o = edge.subj, edge.rel, edge.obj
        if r not in self.grounder.relations.ids:
            raise ValueError("Slice with a group or a canonical relation")
        if s.startswith("?") or o.startswith("?"):
            known, direction = (o, "in") if s.startswith("?") else (s, "out")
            if known not in self.entity_rel_groups:
                raise ValueError("A canonical anchor is required")
            return self.entity_rel_groups[known].get((direction, r), []), direction
        if s not in self.entity_rel_groups or o not in self.entity_rel_groups:
            raise ValueError("Canonical endpoints are required")
        return [f for f in self.pair_index.get(frozenset((s, o)), [])
                if (f.subj, f.rel, f.obj) == (s, r, o)], "out"

    def retrieve(self, graph, payload, *, static=False):
        key, mode = payload["edge_id"], MODES.get(payload["mode"])
        if not isinstance(key, str) or key not in graph.edges or graph.edges[key].status == "PRUNED":
            raise ValueError(f"edge_id={key} must refer to a live edge in the current graph")
        edge = graph.edges[key]
        variables = sum(v.startswith("?") for v in (edge.subj, edge.obj))
        if variables == 2:
            raise ValueError("Probe or slice needs at least one known endpoint")
        window = graph.compute_active_window(key)
        filters = _filters(payload)

        def matches(f):
            return window.allows(f.span) and all(test(f.span) for test in filters)

        def frontier(f):
            return (window.gap(f.span) or 0, self._time(f))

        cache, directions = {}, {}
        lines = [f"Active Window: {window.describe()}"] if graph.timeline_enabled else []
        if mode == "slice":
            source, direction = self._slice_source(graph, edge, payload.get("group_id"))
            results = [f for f in source if matches(f)]
            orders = {"te_desc": lambda f: -f.span.te, "ts_asc": lambda f: f.span.ts,
                      "ts_desc": lambda f: -f.span.ts, "dur_desc": lambda f: -f.span.dur_days}
            order = payload.get("order")
            if order is not None and order not in orders:
                raise ValueError("Unknown timeline order")
            results.sort(key=orders.get(order, frontier))
            limit = payload.get("limit", 5)
            if type(limit) is not int or limit < 1:
                raise ValueError("Invalid slice limit")
            cache["slice_all"] = results
            directions["slice_all"] = direction
            lines.append(f"[slice_all] {len(results)} facts")
            for i, f in enumerate(results[:min(limit, 15)], 1):
                h = f"c{i}"
                cache[h], directions[h] = [f], direction
                gap = window.gap(f.span)
                duration = ("open" if f.span.ts == NEG_INF or f.span.te == POS_INF
                            else f"{f.span.dur_days}d")
                suffix = f" dur={duration}" if graph.timeline_enabled else ""
                if gap is not None:
                    suffix += f" gap={gap}d"
                lines.append(f"[{h}] {_opposite(f, direction)} {f.span}{suffix}")
            note = _boundary_note((f for f in source if not window.allows(f.span)), window, direction)
            if note:
                lines.append(note)
        elif mode == "probe":
            is_pair = variables == 0
            groups = list((self._pair if is_pair else self._entity)(edge, static))
            if static:
                direction = "in" if edge.subj.startswith("?") else "out"
                groups = [g for g in groups if g[1] == direction and g[2] == edge.rel]
            sims = dict(self.grounder.rank_relations(payload.get("hint") or edge.rel,
                                                     {g[2] for g in groups}))
            groups.sort(key=lambda g: (-(sims[g[2]] + g[4]), -sims[g[2]], g[0], g[2], g[1] == "in"))
            if static:
                groups = groups[:1]
            misses, previews_by_group = [], []
            for known, direction, rel, other, _, facts in groups:
                subset = [f for f in facts if matches(f)]
                note = _boundary_note((f for f in facts if not window.allows(f.span)), window, direction)
                if not subset:
                    if note:
                        misses.append(f"{known}/{rel} {note}")
                    continue
                if window.anchors:
                    subset.sort(key=frontier)
                handle = f"g{len(cache)+1}"
                cache[handle], directions[handle] = subset, direction
                left, right = (known, other) if direction == "out" else (other, known)
                n = len({_opposite(f, direction) for f in subset})
                start = min(subset, key=lambda f: f.span.ts).span.raw_ts
                end = max(subset, key=lambda f: f.span.te).span.raw_te
                lines.append(f"[{handle}] {direction.title()}: ({left}) --[{rel}]--> ({right})"
                             f" total={len(facts)} in_window={len(subset)} facts ({n} entities)"
                             f" [{start}..{end}]")
                if note:
                    lines.append(note)
                previews = []
                for f in subset[:3]:
                    name = "" if is_pair else _opposite(f, direction)
                    gap = window.gap(f.span)
                    previews.append(f"{name}{f.span}" + (f" gap={gap}d" if gap is not None else ""))
                previews_by_group.append(f"Preview {handle}: " + ", ".join(previews))
                if not is_pair and len(cache) == 6:
                    break
            if not cache:
                lines.append("EMPTY: 0 matching facts")
            else:
                lines.insert(int(graph.timeline_enabled), f"{len(cache)} groups")
            if misses:
                lines.append(misses[0])
            lines.extend(previews_by_group)
        else:
            raise ValueError("Unknown retrieval mode")
        # Commit only after a successful probe. Refinement invalidates previous handles.
        graph.evidence_cache = {key: cache}
        graph.evidence_directions = {key: directions}
        return lines
