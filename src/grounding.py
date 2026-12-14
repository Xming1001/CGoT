"""Link question mentions to the local KG vocabulary with an offline E5 model."""

from __future__ import annotations

import re
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from unicodedata import normalize


def _normalized(text):
    return " ".join(normalize("NFKC", text).casefold().replace("_", " ").split())


ARTICLES = {"a", "an", "the"}
LIGHT_VERBS = {"make", "take", "do"}


def relation_terms(text):
    """Content tokens from a relation label or one of its disjunctive aliases."""
    words = re.findall(r"[^\W_]+", _normalized(text))
    terms = [word for word in words if word not in ARTICLES]
    if len(terms) > 1 and terms[0] in LIGHT_VERBS:
        terms = terms[1:]
    return terms


def inflections(word):
    forms = {word}
    if len(word) > 3 and word.endswith("s"):
        forms.add(word[:-1])
    if len(word) > 4 and word.endswith("ed"):
        forms.update((word[:-1], word[:-2]))
    if len(word) > 5 and word.endswith("ing"):
        forms.update((word[:-3], word[:-3] + "e"))
    return forms


def same_terms(mention, alias):
    return len(mention) == len(alias) and all(inflections(left) & inflections(right) for left, right in zip(mention, alias))


def recover_explicit_pair_relations(index, graph, question):
    """Restore a shortened predicate when the full directed triple is explicit in the question."""
    if graph is None:
        return None, []
    text = _normalized(question)
    nodes = []
    repairs = []
    for node in graph["nodes"]:
        subject, object_ = node.get("subject"), node.get("object")
        mention = (node.get("mentions") or {}).get("relation") or node.get("relation")
        choices = set()
        if subject and object_ and mention:
            parts = tuple(map(_normalized, (subject, mention, object_)))
            raw_triple = " ".join(parts)
            if re.search(r"(?<!\w)" + re.escape(raw_triple) + r"(?!\w)", text):
                nodes.append(node)
                continue
            prefix = parts[1] + " "
            for fact in index.pairs.get((subject, object_), ()):
                relation = _normalized(fact.relation)
                if not relation.startswith(prefix):
                    continue
                triple = " ".join((parts[0], relation, parts[2]))
                if re.search(r"(?<!\w)" + re.escape(triple) + r"(?!\w)", text):
                    choices.add(fact.relation)
        if len(choices) == 1:
            relation, = choices
            repairs.append({"node": node["id"], "from": mention, "to": relation})
            node = {**node, "relation": relation, "mentions": {**(node.get("mentions") or {}), "relation": relation}}
        nodes.append(node)
    return ({**graph, "nodes": nodes} if repairs else graph), repairs


class Grounder:
    def __init__(self, index, model_path, device="cuda", *, batch_size=64):
        import torch
        from transformers import AutoModel, AutoTokenizer

        if batch_size < 1:
            raise ValueError("Grounding batch size must be positive")
        path = Path(model_path).expanduser()
        if not path.is_dir():
            raise FileNotFoundError(f"Expected a local E5 model directory: {path}")
        self.torch = torch
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModel.from_pretrained(path, local_files_only=True).to(self.device).eval()
        self.names = {
            "entity": tuple(sorted(set(index.entity_names))),
            "relation": tuple(sorted(set(index.relation_names))),
        }
        self.vectors = {}
        self.exact_matches = {}
        self.ranks = {domain: {} for domain in self.names}
        self.queries = {}
        self.relation_aliases = {
            name: [relation_terms(label) for label in re.split(r"\bor\b", _normalized(name))]
            for name in self.names["relation"]
        }
        for domain, names in self.names.items():
            exact = defaultdict(list)
            for name in names:
                exact[_normalized(name)].append(name)
            self.exact_matches[domain] = exact
            labels = [name.replace("_", " ") for name in names]
            self.vectors[domain] = torch.cat(list(self._encode_batches(labels, prefix="passage"))) if names else None

    def _encode_batches(self, texts, *, prefix):
        torch = self.torch
        context_length = min(self.tokenizer.model_max_length, self.model.config.max_position_embeddings)
        for offset in range(0, len(texts), self.batch_size):
            batch = [f"{prefix}: {text}" for text in texts[offset:offset + self.batch_size]]
            tokens = self.tokenizer(batch, padding=True, truncation=True, max_length=context_length, return_tensors="pt")
            tokens = {key: value.to(self.device) for key, value in tokens.items()}
            with torch.inference_mode():
                hidden = self.model(**tokens).last_hidden_state
                attention = tokens["attention_mask"].unsqueeze(-1)
                pooled = (hidden * attention).sum(dim=1) / attention.sum(dim=1).clamp_min(1)
                yield torch.nn.functional.normalize(pooled, p=2, dim=1)

    def _remember_queries(self, mentions):
        missing = sorted(set(mentions) - self.queries.keys())
        offset = 0
        for batch in self._encode_batches(missing, prefix="query"):
            for mention, vector in zip(missing[offset:offset + len(batch)], batch):
                self.queries[mention] = vector
            offset += len(batch)

    def _rank_mentions(self, domain, mentions, k):
        if not mentions:
            return
        names = self.names[domain]
        if not names:
            raise ValueError(f"Cannot ground mentions against an empty {domain} vocabulary")
        ranks = self.ranks[domain]
        required = min(k, len(names))
        requested = min(max(10, k), len(names))
        missing = sorted(mention for mention in mentions if len(ranks.get(mention, ())) < required)
        torch = self.torch
        for offset in range(0, len(missing), self.batch_size):
            batch = missing[offset:offset + self.batch_size]
            with torch.inference_mode():
                vectors = torch.stack([self.queries[mention] for mention in batch])
                similarities = vectors @ self.vectors[domain].T
                index_rows = similarities.topk(requested, dim=1).indices.tolist()
            for mention, index_row in zip(batch, index_rows):
                exact = self.exact_matches[domain].get(_normalized(mention), ())
                priority = sorted(exact, key=lambda name: (name != mention, name))
                if domain == "relation" and not priority:
                    terms = relation_terms(mention)
                    lexical = [
                        name for name, aliases in self.relation_aliases.items()
                        if terms and any(same_terms(terms, alias) for alias in aliases)
                    ]
                    if len(lexical) == 1:
                        priority = lexical
                dense = (names[index] for index in index_row)
                ranks[mention] = tuple(dict.fromkeys((*priority, *dense)))[:requested]

    def ground_graphs(self, graphs, entity_k, relation_k, *, all_pair_relations=False):
        """Return graph copies with ordered KG candidates in each grounded slot."""
        if entity_k < 1 or relation_k < 1:
            raise ValueError("Grounding K values must be positive")
        grounded = deepcopy(list(graphs))
        fields = (("subject", "entity", entity_k), ("object", "entity", entity_k), ("relation", "relation", relation_k))
        requests = []
        mentions = {domain: set() for domain in self.names}
        for graph in grounded:
            for node in graph["nodes"]:
                raw = node.get("mentions") or {}
                pair = bool((raw.get("subject") or node.get("subject")) and (raw.get("object") or node.get("object")))
                for field, domain, limit in fields:
                    if field == "relation" and all_pair_relations and pair:
                        node["relation_candidates"] = []
                        continue
                    value = raw.get(field) or node.get(field)
                    if isinstance(value, str) and value.strip():
                        mention = value.strip()
                        requests.append((node, field, domain, limit, mention))
                        mentions[domain].add(mention)

        self._remember_queries(mentions["entity"] | mentions["relation"])
        self._rank_mentions("entity", mentions["entity"], entity_k)
        self._rank_mentions("relation", mentions["relation"], relation_k)
        for node, field, domain, k, mention in requests:
            node[f"{field}_candidates"] = list(self.ranks[domain][mention][:k])
        return grounded
