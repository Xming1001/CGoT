"""Passive timeline projection and transactional graph edits."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, replace
from typing import get_args

from .schema import (
    NEG_INF, POS_INF, FoldedTripleBinding, QueryEdge, TemporalFact,
    TempRelType, TimeSpan, TimelineConstraint, format_day, parse_condition, parse_span, shift_years,
)


def _spans(edge: QueryEdge):
    return (s for b in edge.bindings for s in b.spans)


def _interval(lo, hi):
    # These are computed window limits, never evidence. An omitted limit is a
    # wildcard, not a claim about the source graph's spelling of open time.
    return TimeSpan(lo, hi, "*" if lo == NEG_INF else format_day(lo),
                    "*" if hi == POS_INF else format_day(hi))


def _union(spans):
    merged = []
    for span in sorted(spans, key=lambda s: (s.ts, s.te)):
        if merged and span.ts <= merged[-1].te:
            if span.te > merged[-1].te:
                merged[-1] = TimeSpan(merged[-1].ts, span.te, merged[-1].raw_ts, span.raw_te)
        else:
            merged.append(span)
    return merged


@dataclass
class Overlap:
    spans: list[TimeSpan] = field(default_factory=list)
    disjoint_days: int | None = None

    @property
    def relation(self):
        if self.disjoint_days is not None:
            return "DISJOINT" if self.disjoint_days else "EMPTY"
        if not self.spans:
            return "PENDING"
        positive = any(s.ts < s.te for s in self.spans)
        point = any(s.ts == s.te for s in self.spans)
        if positive and point:
            return "OVERLAP+MEETS"
        return "OVERLAP" if positive else "MEETS"

    def describe(self):
        if self.disjoint_days is not None:
            return f"EMPTY (DISJOINT gap={self.disjoint_days}d)" if self.disjoint_days else "EMPTY"
        if not self.spans:
            return "pending"
        def describe_span(s):
            if s.ts == s.te:
                return f"MEETS {s} (0d)"
            duration = "open" if s.ts == NEG_INF or s.te == POS_INF else f"{s.dur_days}d"
            return f"OVERLAP {s} ({duration})"
        return " | ".join(map(describe_span, self.spans))


@dataclass
class Topology:
    """Common intersection and connected union are independent projections."""
    common: Overlap
    components: list[TimeSpan]

    @property
    def gaps(self):
        return [b.ts - a.te for a, b in zip(self.components, self.components[1:])]


def _intersection(rows):
    # Each edge contributes a union of occurrences. Never fill the gaps between them.
    if not rows:
        return Overlap()
    if not all(rows):
        return Overlap([], 0)
    if len(rows) == 1:
        return Overlap(list(rows[0]))
    streams = [iter(row) for row in rows]
    current = [next(it) for it in streams]
    results, separation = [], None
    while True:
        start = max(current, key=lambda s: s.ts)
        lo = start.ts
        i = min(range(len(current)), key=lambda j: current[j].te)
        hi = current[i].te
        if lo <= hi:
            results.append(TimeSpan(lo, hi, start.raw_ts, current[i].raw_te))
        elif separation is None or lo - hi < separation:
            separation = lo - hi
        following = next(streams[i], None)
        if following is None:
            return Overlap(results, None if results else separation)
        current[i] = following


@dataclass
class ActiveWindow:
    # Strict lower/upper bounds apply to the entire fact. A relaxed or explicit
    # window only requires the fact to intersect the corresponding interval.
    min_start: int = NEG_INF
    max_end: int = POS_INF
    regions: list[TimeSpan] = field(default_factory=lambda: [_interval(NEG_INF, POS_INF)])
    anchors: list[tuple[str, str, int]] = field(default_factory=list)
    exact: dict[str, set[int]] = field(default_factory=dict)
    exact_pairs: set[tuple[int, int]] | None = None

    def require_offset(self, constraint, spans):
        self.require_offsets([constraint], spans)

    def require_offsets(self, constraints, spans):
        """Every alignment to the same reference must use the same occurrence."""
        allowed = {c.offset_endpoints[0]: set() for c in constraints}
        pairs = set()
        for span in spans:
            assignment = {}
            for constraint in constraints:
                endpoint, ref_endpoint = constraint.offset_endpoints
                anchor = getattr(span, ref_endpoint)
                if anchor in (NEG_INF, POS_INF):
                    break
                sign = -1 if constraint.ctype == "BEFORE" else 1
                if constraint.offset_days is not None:
                    day = anchor + sign * constraint.offset_days
                else:
                    day = shift_years(anchor, sign * constraint.offset_years)
                if not NEG_INF < day < POS_INF or assignment.setdefault(endpoint, day) != day:
                    break
            else:
                if len(assignment) == 2:
                    if assignment["ts"] > assignment["te"]:
                        continue
                    pairs.add((assignment["ts"], assignment["te"]))
                for endpoint, day in assignment.items():
                    allowed[endpoint].add(day)
        if len(allowed) == 2:
            self.exact_pairs = pairs if self.exact_pairs is None else self.exact_pairs & pairs
        for endpoint, dates in allowed.items():
            if endpoint in self.exact:
                dates.intersection_update(self.exact[endpoint])
            self.exact[endpoint] = dates
            if endpoint == "te":
                self.max_end = min(self.max_end, max(dates, default=NEG_INF))
            else:
                self.min_start = max(self.min_start, min(dates, default=POS_INF))

    @property
    def bounds(self):
        if not self.regions:
            return POS_INF, NEG_INF
        return self.regions[0].ts, self.regions[-1].te

    def allows(self, span: TimeSpan) -> bool:
        return (span.ts >= self.min_start and span.te <= self.max_end and
                (self.exact_pairs is None or (span.ts, span.te) in self.exact_pairs) and
                all(getattr(span, key) in days for key, days in self.exact.items()) and
                any(s.ts <= span.te and s.te >= span.ts for s in self.regions))

    def gaps(self, span):
        return [(ref, anchor - span.te if side == "before" else span.ts - anchor)
                for ref, side, anchor in self.anchors]

    def gap(self, span):
        return min((gap for _, gap in self.gaps(span)), default=None)

    def describe(self):
        if not self.regions:
            return "EMPTY"
        if self.exact_pairs is not None:
            pairs = sorted(self.exact_pairs)
            text = " | ".join(str(_interval(a, b)) for a, b in pairs[:4])
            return "paired = " + text + (f" | … ({len(pairs)} intervals)" if len(pairs) > 4 else "")
        parts = []
        for key, days in sorted(self.exact.items()):
            values = sorted(days)
            label = " | ".join(format_day(day) for day in values[:4])
            if len(values) > 4:
                label += f" | … ({len(values)} dates)"
            parts.append(f"{key} = {label}")
        if self.min_start > NEG_INF and "ts" not in self.exact:
            parts.append(f"ts >= {format_day(self.min_start)}")
        if self.max_end < POS_INF and "te" not in self.exact:
            parts.append(f"te <= {format_day(self.max_end)}")
        if len(self.regions) > 1 or self.bounds != (self.min_start, self.max_end):
            parts.append("overlap " + "|".join(map(str, self.regions)))
        return " & ".join(parts) or "all dates"

    def narrower_than(self, old):
        if self.min_start < old.min_start or self.max_end > old.max_end:
            return False
        if any(k not in self.exact or not self.exact[k] <= days for k, days in old.exact.items()):
            return False
        if old.exact_pairs is not None and (self.exact_pairs is None or not self.exact_pairs <= old.exact_pairs):
            return False
        if not all(any(o.ts <= r.ts and o.te >= r.te for o in old.regions)
                   for r in self.regions):
            return False
        return (self.exact != old.exact or self.exact_pairs != old.exact_pairs
                or (self.min_start, self.max_end) != (old.min_start, old.max_end)
                or [(r.ts, r.te) for r in self.regions] != [(r.ts, r.te) for r in old.regions])


def _constraint(spec, old=None):
    names = dict(type="ctype", target="target_edge", ref="ref_edge", group="group_edges",
                 mode="mode", t_min="t_min", t_max="t_max",
                 offset_days="offset_days", offset_years="offset_years",
                 target_endpoint="target_endpoint", ref_endpoint="ref_endpoint")
    fields = {attr: spec[key] for key, attr in names.items() if key in spec}
    if old is None:
        return TimelineConstraint(spec["id"], **fields)
    return replace(old, **fields)


@dataclass
class BiLayerEvidenceGraph:
    step: int
    question: str
    target_expr: str
    edges: dict[str, QueryEdge] = field(default_factory=dict)
    constraints: dict[str, TimelineConstraint] = field(default_factory=dict)
    evidence_cache: dict[str, dict[str, list[TemporalFact]]] = field(default_factory=dict)
    evidence_directions: dict[str, dict[str, str]] = field(default_factory=dict)
    timeline_enabled: bool = True

    @classmethod
    def from_init(cls, question, payload):
        graph = cls(0, question, payload["target"])
        for spec in payload["edges"]:
            graph._add(spec)
        for spec in payload.get("constraints", []):
            if spec["id"] in graph.constraints:
                raise ValueError("Duplicate constraint ID")
            graph.constraints[spec["id"]] = _constraint(spec)
        graph._check()
        return graph

    def _add(self, spec):
        key = spec["id"]
        if key in self.edges:
            raise ValueError("Duplicate edge ID")
        self.edges[key] = QueryEdge(key, spec["s"], spec["r"], spec["o"])

    def _check(self):
        if not self.edges or not isinstance(self.target_expr, str) or not self.target_expr.strip():
            raise ValueError("A graph needs edges and a target")
        live = {eid for eid, e in self.edges.items() if e.status != "PRUNED"}
        for e in self.edges.values():
            if not all(isinstance(value, str) and value.strip()
                       for value in (e.edge_id, e.subj, e.rel, e.obj)):
                raise ValueError("Incomplete edge")
        for c in self.constraints.values():
            if c.ctype not in get_args(TempRelType) or c.mode not in ("strict", "relaxed"):
                raise ValueError("Unknown temporal constraint or mode")
            c.validate_offset(self.question)
            if c.ctype == "OVERLAP":
                if (not isinstance(c.group_edges, list) or len(set(c.group_edges)) < 2
                        or not set(c.group_edges) <= live):
                    raise ValueError("OVERLAP needs a group of live edges")
            elif c.target_edge not in live:
                raise ValueError("Missing constraint target")
            elif c.ctype == "EXPLICIT_WINDOW":
                parse_span(c.t_min or "-inf", c.t_max or "+inf")
            elif c.ref_edge not in live or c.ref_edge == c.target_edge:
                raise ValueError("Missing or circular temporal reference")

    def timeline(self):
        if not self.timeline_enabled:
            return []
        return sorted(((k, b.subj, b.rel, b.obj, s) for k, e in self.edges.items()
                       if e.status in ("BOUND", "AMBIGUOUS")
                       for b in e.bindings for s in b.spans),
                      key=lambda row: (row[-1].ts, row[-1].te))

    def compute_group_overlap(self, group_edges):
        if not self.timeline_enabled:
            return Overlap()
        return _intersection([_union(_spans(self.edges[k])) for k in group_edges
                              if self.edges[k].status == "BOUND"])

    def compute_topology(self, group_edges=None):
        """Project all bound occurrences. An explicit selection must be fully bound."""
        if not self.timeline_enabled:
            raise ValueError("Timeline disabled")
        keys = ([k for k, e in self.edges.items() if e.status == "BOUND"]
                if group_edges is None else list(group_edges))
        if len(set(keys)) != len(keys) or any(
                k not in self.edges or self.edges[k].status != "BOUND" for k in keys):
            raise ValueError("Topology requires distinct bound edges")
        rows = [_union(_spans(self.edges[k])) for k in keys]
        components = rows[0] if len(rows) == 1 else _union(s for row in rows for s in row)
        return Topology(_intersection(rows), components)

    def describe_topology(self):
        keys = [k for k, e in self.edges.items() if e.status == "BOUND"]
        if not self.timeline_enabled or not keys:
            return ""
        topology = self.compute_topology(keys)
        parts = [f"Topology({','.join(keys)})"]
        if len(keys) > 1:
            parts.append(f"common={topology.common.relation}")
            if topology.common.disjoint_days:
                parts.append(f"gap={topology.common.disjoint_days}d")
        count = len(topology.components)
        parts.append(f"union={'CONNECTED' if count == 1 else 'DISCONNECTED'} components={count}")
        if count > 1:
            gaps = topology.gaps
            labels = ",".join(f"{days}d" for days in gaps[:3])
            parts.append("gaps=" + labels + (",…" if len(gaps) > 3 else ""))
        return " ".join(parts)

    def compute_active_window(self, edge_id):
        win = ActiveWindow()
        if not self.timeline_enabled:
            return win
        filters = []
        offsets = defaultdict(list)
        for c in self.constraints.values():
            if c.ctype == "OVERLAP":
                if edge_id in c.group_edges:
                    others = [k for k in c.group_edges if k != edge_id
                              and self.edges[k].status == "BOUND"]
                    if others:
                        filters.append(self.compute_group_overlap(others).spans)
                continue
            if c.target_edge != edge_id:
                continue
            if c.ctype == "EXPLICIT_WINDOW":
                limits = parse_span(c.t_min or "-inf", c.t_max or "+inf")
                filters.append([TimeSpan(limits.ts, limits.te, c.t_min or "*", c.t_max or "*")])
                continue
            ref = self.edges[c.ref_edge]
            if ref.status != "BOUND":
                continue
            if c.offset_days is not None or c.offset_years is not None:
                offsets[c.ref_edge].append(c)
                continue
            spans = list(_spans(ref))
            strict = c.mode == "strict"
            immediate = c.ctype.startswith("IMMEDIATELY_")
            if c.ctype.endswith("BEFORE"):
                anchor = min(s.ts for s in spans)
                if immediate:
                    win.anchors.append((c.ref_edge, "before", anchor))
                if strict or immediate:
                    win.max_end = min(win.max_end, anchor - int(strict))
                else:
                    filters.append([_interval(NEG_INF, max(s.ts for s in spans))])
            else:
                anchor = max(s.te for s in spans)
                if immediate:
                    win.anchors.append((c.ref_edge, "after", anchor))
                if strict or immediate:
                    win.min_start = max(win.min_start, anchor + int(strict))
                else:
                    filters.append([_interval(min(s.ts for s in spans), POS_INF)])
        for ref_key, constraints in offsets.items():
            win.require_offsets(constraints, _spans(self.edges[ref_key]))
        for key, days in win.exact.items():
            win.exact[key] = {day for day in days if win.min_start <= day <= win.max_end}
        if win.min_start > win.max_end or any(not days for days in win.exact.values()):
            win.regions = []
        else:
            filters.append([_interval(win.min_start, win.max_end)])
            win.regions = _intersection(filters).spans
            if win.exact_pairs is not None:
                win.exact_pairs = {(a, b) for a, b in win.exact_pairs
                                   if a in win.exact["ts"] and b in win.exact["te"]
                                   and any(r.ts <= b and r.te >= a for r in win.regions)}
                if not win.exact_pairs:
                    win.regions = []
        return win

    def describe_constraint(self, cid):
        c = self.constraints[cid]
        if c.ctype == "OVERLAP":
            if not all(self.edges[k].status == "BOUND" for k in c.group_edges):
                return f"{cid} OVERLAP({','.join(c.group_edges)}) pending"
            overlap = self.compute_group_overlap(c.group_edges)
            return f"{cid} OVERLAP({','.join(c.group_edges)}) = {overlap.describe()}"
        key = c.target_edge
        ref = f",{c.ref_edge}" if c.ctype != "EXPLICIT_WINDOW" else ""
        parts = f"{cid} {c.ctype}({key}{ref},{c.mode})"
        if c.offset_days is not None:
            parts += f" offset={c.offset_days}d"
        if c.offset_years is not None:
            parts += f" offset={c.offset_years}y"
        if c.offset_days is not None or c.offset_years is not None:
            target, anchor = c.offset_endpoints
            parts += f" ({key}.{target} vs {c.ref_edge}.{anchor})"
        if ref and self.edges[c.ref_edge].status != "BOUND":
            return parts + " pending"
        win = replace(self, constraints={cid: c}).compute_active_window(key)
        spans = list(_spans(self.edges[key]))
        if spans:
            n = sum(map(win.allows, spans))
            parts += " SATISFIED" if n == len(spans) else f" {n}/{len(spans)} satisfy"
        return parts + " " + win.describe()

    def _bind(self, edge, op):
        key = edge.edge_id
        cache = self.evidence_cache[key]
        if op["op"] == "bind_cands":
            handles = op["cand_ids"]
            if (not isinstance(handles, list) or not handles or len(set(handles)) != len(handles)
                    or any(not h.startswith("c") for h in handles)):
                raise ValueError("Use distinct candidate handles")
        elif op["op"] == "bind_group":
            handles = [op["group_id"]]
            if not handles[0].startswith("g"):
                raise ValueError("Expected a group handle")
        else:
            handles = ["slice_all"]
        match = parse_condition(op.get("t_cond"))
        triples = defaultdict(list)
        for h in handles:
            for f in cache[h]:
                if match(f.span):
                    triples[f.subj, f.rel, f.obj].append(f.span)
        if not triples:
            return replace(edge, bindings=[], status="EMPTY", notes="0 facts under filter")
        bindings = [FoldedTripleBinding(*triple, sorted(times, key=lambda s: (s.ts, s.te)))
                    for triple, times in triples.items()]
        first = bindings[0]
        variable = next((v for v in (edge.subj, edge.obj) if v.startswith("?")), None)
        subj, obj = first.subj, first.obj
        if variable:
            direction = self.evidence_directions[key][handles[0]]
            if direction == "in":
                subj = variable
            else:
                obj = variable
        # Keep the variable addressable while displaying the canonical predicate.
        relation_var = edge.rel if edge.rel.startswith("?") else edge.relation_variable
        return replace(edge, subj=subj, obj=obj, rel=first.rel, status="BOUND", relation_variable=relation_var,
                       bindings=bindings, notes=f"{sum(map(len, triples.values()))} facts")

    def evolve(self, ops):
        """Copy-on-write. The previous state (including handles) survives a failed op."""
        if not isinstance(ops, list) or not ops or len(self.evidence_cache) != 1:
            raise ValueError("One pending retrieval required")
        pending = next(iter(self.evidence_cache))
        graph = replace(self, step=self.step + 1, edges=self.edges.copy(),
                        constraints=self.constraints.copy(), evidence_cache={}, evidence_directions={})
        if not any(self.evidence_cache[pending].values()) and not self.edges[pending].bindings:
            graph.edges[pending] = replace(self.edges[pending], status="EMPTY", notes="0 facts")
        bound = False
        for op in ops:
            kind = op["op"]
            if kind == "add_edge":
                graph._add(op)
                continue
            if kind == "update_constraint":
                cid = op["id"]
                graph.constraints[cid] = _constraint(op, graph.constraints.get(cid))
                continue
            key = op["edge_id"]
            edge = graph.edges[key]
            if edge.status == "PRUNED":
                raise ValueError("Pruned edge")
            if kind in ("bind_group", "bind_cands", "bind_slice_all"):
                if key != pending or bound:
                    raise ValueError("Only the pending edge can be bound, once")
                graph.edges[key] = self._bind(self.edges[key], op)
                bound = True
            elif kind == "revise_edge":
                if key == pending and bound:
                    raise ValueError("A revision must precede binding")
                new = replace(edge, subj=op.get("s", edge.subj), rel=op.get("r", edge.rel),
                              obj=op.get("o", edge.obj),
                              relation_variable=None if "r" in op else edge.relation_variable)
                if (new.subj, new.rel, new.obj) != (edge.subj, edge.rel, edge.obj):
                    graph.edges[key] = replace(new, status="DRAFT", bindings=[], notes="revised")
            elif kind == "prune_entities":
                keep, exclude = set(op.get("keep", [])), set(op.get("exclude", []))
                def selected(b):
                    values = ({b.subj} if edge.subj.startswith("?") else
                              {b.obj} if edge.obj.startswith("?") else {b.subj, b.obj})
                    return (not keep or keep & values) and not exclude & values
                if not edge.bindings:
                    raise ValueError("Cannot prune an unbound edge")
                remaining = [b for b in edge.bindings if selected(b)]
                graph.edges[key] = replace(edge, bindings=remaining, notes="pruned",
                                           status="BOUND" if remaining else "EMPTY")
            elif kind == "drop_edge":
                graph.edges[key] = replace(edge, bindings=[], status="PRUNED", notes="dropped")
                for cid, c in list(graph.constraints.items()):
                    if c.ctype == "OVERLAP" and key in c.group_edges:
                        group = [x for x in c.group_edges if x != key]
                        if len(group) > 1:
                            graph.constraints[cid] = replace(c, group_edges=group)
                        else:
                            del graph.constraints[cid]
                    elif key in (c.target_edge, c.ref_edge):
                        del graph.constraints[cid]
            else:
                raise ValueError(f"Unknown graph edit {kind!r}")
        graph._check()
        return graph
