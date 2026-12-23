"""Answer metrics, terminal evidence provenance and process rewards."""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from statistics import mean
from itertools import product

from .bi_layer_env import REPAIR_PENALTY
from .readout import readout, format_duration as _duration
from .schema import NEG_INF, POS_INF, TimeSpan, format_day

UNGROUNDED_GATE = 0.1
FALSE_REFUSAL_PENALTY = 0.10
SUCCESSFUL_REPAIR_PENALTY = 0.02

# Compare only complete interval pairs. A single date, entity or raw KG label
# must never be rewritten just because it contains a boundary value.
_OPEN_START = "0001-01-01t00:00:00.000000"
_OPEN_END = "9999-12-31t23:59:59.999999"
_DATE = r"[+-]?\d{4,}-\d\d-\d\d"
_PAIR = re.compile(
    rf"\(\s*(beginning of time|{re.escape(_OPEN_START)}|{_DATE})\s*,\s*"
    rf"(end of time|{re.escape(_OPEN_END)}|{_DATE})\s*\)"
)


def normalize(value):
    value = unicodedata.normalize("NFKC", str(value)).casefold().replace("_", " ")
    value = " ".join(value.split())
    if value.startswith("(") and (pair := _PAIR.fullmatch(value)):
        start, end = pair.groups()
        if start == _OPEN_START:
            start = "beginning of time"
        if end == _OPEN_END:
            end = "end of time"
        return f"({start}, {end})"
    if re.fullmatch(r"\d+(st|nd|rd|th)", value):
        return value[:-2]
    return value


def parse_answer(text, graph=None):
    if not text or not text.strip():
        return []
    text = text.strip()
    if text.casefold() == "null":
        return ["No Answer"]
    if text.startswith("[") and text.endswith("]"):
        try:
            values = json.loads(text)
            if isinstance(values, list) and all(type(v) in (str, int, float) for v in values):
                return [str(v) for v in values]
        except json.JSONDecodeError:
            pass
    if "\n" in text or ";" in text:
        return [x.strip() for x in re.split(r"[\n;]", text) if x.strip()]
    if re.fullmatch(r"[\d,]+ days?", text):
        return [text]
    if "," in text and not text.startswith(("(", "[")) and not re.search(r"\d+ years?,", text):
        if graph and any(normalize(text) in (normalize(b.subj), normalize(b.obj))
                         for e in graph.edges.values() for b in e.bindings):
            return [text]
        return [x.strip() for x in text.split(",") if x.strip()]
    return [text]


def _answer_key(value):
    text = normalize(value)
    return "no answer" if text == "null" else text


def is_refusal(values):
    return len(values) == 1 and _answer_key(values[0]) == "no answer"


def metrics(predictions, answers):
    pred = [_answer_key(p) for p in predictions]
    p, g = set(pred), set(map(_answer_key, answers))
    hits = float(bool(pred) and pred[0] in g)
    exact = float(bool(g) and p == g)
    f1 = 2 * len(p & g) / max(1, len(p) + len(g))
    return {"hits_at_1": hits, "exact_set_em": exact, "f1": f1}


def _values(span):
    start = "beginning of time" if span.ts == NEG_INF else span.raw_ts
    end = "end of time" if span.te == POS_INF else span.raw_te
    values = {start, end, span.raw_ts, span.raw_te, f"{start} and {end}", f"{start} to {end}",
              f"{end} - {start}", f"({start}, {end})", str(span),
              f"[{start}, {end}]", f"{start} .. {end}"}
    for endpoint in (span.ts, span.te):
        if endpoint not in (NEG_INF, POS_INF):
            day = format_day(endpoint)
            values.update([day, day.rsplit("-", 1)[0], day.rsplit("-", 2)[0]])
    if span.ts != NEG_INF and span.te != POS_INF:
        values.update([str(span.dur_days), f"{span.dur_days} days", f"{span.dur_days:,} days", _duration(span.dur_days)])
    else:
        values.add("forever")
    return values


def _edge_order(graph, edges):
    """Recover the named event order from bound triples, never from event labels."""
    question = normalize(graph.question)

    def position(edge):
        offsets = []
        for b in edge.bindings:
            for text in (f"{b.subj} {b.rel} {b.obj}", b.subj, b.obj):
                pos = question.find(normalize(text))
                if pos >= 0:
                    offsets.append(pos)
                    break
        return min(offsets, default=len(question))

    return sorted(edges, key=position)


def _semantic_operation(graph, kind):
    """Post-answer verifier only. Never construct or modify a policy action."""
    if kind:
        return kind
    expr = normalize(graph.target_expr)
    q = normalize(graph.question)
    if "rank" in expr or "rank" in q:
        if "duration" in expr or "duration" in q:
            return "duration_compare"
        if "end time" in q or re.search(r"\b(te|end|ending)\b", expr):
            return "rank_end_time"
        if "start time" in q or re.search(r"\b(ts|start|beginning)\b", expr):
            return "rank_start_time"
        return "unknown_rank"
    if re.search(r"\b(union|intersection|average|sum)\b", expr):
        return re.search(r"\b(union|intersection|average|sum)\b", expr)[1]
    if "total duration" in q or "total duration" in expr:
        return "sum"
    if "average duration" in q:
        return "average"
    return None


def _component_witness(operation, span_lists, value):
    """One possible occurrence per named event. Never fill gaps in a disconnected union."""
    from .bi_layer_graph import _union
    # The verifier is existential over independently bound event occurrences.
    # Coalesce duplicate projection coordinates before considering combinations.
    for spans in product(*span_lists):
        left = max(spans, key=lambda s: s.ts)
        right = min(spans, key=lambda s: s.te)
        if operation == "union":
            merged = _union(spans)
            if len(merged) != 1:
                continue
            interval = merged[0]
        elif left.ts <= right.te:
            interval = TimeSpan(left.ts, right.te, left.raw_ts, right.raw_te)
        else:
            continue
        if value in {normalize(x) for x in _values(interval)}:
            return True
    return False


def _arithmetic_witness(operation, span_lists, value):
    """Check a rank or duration against actual observed occurrences, including ties."""
    ranks = operation in ("rank_start_time", "rank_end_time", "duration_compare")
    def mark(s):
        if operation == "rank_start_time":
            return s.ts
        if operation == "rank_end_time":
            return s.te
        return s.dur_days

    options = [{mark(s) for s in spans if operation in ("rank_start_time", "rank_end_time")
                or (s.ts != NEG_INF and s.te != POS_INF)} for spans in span_lists]
    if not all(options):
        return False
    if operation == "duration_compare" and len(options) == 2:
        return any(value == ("equals" if x == y else "longer" if x > y else "shorter")
                   for x, y in product(*options))
    if ranks:
        # Rank of the first named event, ascending with ties. Other events
        # contribute exactly one smaller/not-smaller vote each, not one per span.
        if value not in {str(i) for i in range(1, len(options) + 1)}:
            return False
        for first in options[0]:
            lo = 1 + sum(max(s) < first for s in options[1:])
            hi = 1 + sum(min(s) < first for s in options[1:])
            if lo <= int(value) <= hi:
                return True
        return False
    totals = {0}
    for choices in options:
        totals = {a + b for a in totals for b in choices}
    divisor = len(options) if operation == "average" else 1
    for total in totals:
        days = total // divisor
        if value in (_duration(days), str(days), f"{days} days", f"{total/divisor:g}"):
            return True
    return False


def _boolean_witness(graph, live, value):
    """Require an explicit comparison and verify all constraints on the same occurrences."""
    if not graph.constraints or not live or any(e.status != "BOUND" or not e.bindings for e in live):
        return False
    relevant = set()
    for c in graph.constraints.values():
        relevant.update(k for k in [c.target_edge, c.ref_edge, *c.group_edges] if k)
    if not relevant or not relevant <= {e.edge_id for e in live}:
        return False
    # Evaluate the actual conjunction, not the union of alternative windows.
    from dataclasses import replace
    from .schema import FoldedTripleBinding
    edges = [e for e in live if e.edge_id in relevant]
    choices = [set(s for b in e.bindings for s in b.spans) for e in edges]
    if not all(choices):
        return False
    for combination in product(*choices):
        selected = {e.edge_id: s for e, s in zip(edges, combination)}
        subset = dict(graph.edges)
        for key, s in selected.items():
            e = subset[key]
            subset[key] = replace(e, bindings=[FoldedTripleBinding(e.subj, e.rel, e.obj, [s])])
        scenario = replace(graph, edges=subset)
        if not all(scenario.compute_active_window(k).allows(s) for k, s in selected.items()):
            continue
        if any(c.ctype.startswith("IMMEDIATELY_") and (
                selected[c.target_edge].te != selected[c.ref_edge].ts if c.ctype.endswith("BEFORE")
                else selected[c.target_edge].ts != selected[c.ref_edge].te)
               for c in graph.constraints.values()):
            continue
        return value in ("yes", "true")
    return value in ("no", "false")


def interval_refusal(graph, operation, level):
    """Require a temporal contradiction on every joint binding of the named events."""
    from .bi_layer_graph import _union
    if not graph.timeline_enabled or operation not in ("intersection", "union", "duration"):
        return False
    live = [e for e in graph.edges.values() if e.status != "PRUNED"]
    if len(live) not in (2, 3) or len(live) != {"medium": 2, "complex": 3}.get(level, len(live)):
        return False
    if any(e.status != "BOUND" or len(e.bindings) != 1 for e in live):
        return False
    facts = [e.bindings[0] for e in live]
    if len({(b.subj, b.rel, b.obj) for b in facts}) != len(facts) or any(not b.spans for b in facts):
        return False
    if operation == "intersection":
        return graph.compute_group_overlap([e.edge_id for e in live]).disjoint_days is not None
    if operation == "duration":
        # Sharing only an endpoint is an intersection with no positive duration.
        return all(max(s.ts for s in spans) >= min(s.te for s in spans)
                   for spans in product(*(set(b.spans) for b in facts)))
    # A chain A--B--C may have no common date and still form a single union.
    return all(len(_union(spans)) > 1 for spans in product(*(set(b.spans) for b in facts)))


def grounded(predictions, graph, *, kind=None, level=None, readout_spec=None):
    """Require a witness using bound KG facts, never an answer label or hidden event list."""
    if graph is None or not predictions:
        return False
    if readout_spec is not None:
        # Replay the selected projection on the final graph, independent of
        # gold answers, question wording, and the truncated observation.
        try:
            if predictions != readout(graph, readout_spec):
                return False
        except ValueError:
            return False
        if not any(_answer_key(p) == "no answer" for p in predictions):
            return True
        # A refusal needs the requested operation and all its events. A
        # disconnected subset or an entity named "No Answer" is insufficient.
        op = readout_spec["op"]
        live_ids = {k for k, edge in graph.edges.items() if edge.status != "PRUNED"}
        return (is_refusal(predictions) and op in ("intersection", "union")
                and (kind is None or kind == op)
                and set(readout_spec.get("edges", ())) == live_ids
                and interval_refusal(graph, op, level))
    live = [e for e in graph.edges.values() if e.status != "PRUNED"]
    values = set(map(_answer_key, predictions))
    if "no answer" in values:
        if len(predictions) != 1:
            return False
        if kind in ("intersection", "union", "duration"):
            return interval_refusal(graph, kind, level)
        if any(e.status == "EMPTY" for e in live):
            return True
        return graph.timeline_enabled and any(
            c.ctype == "OVERLAP" and all(graph.edges[k].status == "BOUND" for k in c.group_edges)
            and graph.compute_group_overlap(c.group_edges).disjoint_days is not None
            for c in graph.constraints.values())
    if len(values) == 1 and values <= {"yes", "true", "no", "false"}:
        return graph.timeline_enabled and _boolean_witness(graph, live, next(iter(values)))
    operation = _semantic_operation(graph, kind)
    if operation in ("sum", "average", "duration_compare", "rank_start_time", "rank_end_time",
                     "union", "intersection", "duration", "unknown_rank"):
        required = {"medium": 2, "complex": 3}.get(level)
        if operation.startswith("rank_"):
            required = 3
        if (not graph.timeline_enabled or len(values) != 1 or len(live) < 2 or
                (required and len(live) != required) or operation == "unknown_rank"
                or any(e.status != "BOUND" for e in live)):
            return False
        ordered = _edge_order(graph, live)
        spans = [{s for b in e.bindings for s in b.spans} for e in ordered]
        if not all(spans):
            return False
        value = next(iter(values))
        if operation in ("union", "intersection", "duration"):
            return _component_witness(operation, spans, value)
        return _arithmetic_witness(operation, spans, value)
    evidence = set()
    for e in live:
        if e.status != "BOUND":
            continue
        for b in e.bindings:
            evidence.update([b.subj, b.obj, b.rel])
            for span in b.spans:
                evidence.update(_values(span))
    if graph.timeline_enabled:
        for c in graph.constraints.values():
            if c.ctype == "OVERLAP" and all(graph.edges[k].status == "BOUND" for k in c.group_edges):
                for span in graph.compute_group_overlap(c.group_edges).spans:
                    evidence.update(_values(span))
    return values <= set(map(normalize, evidence))


@dataclass(frozen=True)
class Reward:
    total: float
    outcome: float
    gate: float
    format: float
    progress: float
    penalty: float


def score(env, answers, *, kind=None, level=None, required_events=()):
    if env.error or env.graph is None:
        return Reward(-0.2, 0, UNGROUNDED_GATE, -0.2, 0, 0)
    predictions = parse_answer(env.answer, env.graph)
    false_refusal = is_refusal(predictions) and not is_refusal(answers)
    values = metrics(predictions, answers)
    outcome = values["f1" if len(set(map(normalize, answers))) > 1 else "exact_set_em"]
    gate = 1.0 if grounded(predictions, env.graph, kind=kind, level=level,
                           readout_spec=getattr(env, "readout_spec", None)) else UNGROUNDED_GATE
    if required_events and gate == 1.0:
        # A contradiction on unrelated events cannot justify a refusal.
        bound = tuple(sorted("|".join((b.subj, b.rel, b.obj, s.raw_ts, s.raw_te))
                             for e in env.graph.edges.values() if e.status == "BOUND"
                             for b in e.bindings for s in b.spans))
        if bound != required_events:
            gate = UNGROUNDED_GATE
    stats = env.stats
    penalty = 0.05 * stats.repeats
    repair_cost = SUCCESSFUL_REPAIR_PENALTY if outcome == 1.0 and gate == 1.0 else REPAIR_PENALTY
    penalty += repair_cost * stats.soft_errors
    if false_refusal:
        penalty += FALSE_REFUSAL_PENALTY
        progress = fmt = 0.0
    else:
        # Count only live evidence. Rebinding an edge cannot earn extra credit.
        bound_ids = {e.edge_id for e in env.graph.edges.values() if e.status == "BOUND" and e.bindings}
        gain = 0.10 * len(bound_ids) + 0.05 * min(stats.tightenings, stats.updates)
        progress = min(gain / max(1, stats.updates), 0.15)
        fmt = 0.05 * mean(stats.think_flags) if env.answer is not None and stats.think_flags else 0.0
    total = max(-0.2, min(1.2, outcome * gate + fmt + progress - penalty))
    return Reward(total, outcome, gate, fmt, progress, penalty)
