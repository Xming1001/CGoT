"""Symbolic answers over existing bindings only. No question, labels or KG lookup."""
from __future__ import annotations

from .bi_layer_graph import BiLayerEvidenceGraph, _union
from .schema import NEG_INF, POS_INF, date_parts, format_day


_COLUMNS = {"s": "subj", "r": "rel", "o": "obj"}
_OPTIONS = {
    "project": {"var", "field"},
    "endpoint": {"field", "format"},
    "duration": {"format"},
    "sum_duration": {"reduce", "merge", "format"},
    "intersection": {"format"},
    "union": {"components", "format"},
    "rank": {"by", "order", "target", "field", "k"},
}


def _check(spec):
    if not isinstance(spec, dict) or not isinstance(spec.get("op"), str) or spec["op"] not in _OPTIONS:
        raise ValueError("Expected readout op " + "/".join(_OPTIONS))
    extra = spec.keys() - {"op", "edge_id", "edges"} - _OPTIONS[spec["op"]]
    if extra:
        raise ValueError("Unknown readout fields " + ", ".join(sorted(map(str, extra))))
    for key, value in spec.items():
        if key in ("merge", "components"):
            if type(value) is not bool:
                raise ValueError(f"Use a boolean for {key}")
        elif key == "k":
            if type(value) is not int or value < 1:
                raise ValueError("k must be a positive integer")
        elif key != "edges" and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"Expected a non-empty string for {key}")
    if "edge_id" in spec and "edges" in spec:
        raise ValueError("Choose edge_id or edges")
    if spec["op"] == "project" and "field" in spec and spec["field"] not in _COLUMNS:
        raise ValueError("Choose field s, r or o")


def _variable_columns(edge, var):
    return [attr for attr in _COLUMNS.values() if getattr(edge, attr) == var
            or (attr == "rel" and edge.relation_variable == var)]


def _select(graph, spec):
    ids = [spec["edge_id"]] if "edge_id" in spec else spec.get("edges")
    if "var" in spec:
        var = spec["var"]
        if not var.startswith("?") or len(var) < 2:
            raise ValueError("Use var like ?x")
        if "edge_id" not in spec and "edges" not in spec:
            ids = [key for key, edge in graph.edges.items()
                   if edge.status == "BOUND" and _variable_columns(edge, var)]
    if (not isinstance(ids, list) or not ids or not all(isinstance(k, str) for k in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("Select an edge_id or a non-empty list of distinct bound edges")
    edges = []
    for key in ids:
        edge = graph.edges.get(key)
        if (edge is None or edge.status != "BOUND" or not edge.bindings
                or not all(b.spans for b in edge.bindings)):
            raise ValueError(f"{key} needs bound evidence")
        edges.append(edge)
    return edges


def _project(edges, spec):
    if "var" not in spec:
        if len(edges) != 1:
            raise ValueError("Use var to join multiple edges")
        edge = edges[0]
        if "field" in spec:
            attr = _COLUMNS.get(spec["field"])
        else:
            unknowns = [c for c in _COLUMNS.values() if getattr(edge, c).startswith("?")
                        or (c == "rel" and edge.relation_variable)]
            attr = unknowns[0] if len(unknowns) == 1 else None
        if not attr:
            raise ValueError("Choose field s, r or o")
        return [getattr(b, attr) for b in edge.bindings]

    # A variable survives direction changes. Prefer it over a redundant field.
    # Equijoin on the selected variable without materializing a Cartesian product.
    values = None
    for edge in edges:
        cols = _variable_columns(edge, spec["var"])
        if not cols:
            raise ValueError(f"{edge.edge_id} does not contain {spec['var']}")
        found = {getattr(b, cols[0]): None for b in edge.bindings
                 if all(getattr(b, col) == getattr(b, cols[0]) for col in cols[1:])}
        values = found if values is None else {v: None for v in values if v in found}
    return list(values)


def _endpoint(span, field, fmt):
    if field not in ("ts", "te") or fmt not in ("raw", "year", "month"):
        raise ValueError("Choose field ts/te and format raw/year/month")
    day, raw = (span.ts, span.raw_ts) if field == "ts" else (span.te, span.raw_te)
    if fmt == "raw" or day in (NEG_INF, POS_INF):
        return raw
    if fmt == "month" and not date_parts(raw.strip())[1]:
        raise ValueError("Month is unknown in the bound endpoint")
    return format_day(day).rsplit("-", 2 if fmt == "year" else 1)[0]


def _days(span):
    if span.ts == NEG_INF or span.te == POS_INF:
        return float("inf")
    return span.dur_days


def format_duration(days, fmt="ymd"):
    """Display elapsed days. The fixed 365/30 decomposition is a display convention."""
    if fmt not in ("days", "number", "ymd"):
        raise ValueError("Choose duration format days, number or ymd")
    if days == float("inf"):
        return "forever"
    if fmt != "ymd":
        return f"{days} days" if fmt == "days" else str(days)
    years, rem = divmod(int(days), 365)
    months, days = divmod(rem, 30)
    return f"{years} years, {months} months, {days} days, 0 hours, 0 minutes, 0 seconds"


def _interval(span, fmt):
    start, end = span.raw_ts, span.raw_te
    if fmt == "pair":
        return f"({start}, {end})"
    if fmt == "range":
        return f"{start} and {end}"
    if fmt == "difference":
        return f"{end} - {start}"
    return format_duration(_days(span), fmt)


def _rank(edges, spec):
    by, order = spec.get("by"), spec.get("order", "asc")
    if by not in ("ts", "te", "duration") or order not in ("asc", "desc"):
        raise ValueError("Choose by ts/te/duration and order asc/desc")

    def mark(span):
        value = _days(span) if by == "duration" else getattr(span, by)
        return value if order == "asc" else -value

    if "target" in spec:
        if "field" in spec or "k" in spec:
            raise ValueError("Choose target for a rank or field for ordered values")
        marks = {}
        for e in edges:
            scores = {mark(s) for b in e.bindings for s in b.spans}
            if len(scores) != 1:
                raise ValueError(f"Filter {e.edge_id} to one {by} value before ranking")
            marks[e.edge_id] = scores.pop()
        if spec["target"] not in marks:
            raise ValueError("Include the rank target in edges")
        target = marks[spec["target"]]
        return [str(1 + sum(x < target for x in marks.values()))]

    field = spec.get("field")
    if field not in _COLUMNS and field != "edge_id":
        raise ValueError("Choose target or ordered field s/r/o/edge_id")
    # Each projected value takes its first occurrence in the chosen order.
    best = {}
    for edge in edges:
        for b in edge.bindings:
            value = edge.edge_id if field == "edge_id" else getattr(b, _COLUMNS[field])
            score = min(map(mark, b.spans))
            if value not in best or score < best[value]:
                best[value] = score
    values = sorted(best, key=best.get)
    k = spec.get("k", len(values))
    if k >= len(values):
        return values
    boundary = best[values[k - 1]]
    return [v for v in values if best[v] <= boundary]


def readout(graph: BiLayerEvidenceGraph, spec: dict) -> list[str]:
    """Resolve a bound projection, including a provably empty interval result."""
    _check(spec)
    edges = _select(graph, spec)
    op = spec["op"]
    if op != "project" and not graph.timeline_enabled:
        raise ValueError("Timeline readout is disabled")
    if op == "project":
        result = _project(edges, spec)
    elif op == "rank":
        result = _rank(edges, spec)
    elif op in ("intersection", "union"):
        if op == "intersection" and len(edges) < 2:
            raise ValueError("Intersection requires at least two edges")
        fmt = spec.get("format", "pair")
        if fmt not in ("pair", "range", "difference", "days", "number", "ymd"):
            raise ValueError("Unknown interval format")
        topology = graph.compute_topology([e.edge_id for e in edges])
        spans = topology.common.spans if op == "intersection" else topology.components
        if ((op == "intersection" and not spans) or
                (op == "union" and len(spans) > 1 and not spec.get("components"))):
            return ["No Answer"]
        result = [_interval(s, fmt) for s in spans]
    else:
        spans = [s for e in edges for b in e.bindings for s in b.spans]
        if op == "endpoint":
            result = [_endpoint(s, spec.get("field"), spec.get("format", "raw")) for s in spans]
        elif op == "duration":
            result = [_interval(s, spec.get("format", "days")) for s in spans]
        else:
            reduce = spec.get("reduce", "sum")
            if reduce not in ("sum", "mean"):
                raise ValueError("Choose reduce sum or mean")
            if spec.get("merge"):
                spans = _union(spans)
            days = sum(map(_days, spans))
            if reduce == "mean" and days != float("inf"):
                days //= len(spans)
            result = [format_duration(days, spec.get("format", "ymd"))]
    if not result:
        raise ValueError("Empty readout. Inspect bindings or answer explicitly")
    return list(dict.fromkeys(result))
