"""Offline re-expression of an existing answer using only its replayed graph.

The target determines the operation and operands. The original answer serves as
an equivalence check, never as a source of IDs, ranks, selection limits or dates.
No search over arbitrary subsets of the evidence is performed.
"""
from __future__ import annotations

import re
from collections import Counter

from .readout import readout
from .reward import interval_refusal, is_refusal, normalize


def _mentions(text, names):
    """IDs are case-sensitive. In particular e1 may not select e10."""
    return [n for n in names if re.search(r"(?<![\w?])" + re.escape(n) + r"(?!\w)", text)]


def _direction(text):
    if re.search(r"\b(descending|desc|latest|last|longest|most recent)\b", text):
        return "desc"
    if re.search(r"\b(ascending|asc|earliest|first|shortest|oldest)\b", text):
        return "asc"
    return None


def _axis(text):
    if re.search(r"\b(duration|longest|shortest)\b", text):
        return "duration"
    if re.search(r"\b(te|end|ending|finish|finished)\b", text):
        return "te"
    if re.search(r"\b(ts|start|starting|beginning|begin|began)\b", text):
        return "ts"
    return None


def _interval_format(hint, target, original):
    if "end date - start date" in hint or "end date - start date" in target:
        return "difference"
    if "start date and end date" in hint:
        return "range"
    if "(start date, end date)" in hint:
        return "pair"
    if "hours" in hint or "years," in original:
        return "ymd"
    if original.startswith("("):
        return "pair"
    if " and " in original:
        return "range"
    if " - " in original:
        return "difference"
    return "number" if original.isdigit() else "days"


def choose_readout(graph, predictions: list[str], *, question="", hint="") -> dict | None:
    """Return a verified action, or None to retain the teacher's literal answer."""
    if graph is None or not predictions:
        return None
    refusal = is_refusal(predictions)
    original = ["no answer"] if refusal else [normalize(p) for p in predictions]
    if not all(original) or original[0] in ("yes", "no", "true", "false", "longer", "shorter", "equals"):
        return None
    edges = {k: e for k, e in graph.edges.items() if e.status == "BOUND" and e.bindings}
    if not edges:
        return None
    expr = graph.target_expr
    target = normalize(expr)
    q = normalize(question or graph.question)
    fmt = normalize(hint).removeprefix("answerformathint: ").strip()
    ordered = re.search(r"\b(ordered|sorted|ascending|descending|chronological|in order)\b", target + " " + q)

    def verified(spec):
        try:
            result = [normalize(v) for v in readout(graph, spec)]
        except ValueError:
            return None
        if result == original:
            return spec
        if spec["op"] == "project" and not ordered and Counter(result) == Counter(original):
            return spec
        return None

    mentioned = _mentions(expr, graph.edges)
    if any(k not in edges for k in mentioned):
        return None
    time_edges = mentioned or list(edges)
    intersection = re.search(r"\b(intersection|overlap|common interval)\b", target)
    union = re.search(r"\b(union|combined interval)\b", target) or (
        "interval" in target and " or " in target)
    if refusal:
        # Both operations can yield No Answer on the same bindings. Use only
        # the named operation, and require a contradiction on all live events.
        if bool(intersection) == bool(union) or set(time_edges) != set(edges):
            return None
        op = "intersection" if intersection else "union"
        if not interval_refusal(graph, op, None):
            return None
        return verified(dict(op=op, edges=time_edges))
    columns = [(k, field, v) for k, e in edges.items()
               for field, v in (("s", e.subj), ("o", e.obj), ("r", e.relation_variable or e.rel))]
    variables = {v for _, _, v in columns if v.startswith("?")}
    selected = _mentions(expr, variables)
    if len(selected) == 1:
        var, = selected
        projection = verified({"op": "project", "var": var})
        if projection and (not ordered or len(original) == 1):
            return projection
        # No arbitrary k inferred from the answer. An extremum includes all ties.
        operands = [(key, field) for key, field, name in columns if name == var]
        direction = _direction(target) or _direction(q)
        if len(operands) != 1 or not (direction or ordered):
            return None
        key, field = operands[0]
        rank = dict(op="rank", edge_id=key, field=field, order=direction or "asc",
                    by=_axis(target) or _axis(q) or "ts")
        if re.search(r"\b(first|last|earliest|latest|longest|shortest|most recent)\b", target + " " + q):
            rank["k"] = 1
        return verified(rank)
    if len(selected) > 1:
        return None
    if "canonical name" in fmt or (target and target == original[0]):
        # A revision may have replaced the original variable with a concrete
        # entity. Require a unique, fully matching projection in the live graph.
        matches = [(key, field, v) for key, field, v in columns if (not mentioned or key in mentioned)
                   and verified(dict(op="project", edge_id=key, field=field))]
        if len(matches) != 1:
            return None
        key, field, value = matches[0]
        if value.startswith("?"):
            return (verified(dict(op="project", var=value)) or
                    verified(dict(op="project", edge_id=key, var=value)))
        return dict(op="project", edge_id=key, field=field)

    if not graph.timeline_enabled:
        return None
    interval_fmt = _interval_format(fmt, target, original[0])
    if re.search(r"\brank(?:ing)?\b", target):
        axis = _axis(target) or _axis(q)
        if len(mentioned) != 1 or len(edges) < 2 or not axis:
            return None
        return verified(dict(op="rank", edges=list(edges), by=axis, target=mentioned[0],
                             order=_direction(target) or _direction(fmt) or "asc"))
    if intersection:
        return verified(dict(op="intersection", edges=time_edges, format=interval_fmt))
    if union:
        return verified(dict(op="union", edges=time_edges, format=interval_fmt))
    if re.search(r"\b(average|mean|total|sum)\b", target):
        reduce = "mean" if re.search(r"\b(average|mean)\b", target) else "sum"
        return verified(dict(op="sum_duration", edges=time_edges, reduce=reduce, format=interval_fmt))
    if len(time_edges) != 1:
        return None
    key, = time_edges
    if (re.search(r"\b(interval|duration|elapsed)\b", target)
            or interval_fmt in ("difference", "pair", "range", "ymd")):
        return verified(dict(op="duration", edge_id=key, format=interval_fmt))
    axis = _axis(target) or _axis(q)
    if not axis and not (fmt.startswith("yyyy") or re.search(r"\b(timestamp|date|time|year|month)\b", target)):
        return None
    if fmt in ("yyyy", "yyyy-mm", "yyyy-mm-dd"):
        unit = {"yyyy": "year", "yyyy-mm": "month", "yyyy-mm-dd": "raw"}[fmt]
    else:
        unit = "month" if "month" in target else "year" if "year" in target else "raw"
    endpoint = dict(op="endpoint", edge_id=key, field=axis or "ts")
    if unit != "raw":
        endpoint["format"] = unit
    return verified(endpoint)
