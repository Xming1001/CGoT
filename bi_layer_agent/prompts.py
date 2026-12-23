"""Versioned training prompts and the common online action grammar."""
from __future__ import annotations

import json
import re
from pathlib import Path

_SOURCE = Path(__file__).resolve().with_name("PROMPT_BILAYER_AGENT.md")
_ORIGINAL = _SOURCE.read_text(encoding="utf-8").split("## 3. ", 1)[1].split(
    "```text\n", 1)[1].split("\n```", 1)[0]

_ACTION = re.compile(r"\s*(?:<think>(.*?)</think>\s*)?<(init_gq|retrieve|evolve|answer)>"
                     r"(.*?)</\2>\s*", re.DOTALL)
_RESERVED = re.compile(r"</?(?:error|evidence|gq_state|think|init_gq|retrieve|evolve|answer)\b", re.I)
_SHORT = """You answer temporal knowledge graph questions by building and revising an evidence graph. Use the question and returned evidence only. Each turn contains a short public <think> summary of the evidence or action purpose followed by exactly one action below. Use strict JSON inside the first three tags. Never emit environment messages, Markdown or tool calls.

<init_gq>{"edges":[{"id":"e1","s":"entity","r":"relation","o":"?x"}],"constraints":[],"target":"?x"}</init_gq>
Start here. Use surface names and variables. Optional temporal constraints have id, type, target and ref. Types are BEFORE, AFTER, IMMEDIATELY_BEFORE, IMMEDIATELY_AFTER, OVERLAP (group of edge IDs), EXPLICIT_WINDOW (t_min,t_max). BEFORE/AFTER can use strict or relaxed mode and a question-stated offset_days or offset_years.
<retrieve>{"edge_id":"e1","mode":"probe_entity"}</retrieve>
One edge only. Use probe_pair for two known endpoints or slice_timeline for an identified group. Optional fields are group_id, hint, t_cond, t_filter, order, limit. Read the returned <evidence> before evolving.
<evolve>{"ops":[{"op":"bind_group","edge_id":"e1","group_id":"g1"}]}</evolve>
Bind the pending edge using returned IDs only. Other operations are bind_cands (cand_ids), bind_slice_all, revise_edge (s,r,o), prune_entities (keep or exclude), add_edge (id,s,r,o), update_constraint (id and changed fields), drop_edge. Filter a group with t_cond when needed. Inspect <gq_state> after each change.
<answer>canonical answer</answer>
Give the requested answer format using bound entities or time computations. Give No Answer only with observed empty or disjoint evidence."""
# The original student files and replay receipts are immutable.
LEGACY_PROMPTS = {"standard": _ORIGINAL, "compact": _SHORT}
PROTOCOL = "graph-readout-v2"


def _guide(*, v1=False):
    # Keep previous prompts byte-exact for the audit of older packages.
    if v1:
        projection = """<answer>{"op":"project","edge_id":"e1","field":"o"}</answer>
Use s, r or o for subject, relation or object. A shared variable takes the intersection of its bound values."""
        interval = "union. A union must be connected unless components=true."
        refusal = "Give"
    else:
        projection = """<answer>{"op":"project","edge_id":"e1","var":"?x"}</answer>
Prefer the target variable after any direction change. Specify edge_id to restrict its scope. Across edges a shared variable takes the intersection of its bound values. Use field s, r or o only for a concrete column without a variable. If both are present, var takes precedence."""
        interval = """<answer>{"op":"union","edges":["e1","e2"]}</answer>. Use the requested operation on all relevant edges even when the result is empty. An empty intersection or disconnected union returns No Answer. Set components=true only for a union requesting all separate segments."""
        refusal = "For other operations give"
    return """
Use probe on one edge with one or two known endpoints. Use slice with a valid group_id or a canonical edge. An <error> observation leaves the graph and handles unchanged. Correct the action within the turn budget. At most two corrections per episode.
For BEFORE or AFTER with an explicit offset_days or offset_years you can set target_endpoint and ref_endpoint independently to ts or te. Defaults are te vs ts for BEFORE and ts vs te for AFTER. MEETS means a shared endpoint with zero elapsed days.
Choose the final operation yourself. Prefer a JSON object inside <answer> to read the full bound graph, including folded results. Examples:
<answer>{"op":"project","var":"?x"}</answer>
""" + projection + """
Time operations take edge_id or edges. Select only the occurrences needed before binding.
<answer>{"op":"endpoint","edge_id":"e1","field":"ts"}</answer> uses raw ts or te. Optional format year or month.
<answer>{"op":"duration","edge_id":"e1","format":"days"}</answer>
<answer>{"op":"sum_duration","edges":["e1","e2"],"reduce":"sum","format":"ymd"}</answer> also supports mean and optional merge=true.
<answer>{"op":"intersection","edges":["e1","e2"],"format":"pair"}</answer> or """ + interval + """
Formats: pair (start, end), range start and end, difference end - start, number elapsed days, days with unit, ymd in 365-day years and 30-day months.
<answer>{"op":"rank","edges":["e1","e2","e3"],"by":"te","target":"e1"}</answer> gives a one-based rank. Use by ts, te or duration and order asc or desc. For sorted output replace target with field s, r, o or edge_id and optionally k.
Literal text answers remain valid. """ + refusal + """ <answer>No Answer</answer> only for established empty or contradictory evidence. Never invent an error or other observation."""


_STANDARD = (_ORIGINAL.replace("probe_pair|probe_entity|slice_timeline", "probe|slice")
                 .replace("ONLY the final canonical answer", "one graph readout or canonical answer")
                 .replace("<canonical entity name(s), timestamp/interval, duration, rank, or No Answer>",
                          "<readout JSON object, literal answer, or No Answer>") + "\n")
_COMPACT = (_SHORT.replace("probe_entity", "probe").replace(
    "Use probe_pair for two known endpoints or slice_timeline for an identified group.",
    "Use probe or slice.") + "\n")
READOUT_V1_PROMPTS = {"standard": _STANDARD + _guide(v1=True), "compact": _COMPACT + _guide(v1=True)}
SYSTEM_PROMPT = _STANDARD + _guide()
COMPACT_PROMPT = _COMPACT + _guide()
STUDENT_PROMPTS = {"standard": SYSTEM_PROMPT, "compact": COMPACT_PROMPT}
MODES = {"probe": "probe", "slice": "slice", "probe_entity": "probe", "probe_pair": "probe",
         "slice_timeline": "slice"}
_ID = re.compile(r"[A-Za-z0-9_.-]+")
_EDGE = {"id", "s", "r", "o"}
_CONSTRAINT = {"id", "type", "target", "ref", "group", "mode", "t_min", "t_max",
               "offset_days", "offset_years", "target_endpoint", "ref_endpoint"}
_RETRIEVE = {"edge_id", "mode", "group_id", "hint", "t_cond", "t_filter", "order", "limit"}
_OPS = {
    "bind_group": ({"edge_id", "group_id"}, {"t_cond"}),
    "bind_cands": ({"edge_id", "cand_ids"}, set()),
    "bind_slice_all": ({"edge_id"}, set()),
    "revise_edge": ({"edge_id"}, {"s", "r", "o"}),
    "prune_entities": ({"edge_id"}, {"keep", "exclude"}),
    "add_edge": (_EDGE, set()),
    "update_constraint": ({"id"}, _CONSTRAINT - {"id"}),
    "drop_edge": ({"edge_id"}, set()),
}


class ProtocolError(ValueError):
    pass


def _unique(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise ProtocolError(f"Duplicate key {k}")
        result[k] = v
    return result


def _fields(obj, required, optional=(), *, path="action"):
    if not isinstance(obj, dict):
        raise ProtocolError(f"{path} must be a JSON object")
    missing = required - obj.keys()
    unknown = obj.keys() - required - set(optional)
    if missing or unknown:
        errors = []
        if unknown:
            errors.append("unknown fields " + ", ".join(sorted(unknown)))
        if missing:
            errors.append("missing fields " + ", ".join(sorted(missing)))
        raise ProtocolError(f"{path} " + ". ".join(errors))
    for name in ("id", "edge_id"):
        if name in obj and (not isinstance(obj[name], str) or not _ID.fullmatch(obj[name])):
            raise ProtocolError("A single ID is required")
    for name in ("s", "r", "o", "target", "ref", "mode", "hint", "group_id",
                 "order", "t_cond", "type", "t_min", "t_max", "target_endpoint", "ref_endpoint"):
        if name in obj and obj[name] is not None and not isinstance(obj[name], str):
            raise ProtocolError(f"Invalid {name}")
    for name in ("group", "cand_ids", "keep", "exclude"):
        if name in obj and (not isinstance(obj[name], list) or
                            not all(isinstance(x, str) for x in obj[name])):
            raise ProtocolError(f"Expected list of strings for {name}")


def _action_match(text):
    match = _ACTION.fullmatch(text) if isinstance(text, str) else None
    if not match or _RESERVED.search(match[1] or "") or _RESERVED.search(match[3]):
        return None
    return match


def has_think(text):
    """Whether this turn includes the optional, well-formed leading tag pair."""
    match = _action_match(text)
    return match is not None and match[1] is not None


def parse_action(text):
    """Accept one complete action, with or without a leading <think> block."""
    match = _action_match(text)
    if not match:
        raise ProtocolError("Expected one action with optional leading <think> and no environment tags")
    tag, body = match[2], match[3].strip()
    if not body:
        raise ProtocolError("Empty action")
    if tag == "answer" and not body.startswith("{"):
        return tag, body
    try:
        payload = json.loads(body, object_pairs_hook=_unique)
    except json.JSONDecodeError as exc:
        raise ProtocolError("Invalid JSON") from exc
    if tag == "answer":
        if not isinstance(payload, dict) or not isinstance(payload.get("op"), str):
            raise ProtocolError("A graph readout needs an op")
    elif tag == "init_gq":
        _fields(payload, {"edges", "target"}, {"constraints"})
        if not isinstance(payload["edges"], list) or not isinstance(payload.get("constraints", []), list):
            raise ProtocolError("Use lists of edges and constraints")
        for i, item in enumerate(payload["edges"]):
            _fields(item, _EDGE, path=f"edges[{i}]")
        for i, item in enumerate(payload.get("constraints", [])):
            _fields(item, {"id", "type"}, _CONSTRAINT, path=f"constraints[{i}]")
    elif tag == "retrieve":
        _fields(payload, {"edge_id", "mode"}, _RETRIEVE)
        if payload["mode"] not in MODES:
            raise ProtocolError("Use probe or slice")
        payload["mode"] = MODES[payload["mode"]]
    else:
        _fields(payload, {"ops"})
        if not isinstance(payload["ops"], list) or not payload["ops"]:
            raise ProtocolError("Missing graph edit")
        for i, op in enumerate(payload["ops"]):
            if not isinstance(op, dict) or not isinstance(op.get("op"), str) or op["op"] not in _OPS:
                raise ProtocolError(f"ops[{i}] requires a known op name")
            required, optional = _OPS[op["op"]]
            _fields(op, required | {"op"}, optional, path=f"ops[{i}] {op['op']}")
            if op["op"] == "revise_edge" and not (op.keys() & optional):
                raise ProtocolError("Empty revision")
    return tag, payload


def count_tokens(text, tokenizer=None):
    # UTF-8 byte length is a conservative fallback for byte-level BPE.
    return (len(tokenizer.encode(text, add_special_tokens=False))
            if tokenizer is not None else len(text.encode("utf-8")))


def feedback(tag, attrs, lines, tokenizer=None, budget=250):
    """Fold only the display. Never truncate a graph binding or a retrieval cache."""
    head, tail = f"<{tag} {attrs}>\n", f"\n</{tag}>"
    lines = [re.sub(r"[\r\n]+", " ", str(line)).replace("<", "&lt;") for line in lines]
    def compose(body):
        return head + "\n".join(body) + tail
    def fits(text):
        return count_tokens(text, tokenizer) <= budget
    # Avoid tokenizing the entire timeline of a high-degree node.
    selected = []
    for line in lines:
        if not fits(compose(selected + [line])):
            break
        selected.append(line)
    if len(selected) == len(lines):
        return compose(selected)
    while selected:
        note = f"… {len(lines) - len(selected)} folded / {len(lines)} lines"
        result = compose(selected + [note])
        if fits(result):
            return result
        selected.pop()
    prefix = lines[0][:budget * 4]
    while prefix and not fits(compose([prefix + f"… ({len(lines)} lines)"])):
        prefix = prefix[:max(0, len(prefix) - max(1, len(prefix)//8))]
    result = compose([prefix + f"… ({len(lines)} lines)"])
    if not fits(result):
        raise ProtocolError("Feedback header too long")
    return result
