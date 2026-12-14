"""Check and normalize event nodes, temporal relations and return operators."""

import json

from solver import RELATIONS, explicit_box, ordered_nodes, time_bounds

RANK_KEYS = {"start_time", "end_time", "duration"}
GRANULARITIES = {"year", "month", "day"}
GROUP_OPERATORS = {"AVG_DURATION", "SUM_DURATION", "DURATION_COMPARE", "RANK_BY",
                   "INTERSECTION", "UNION"}
SINGLE_OPERATORS = {"SELECT_ENTITY", "START_TIME", "END_TIME", "TIME_RANGE", "DURATION"}
OPERATORS = GROUP_OPERATORS | SINGLE_OPERATORS | {"COUNT"}
UNITS = GRANULARITIES | {"days", "years", "cron_difference", "cron_duration", "tuple"}

def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def normalize_node(node, default_relation):
    node_id = node["id"]
    if not isinstance(node_id, str) or not node_id.strip():
        raise ValueError("Node ID must be a nonempty string")
    provided = node.get("mentions") or {}
    mentions = {}
    for role in ("subject", "relation", "object"):
        value = provided.get(role, node.get(role))
        if role == "relation" and default_relation:
            value = default_relation
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"{node_id} has an invalid {role} mention")
        if value is not None:
            mentions[role] = value.strip()
    if "relation" not in mentions or not {"subject", "object"} & mentions.keys():
        raise ValueError(f"{node_id} needs a relation and at least one known entity")
    normalized = {"id": node_id, "mentions": mentions, **mentions}
    if "time" in node:
        time = node["time"]
        if not isinstance(time, list) or len(time) != 2 or not any(time):
            raise ValueError(f"{node_id} time must have two bounds")
        normalized["time"] = time
        temporal_relation = node.get("time_relation", "DURING")
        if temporal_relation not in RELATIONS or temporal_relation == "OFFSET_DAYS":
            raise ValueError(f"{node_id} has an invalid explicit time relation")
        if all(value is not None for value in time) and time_bounds(time[0])[0] > time_bounds(time[1])[1]:
            raise ValueError(f"{node_id} explicit time is reversed")
        normalized["time_relation"] = temporal_relation
        explicit_box(normalized)
    if "selection" in node:
        if node["selection"] not in {"first", "last"}:
            raise ValueError(f"{node_id} has an unsupported event selection")
        normalized["selection"] = node["selection"]
        if "selection_key" in node:
            if node["selection_key"] not in RANK_KEYS:
                raise ValueError(f"{node_id} has an invalid event selection key")
            normalized["selection_key"] = node["selection_key"]
    return normalized


def normalize_edge(edge):
    normalized = {key: edge[key] for key in ("target", "ref", "relation")}
    if edge["relation"] == "OFFSET_DAYS":
        days = edge.get("days")
        if type(days) is not int:
            raise ValueError("OFFSET_DAYS requires an integer day offset")
        normalized["days"] = days
    elif "days" in edge:
        raise ValueError("A day offset requires an OFFSET_DAYS edge")
    if "granularity" in edge:
        if edge["granularity"] not in GRANULARITIES or edge["relation"] != "SIMULTANEOUS":
            raise ValueError("Calendar granularity requires a SIMULTANEOUS edge")
        normalized["granularity"] = edge["granularity"]
    if edge.get("exclude_same_fact") is not None:
        if type(edge["exclude_same_fact"]) is not bool:
            raise ValueError("exclude_same_fact must be boolean")
        normalized["exclude_same_fact"] = edge["exclude_same_fact"]
    return normalized


def normalize_operator(op, nodes):
    ids = {node["id"] for node in nodes}
    kind = op["type"]
    if kind not in OPERATORS:
        raise ValueError(f"Unsupported operator {kind!r}")
    normalized = {"type": kind}
    combine = op.get("combine")
    if combine is not None:
        if kind not in {"TIME_RANGE", "DURATION"} or combine not in {"union", "intersection"}:
            raise ValueError("Combine requires a date range or duration operator and a valid set operation")
        normalized["combine"] = combine
    target = op.get("target")
    if target is not None:
        if target not in ids:
            raise ValueError("Operator target must be a graph node")
        normalized["target"] = target
    elif (kind in SINGLE_OPERATORS and combine is None) or kind == "RANK_BY":
        raise ValueError(f"{kind} requires a target node")
    if kind in GROUP_OPERATORS or combine is not None or (kind == "COUNT" and "group" in op):
        group = op.get("group")
        if not isinstance(group, list) or not group or set(group) - ids or len(set(group)) != len(group):
            raise ValueError(f"{kind} requires a valid node group")
        normalized["group"] = group
        if combine is not None and (len(group) < 2 or any(
            not {"subject", "object"} <= node.keys()
            for node in nodes if node["id"] in group
        )):
            raise ValueError("Grouped intervals require at least two fully specified events")
        if kind == "DURATION_COMPARE" and len(group) != 2:
            raise ValueError("DURATION_COMPARE requires two ordered events")
    if kind == "RANK_BY":
        rank_key, order = op.get("rank_key"), op.get("order", "asc")
        if target not in normalized["group"] or rank_key not in RANK_KEYS or order not in {"asc", "desc"}:
            raise ValueError("Invalid target, key, or order for RANK_BY")
        normalized.update(rank_key=rank_key, order=order)
    if "unit" in op:
        if op["unit"] not in UNITS:
            raise ValueError(f"Unsupported output unit {op['unit']!r}")
        normalized["unit"] = op["unit"]
    if kind == "SELECT_ENTITY":
        relevant = set(normalized.get("group", [target]))
        if any(len({"subject", "object"} & node.keys()) != 1
               for node in nodes if node["id"] in relevant):
            raise ValueError(f"{kind} requires exactly one known entity in each requested node")
    if kind in {"INTERSECTION", "UNION"}:
        arities = {len({"subject", "object"} & node.keys())
                   for node in nodes if node["id"] in normalized["group"]}
        if arities == {2}:
            return {"type": "TIME_RANGE", "group": normalized["group"], "combine": kind.casefold()}
        if arities != {1}:
            raise ValueError(f"{kind} requires a consistent entity query in each requested node")
    return normalized


def normalize_graph(graph, dataset=""):
    nodes = graph["nodes"]
    edges = graph.get("edges", [])
    if not isinstance(nodes, list) or not 1 <= len(nodes) <= 6:
        raise ValueError("Expected one to six event nodes")
    if not isinstance(edges, list) or len(edges) > 12:
        raise ValueError("Expected a list of at most twelve temporal edges")
    default_relation = "Affiliation To" if dataset.casefold() == "timelineicews" else None
    nodes = [normalize_node(node, default_relation) for node in nodes]
    graph = {
        "nodes": nodes,
        "edges": [normalize_edge(edge) for edge in edges],
        "operator": normalize_operator(graph["operator"], nodes),
    }
    op = graph["operator"]
    if (dataset.casefold() in {"timelinecron", "timelineicews", "cron", "icews"}
            and op["type"] == "TIME_RANGE" and "combine" in op):
        op.setdefault("unit", "tuple")
        # CRON's joint interval requires positive elapsed time. A shared
        # endpoint alone is labeled "No Answer", even inside a longer event.
        if dataset.casefold() in {"timelinecron", "cron"} and op["combine"] == "intersection":
            op["positive_overlap"] = True
    if (dataset.casefold() in {"timelineicews", "icews"} and op["type"] == "DURATION"
            and "combine" not in op and op.get("unit") == "days"):
        # ICEWS keeps the literal subtraction when a duration has no finite value.
        op["open_unit"] = "cron_difference"
    if dataset.casefold() in {"timelineicews", "icews"} and op["type"] == "DURATION_COMPARE":
        op["open_unit"] = "calendar"
    ordered_nodes(graph)
    return graph
