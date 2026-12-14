"""Deterministic event-graph execution for CGoT."""

import csv
import gzip
import json
import re
import sys
from bisect import bisect_left, bisect_right
from calendar import monthrange
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import date, datetime
from functools import lru_cache
from itertools import groupby, product
from math import prod
from pathlib import Path

MIN_TIME, MAX_TIME = -10**9, 10**9
OPEN_TIMES = {"beginning of time": MIN_TIME, "end of time": MAX_TIME}
OPEN_TUPLE_ENDPOINTS = {
    "beginning of time": datetime.min.isoformat(timespec="microseconds"),
    "end of time": datetime.max.isoformat(timespec="microseconds"),
}
TIME_PATTERN = re.compile(r"(\d{1,4})(?:-(\d{1,2})(?:-(\d{1,2}))?)?")
RELATIONS = {
    "BEFORE", "AFTER", "DURING", "CONTAINS", "OVERLAPS", "MEETS", "EQUAL",
    "SIMULTANEOUS", "INTERSECTS", "OVERLAPPED_BY", "MET_BY", "STARTS",
    "STARTED_BY", "FINISHES", "FINISHED_BY", "SAME_START", "SAME_END", "OFFSET_DAYS",
}


def time_bounds(raw):
    value = str(raw).strip().casefold()
    if value in OPEN_TIMES:
        point = OPEN_TIMES[value]
        return point, point
    match = TIME_PATTERN.fullmatch(value)
    if match is None:
        raise ValueError(f"Unsupported date {raw!r}")
    year, month, day = match.groups()
    year = int(year)
    if month is None:
        return date(year, 1, 1).toordinal(), date(year, 12, 31).toordinal()
    month = int(month)
    if day is None:
        return date(year, month, 1).toordinal(), date(year, month, monthrange(year, month)[1]).toordinal()
    point = date(year, month, int(day)).toordinal()
    return point, point


# The LoRA training environment uses Python 3.9, before dataclass slots.
@dataclass(frozen=True, **({"slots": True} if sys.version_info >= (3, 10) else {}))
class Fact:
    subject: str
    relation: str
    object: str
    raw_start: str
    raw_end: str
    start: int
    end: int

    @classmethod
    def parse(cls, subject, relation, object_, start, end):
        return cls(subject, relation, object_, start, end, time_bounds(start)[0], time_bounds(end)[1])

    def evidence(self):
        return self.subject, self.relation, self.object, self.raw_start, self.raw_end


def read_facts(path):
    """Stream the official Timeline CSVs and MultiTQ quadruples, including gzip."""
    path = Path(path)
    packed = path.suffix == ".gz"
    opener = gzip.open if packed else open
    suffix = path.with_suffix("").suffix if packed else path.suffix
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        if suffix == ".csv":
            for row in csv.DictReader(stream):
                yield row["subject"], row["predicate"], row["object"], row["start_time"], row["end_time"]
        elif suffix == ".jsonl":
            for line in stream:
                row = json.loads(line)
                start = row.get("start_time", row.get("date", row.get("timestamp", row.get("time"))))
                yield row["subject"], row.get("relation", row.get("predicate")), row["object"], start, row.get("end_time", start)
        else:
            for line in stream:
                subject, relation, object_, stamp, *_ = line.rstrip("\r\n").split("\t")
                yield subject, relation, object_, stamp, stamp


# The four values bound candidate start and end independently. All bounds are inclusive.
UNBOUNDED = (MIN_TIME, MAX_TIME, MIN_TIME, MAX_TIME)
EMPTY_BOX = (MAX_TIME, MIN_TIME, MAX_TIME, MIN_TIME)


@lru_cache(maxsize=65536)
def box(relation, span):
    a, b = span
    return {
        "BEFORE": (MIN_TIME, MAX_TIME, MIN_TIME, a - 1),
        "AFTER": (b + 1, MAX_TIME, MIN_TIME, MAX_TIME),
        "DURING": (a, MAX_TIME, MIN_TIME, b),
        "CONTAINS": (MIN_TIME, a, b, MAX_TIME),
        "OVERLAPS": (MIN_TIME, a - 1, a + 1, b - 1),
        "OVERLAPPED_BY": (a + 1, b - 1, b + 1, MAX_TIME),
        "MEETS": (MIN_TIME, a, a, a),
        "MET_BY": (b, b, b, MAX_TIME),
        "EQUAL": (a, a, b, b),
        "SIMULTANEOUS": (a, a, b, b),
        "INTERSECTS": (MIN_TIME, b, a, MAX_TIME),
        "STARTS": (a, a, MIN_TIME, b - 1),
        "STARTED_BY": (a, a, b + 1, MAX_TIME),
        "FINISHES": (a + 1, MAX_TIME, b, b),
        "FINISHED_BY": (MIN_TIME, a - 1, b, b),
        "SAME_START": (a, a, MIN_TIME, MAX_TIME),
        "SAME_END": (MIN_TIME, MAX_TIME, b, b),
    }[relation]


def holds(fact, bounds):
    a, b, c, d = bounds
    return a <= fact.start <= b and c <= fact.end <= d


def edge_box(edge, ref):
    if edge["relation"] == "OFFSET_DAYS":
        days = edge["days"]
        anchor = ref.start if days < 0 else ref.end
        endpoint = anchor + days
        if anchor in (MIN_TIME, MAX_TIME) or not 1 <= endpoint <= date.max.toordinal():
            return EMPTY_BOX
        if days < 0:
            return MIN_TIME, MAX_TIME, endpoint, endpoint
        return endpoint, endpoint, MIN_TIME, MAX_TIME
    if edge["relation"] == "SIMULTANEOUS" and edge.get("granularity") in {"year", "month"}:
        raw = render_time(ref.raw_start, edge["granularity"])
        return box("DURING", time_bounds(raw))
    return box(edge["relation"], (ref.start, ref.end))


def edge_holds(edge, fact, ref):
    return holds(fact, edge_box(edge, ref)) and not (edge.get("exclude_same_fact") and fact == ref)


def intersect(left, right):
    a, b, c, d = left
    e, f, g, h = right
    return max(a, e), min(b, f), max(c, g), min(d, h)


def hull(boxes):
    left_start, right_start, left_end, right_end = zip(*boxes)
    return min(left_start), max(right_start), min(left_end), max(right_end)


class Bucket:
    def __init__(self, facts):
        self.by_start = sorted(facts, key=lambda fact: fact.start)
        self.by_end = sorted(facts, key=lambda fact: fact.end)
        self.starts = [fact.start for fact in self.by_start]
        self.ends = [fact.end for fact in self.by_end]

    def slice(self, bounds, stats, indexed):
        a, b, c, d = bounds
        if a > b or c > d:
            return []
        if indexed:
            begin, finish = bisect_left(self.starts, a), bisect_right(self.starts, b)
            end_begin, end_finish = bisect_left(self.ends, c), bisect_right(self.ends, d)
            if finish - begin <= end_finish - end_begin:
                candidates = self.by_start[begin:finish]
            else:
                candidates = self.by_end[end_begin:end_finish]
        else:
            candidates = self.by_start
        stats["scanned"] += len(candidates)
        return [fact for fact in candidates if holds(fact, bounds)]


class Index:
    def __init__(self, path):
        self.pairs = defaultdict(list)
        buckets = defaultdict(list)
        self.entity_names = set()
        self.relation_names = set()
        self.fact_count = 0
        self.invalid_dates = 0
        for raw in read_facts(path):
            try:
                fact = Fact.parse(*raw)
            except (ValueError, TypeError):
                self.invalid_dates += 1
                continue
            if fact.start > fact.end:
                self.invalid_dates += 1
                continue
            self.fact_count += 1
            self.pairs[fact.subject, fact.object].append(fact)
            buckets["subject", fact.subject, fact.relation].append(fact)
            buckets["object", fact.object, fact.relation].append(fact)
            self.entity_names.update((fact.subject, fact.object))
            self.relation_names.add(fact.relation)
        self.adjacency = {key: Bucket(facts) for key, facts in buckets.items()}
        self.relations_by_side = defaultdict(list)
        for side, entity, relation in self.adjacency:
            self.relations_by_side[side, entity].append(relation)

    def query(self, node, bounds, stats, indexed=True):
        subjects = node.get("subject_candidates", [node["subject"]] if node.get("subject") else [])
        objects = node.get("object_candidates", [node["object"]] if node.get("object") else [])
        relations = node.get("relation_candidates", [node["relation"]] if node.get("relation") else [])
        if subjects and objects:
            candidates = [fact for pair in product(subjects, objects) for fact in self.pairs.get(pair, ())]
            stats["scanned"] += len(candidates)
            return {fact for fact in candidates if (not relations or fact.relation in relations) and holds(fact, bounds)}
        side, names = ("subject", subjects) if subjects else ("object", objects)
        facts = set()
        for entity in names:
            available = relations or self.relations_by_side.get((side, entity), ())
            for relation in available:
                bucket = self.adjacency.get((side, entity, relation))
                if bucket is not None:
                    facts.update(bucket.slice(bounds, stats, indexed))
        return facts


def ordered_nodes(graph):
    by_id = {node["id"]: node for node in graph["nodes"]}
    if not by_id or len(by_id) != len(graph["nodes"]):
        raise ValueError("Graph must have nonempty, uniquely named nodes")
    incoming = {node_id: [] for node_id in by_id}
    outgoing = {node_id: [] for node_id in by_id}
    for edge in graph.get("edges", []):
        ref, target = edge["ref"], edge["target"]
        if ref not in by_id or target not in by_id or edge["relation"] not in RELATIONS:
            raise ValueError(f"Invalid time edge {edge}")
        if edge["relation"] == "OFFSET_DAYS" and type(edge.get("days")) is not int:
            raise ValueError("OFFSET_DAYS requires a signed integer day offset")
        if edge["relation"] != "OFFSET_DAYS" and "days" in edge:
            raise ValueError("Only OFFSET_DAYS edges may specify a day offset")
        incoming[target].append(edge)
        outgoing[ref].append(target)
    degree = {node_id: len(edges) for node_id, edges in incoming.items()}
    ready = deque(node_id for node_id in by_id if degree[node_id] == 0)
    order = []
    while ready:
        node_id = ready.popleft()
        order.append(by_id[node_id])
        for target in outgoing[node_id]:
            degree[target] -= 1
            if degree[target] == 0:
                ready.append(target)
    if len(order) != len(by_id):
        raise ValueError("Time dependency graph is cyclic")
    return order, incoming


def explicit_box(node):
    if not node.get("time"):
        return UNBOUNDED
    start, end = node["time"]
    left = MIN_TIME if start is None else time_bounds(start)[0]
    right = MAX_TIME if end is None else time_bounds(end)[1]
    relation = node.get("time_relation", "DURING")
    if relation == "OFFSET_DAYS":
        raise ValueError("OFFSET_DAYS requires a reference event")
    return box(relation, (left, right))


def solve(index, graph, *, indexed=True, propagate=True):
    """Return lexically deterministic domains and candidate inspection counts."""
    order, incoming = ordered_nodes(graph)
    stats = {"scanned": 0}
    domains = {}
    for node in order:
        node_id = node["id"]
        bounds = explicit_box(node)
        if propagate:
            for edge in incoming[node_id]:
                parent = domains[edge["ref"]]
                if not parent:
                    bounds = EMPTY_BOX
                    break
                bounds = intersect(bounds, hull([edge_box(edge, fact) for fact in parent]))
        candidates = index.query(node, bounds, stats, indexed)
        for edge in incoming[node_id]:
            refs = domains[edge["ref"]]
            if edge.get("exclude_same_fact"):
                candidates = {fact for fact in candidates if any(edge_holds(edge, fact, ref) for ref in refs)}
            else:
                possible = {edge_box(edge, ref) for ref in refs}
                candidates = {fact for fact in candidates if any(holds(fact, window) for window in possible)}
        selection = node.get("selection")
        if selection and candidates:
            direction = {"first": min, "last": max}[selection]
            key = node.get("selection_key", "start_time")
            extreme = direction(rank_value(fact, key) for fact in candidates)
            candidates = {fact for fact in candidates if rank_value(fact, key) == extreme}
        domains[node_id] = candidates
    reduce_domains(domains, graph.get("edges", []))
    return domains, stats


def reduce_domains(domains, edges):
    """Prune unsupported endpoints, then check joins in components with cycles."""
    pairs = defaultdict(list)
    neighbors = defaultdict(set)
    for edge in edges:
        target, ref = edge["target"], edge["ref"]
        pairs[frozenset((target, ref))].append(edge)
        neighbors[target].add(ref)
        neighbors[ref].add(target)

    def compatible(left, left_fact, right, right_fact):
        assignment = {left: left_fact, right: right_fact}
        for edge in pairs[frozenset((left, right))]:
            ref = assignment[edge["ref"]]
            if not edge_holds(edge, assignment[edge["target"]], ref):
                return False
        return True

    queue = deque((left, right) for left in neighbors for right in neighbors[left])
    while queue:
        left, right = queue.popleft()
        supported = {fact for fact in domains[left] if any(compatible(left, fact, right, other) for other in domains[right])}
        if domains[left] != supported:
            domains[left] = supported
            queue.extend((neighbor, left) for neighbor in neighbors[left] if neighbor != right)

    pending = set(neighbors)
    while pending:
        component = set()
        stack = [pending.pop()]
        while stack:
            node = stack.pop()
            component.add(node)
            additions = neighbors[node] & pending
            pending.difference_update(additions)
            stack.extend(sorted(additions))
        edge_count = sum(len(neighbors[node]) for node in component) // 2
        if edge_count < len(component):
            continue
        order = sorted(component, key=lambda node: (len(domains[node]), node))

        def has_witness(remaining, assignment):
            if not remaining:
                return True
            node, *rest = remaining
            return any(
                all(compatible(node, fact, other, assignment[other]) for other in neighbors[node] & assignment.keys())
                and has_witness(rest, {**assignment, node: fact})
                for fact in domains[node]
            )

        for node in order:
            rest = [other for other in order if other != node]
            domains[node] = {fact for fact in domains[node] if has_witness(rest, {node: fact})}


def rank_value(fact, key):
    return {"start_time": fact.start, "end_time": fact.end, "duration": fact.end - fact.start}[key]


def known_side(node):
    subject = bool(node.get("subject") or node.get("subject_candidates"))
    object_ = bool(node.get("object") or node.get("object_candidates"))
    if subject == object_:
        raise ValueError(f"Expected exactly one known entity in {node['id']}")
    return "object" if subject else "subject"


def render_time(raw, unit):
    if unit in {"year", "month"} and raw.casefold() not in OPEN_TIMES:
        return raw.split("-")[0] if unit == "year" else "-".join(raw.split("-")[:2])
    return raw


def render_range(start, end, unit):
    if unit == "tuple":
        # The Timeline combined-range labels serialize open endpoints as ISO datetimes.
        start = OPEN_TUPLE_ENDPOINTS.get(start.casefold(), start)
        end = OPEN_TUPLE_ENDPOINTS.get(end.casefold(), end)
        return f"({start}, {end})"
    return f"{start} and {end}"


def combined_interval(intervals, combine, *, positive_overlap=False):
    if combine == "intersection":
        left = max(intervals, key=lambda fact: (fact.start, fact.raw_start))
        right = min(intervals, key=lambda fact: (fact.end, fact.raw_end))
        return (left, right) if left.start + int(positive_overlap) <= right.end else None
    if combine != "union":
        raise ValueError(f"Unsupported interval operation {combine}")
    first, *following = sorted(intervals, key=lambda fact: (fact.start, fact.end, fact.raw_start))
    last = first
    for fact in following:
        if fact.start > last.end + 1:
            return None
        if fact.end > last.end:
            last = fact
    return first, last


MAX_UNION_PROOF_COMBINATIONS = 4096


def common_day_exists(groups, *, positive_overlap=False):
    """Check whether any choice shares a day, or a positive span for CRON."""
    events = sorted(
        (day, node, delta)
        for node, facts in enumerate(groups)
        for fact in facts
        if not positive_overlap or fact.end > fact.start
        for day, delta in ((fact.start, 1), (fact.end + (0 if positive_overlap else 1), -1))
    )
    active = [0] * len(groups)
    covered = 0
    for _, changes in groupby(events, key=lambda event: event[0]):
        for _, node, delta in changes:
            previously_covered = active[node] > 0
            active[node] += delta
            covered += (active[node] > 0) - previously_covered
        if covered == len(groups):
            return True
    return False


def connected_union_possible(groups):
    if prod(map(len, groups)) <= MAX_UNION_PROOF_COMBINATIONS:
        return any(combined_interval(intervals, "union") is not None
                   for intervals in product(*groups))

    # Any connected choice must fit inside one connected component of
    # the union of all candidates. A component can pass this necessary
    # test even when no choice of one fact per group spans it.
    intervals = sorted((fact.start, fact.end, node)
                       for node, facts in enumerate(groups) for fact in facts)
    component_end = MIN_TIME - 2
    component_nodes = set()
    for start, end, node in intervals:
        if start > component_end + 1:
            component_end = end
            component_nodes.clear()
        else:
            component_end = max(component_end, end)
        component_nodes.add(node)
        if len(component_nodes) == len(groups):
            return True
    return False


def stable_rank(domains, group, target, key, order):
    """Return a rank only when even independent choices cannot change it."""
    sign = -1 if order == "desc" else 1
    ranges = {}
    for node in group:
        if key == "duration" and any(f.start == MIN_TIME or f.end == MAX_TIME for f in domains[node]):
            return []
        values = [sign * rank_value(fact, key) for fact in domains[node]]
        ranges[node] = min(values), max(values)
    earliest, latest = ranges.pop(target)
    best = 1 + sum(high < earliest for _, high in ranges.values())
    worst = 1 + sum(low < latest for low, _ in ranges.values())
    return [str(best)] if best == worst else []


def execute(graph, domains):
    nodes = {node["id"]: node for node in graph["nodes"]}
    op = graph["operator"]
    kind = op["type"]
    group = op.get("group") or ([op["target"]] if op.get("target") else list(nodes))
    if set(group) - domains.keys():
        raise ValueError("Operator references an unknown node")
    statuses = {node: "EMPTY" if not facts else "BOUND" if len(facts) == 1 else "CANDIDATES" for node, facts in domains.items()}
    if kind in {"SELECT_ENTITY", "UNION", "INTERSECTION", "COUNT"}:
        for node in group:
            if domains[node]:
                statuses[node] = "BOUND_SET"
    if not all(domains.values()) and kind not in {"COUNT", "UNION", "INTERSECTION"}:
        return [], statuses
    if kind in {"SELECT_ENTITY", "UNION", "INTERSECTION"}:
        sets = [{getattr(fact, known_side(nodes[node])) for fact in domains[node]} for node in group]
        answers = set.intersection(*sets) if kind == "INTERSECTION" else set.union(*sets)
        return sorted(answers), statuses
    if kind == "COUNT":
        return [str(len(set().union(*(domains[node] for node in group))))], statuses
    if kind in {"TIME_RANGE", "DURATION"} and op.get("combine"):
        groups = [domains[node] for node in group]
        combine = op["combine"]
        positive_overlap = op.get("positive_overlap", False)
        if any(len(facts) != 1 for facts in groups):
            if combine == "intersection":
                possible = common_day_exists(groups, positive_overlap=positive_overlap)
            elif combine == "union":
                possible = connected_union_possible(groups)
            else:
                raise ValueError(f"Unsupported interval operation {combine}")
            return ([] if possible else ["No Answer"]), statuses
        combined = combined_interval([next(iter(facts)) for facts in groups], combine,
                                     positive_overlap=positive_overlap)
        if combined is None:
            return ["No Answer"], statuses
        first, last = combined
        if kind == "TIME_RANGE":
            return [render_range(first.raw_start, last.raw_end, op.get("unit"))], statuses
        if op.get("unit") == "cron_difference":
            return [f"{last.raw_end} - {first.raw_start}"], statuses
        if first.start == MIN_TIME or last.end == MAX_TIME:
            return [], statuses
        return [str(last.end - first.start)], statuses
    if kind in {"START_TIME", "END_TIME", "TIME_RANGE"}:
        facts = domains[group[0]]
        first = min(facts, key=lambda fact: (fact.start, fact.raw_start))
        last = max(facts, key=lambda fact: (fact.end, fact.raw_end))
        unit = op.get("unit")
        if kind == "TIME_RANGE":
            return [render_range(first.raw_start, last.raw_end, unit)], statuses
        raw = first.raw_start if kind == "START_TIME" else last.raw_end
        return [render_time(raw, unit)], statuses
    if kind in {"DURATION", "AVG_DURATION", "SUM_DURATION", "DURATION_COMPARE", "RANK_BY"}:
        if kind == "RANK_BY":
            return stable_rank(domains, group, op["target"], op.get("rank_key", "duration"),
                               op.get("order", "asc")), statuses
        if op.get("unit") == "cron_difference":
            # Identical lengths can refer to different literal pairs of dates.
            if any(len(domains[node]) != 1 for node in group):
                return [], statuses
            fact = next(iter(domains[group[0]]))
            return [f"{fact.raw_end} - {fact.raw_start}"], statuses
        values = {}
        for node in group:
            facts = domains[node]
            if kind == "DURATION_COMPARE" and op.get("open_unit") == "calendar":
                # Use the calendar limits serialized by TimelineICEWS for comparisons only.
                # Never expose differences of internal indexing sentinels as a duration.
                lengths = {(date.max.toordinal() if f.end == MAX_TIME else f.end)
                           - (date.min.toordinal() if f.start == MIN_TIME else f.start) for f in facts}
            elif any(f.start == MIN_TIME or f.end == MAX_TIME for f in facts):
                if kind == "DURATION" and len(facts) == 1 and op.get("open_unit") == "cron_difference":
                    fact = next(iter(facts))
                    return [f"{fact.raw_end} - {fact.raw_start}"], statuses
                return [], statuses
            else:
                lengths = {rank_value(fact, "duration") for fact in facts}
            if len(lengths) != 1:
                return [], statuses
            values[node] = lengths.pop()
        if kind == "DURATION_COMPARE":
            left, right = values.values()
            relation = "equals" if left == right else "shorter" if left < right else "longer"
            return [relation], statuses
        duration = sum(values.values())
        if kind == "AVG_DURATION":
            duration /= len(values)
        if op.get("unit") == "cron_duration":
            years, remainder = divmod(int(duration), 365)
            months, days = divmod(remainder, 30)
            return [f"{years} years, {months} months, {days} days, 0 hours, 0 minutes, 0 seconds"], statuses
        if op.get("unit") == "years":
            duration /= 365.25
        return [f"{duration:g}"], statuses
    raise ValueError(f"Unsupported operator {kind!r}")
