"""Score completed episodes. No gold labels or question types go to the policy."""
import re
import string
from collections import Counter, defaultdict
from datetime import date
from decimal import Decimal

PUNCT = str.maketrans("", "", string.punctuation)
ZERO_UNITS = re.compile(r"\b(\d+(?:\.\d+)?|zero)\s*(?:years?|months?|weeks?|days?|hours?|minutes?|seconds?|duration)\b", re.IGNORECASE)
ZERO_SPAN = re.compile(r"\((\d{4}-\d\d-\d\d),\s*(\d{4}-\d\d-\d\d)\)|(\d{4}-\d\d-\d\d) (?:-|and) (\d{4}-\d\d-\d\d)")


def normalize(text):
    return " ".join(re.sub(r"\b(?:the|a|an)\b", " ", text.lower().translate(PUNCT)).split())


def null_duration(text):
    text = text.strip()
    if normalize(text) == "no answer" or re.fullmatch(r"0+(?:\.0+)?", text):
        return True
    match = ZERO_SPAN.fullmatch(text)
    if match:
        start, end = [v for v in match.groups() if v]
        try:
            return date.fromisoformat(start) == date.fromisoformat(end)
        except ValueError:
            return False
    values = ZERO_UNITS.findall(text)
    rest = re.sub(r"\band\b|[\s,().]", "", ZERO_UNITS.sub("", text), flags=re.IGNORECASE)
    return bool(values) and not rest and all(v.lower() == "zero" or Decimal(v).is_zero() for v in values)


def grade(answers, expected):
    if expected is None:
        correct = [null_duration(x) for x in answers]
        return bool(correct and correct[0]), bool(correct and all(correct)), float(bool(correct and all(correct)))
    gold = set(map(normalize, expected))
    preds = set(map(normalize, answers))
    return (bool(answers) and normalize(answers[0]) in gold, preds == gold,
            2 * len(preds & gold) / max(1, len(preds) + len(gold)))


# The budget comes from the dataset, never from the number of generated events.
BUDGET = {"Single": 1, "Multiple": 2, "simple": 1, "medium": 2, "complex": 3}
OPERATORS = {
    "entity": {"SELECT_ENTITY", "INTERSECTION", "UNION"},
    "subject": {"SELECT_ENTITY"}, "object": {"SELECT_ENTITY"},
    "time": {"START_TIME", "END_TIME"},
    "timestamp_start": {"START_TIME"}, "timestamp_end": {"END_TIME"},
    "timestamp_range": {"TIME_RANGE"}, "relation_union_or_intersection": {"TIME_RANGE"},
    "duration": {"DURATION"},
    "relation_duration": {"AVG_DURATION", "SUM_DURATION", "DURATION_COMPARE", "DURATION", "TIME_RANGE"},
    "relation_ranking": {"RANK_BY"},
}


def covers_query(graph, kind):
    """Require the expected answer type and evidence connected to the returned value."""
    op = graph["operator"]
    if op["type"] not in OPERATORS[kind]:
        return False
    live = set(op.get("group", []))
    if op.get("target"):
        live.add(op["target"])
    # The solver prunes both endpoints of a time constraint. Direction matters
    # when solving BEFORE/AFTER, but either endpoint can support the output.
    neighbors = defaultdict(set)
    for edge in graph["edges"]:
        target, ref = edge["target"], edge["ref"]
        neighbors[target].add(ref)
        neighbors[ref].add(target)
    pending = list(live)
    while pending:
        unseen = neighbors[pending.pop()] - live
        live.update(unseen)
        pending.extend(unseen)
    return bool(live) and live == {node["id"] for node in graph["nodes"]}


def score(result, sample, extra_cost=0.05):
    """One execution reward for all tasks. EM and F1 are reporting metrics."""
    hit, exact, f1 = grade(result["answers"], sample["expected"])
    success = bool(hit and result["complete"] and covers_query(result["graph"], sample["answer_type"]))
    budget = BUDGET[sample["level"]]
    extra = max(0, result["steps"] - budget)
    reward = float(success) - extra_cost * extra
    return {**result, "id": sample["id"], "level": sample["level"], "type": sample["type"],
            "null_duration": sample["expected"] is None, "hits_at_1": hit, "exact_set_em": exact,
            "f1": f1, "budget": budget, "extra": extra, "success": success, "reward": reward}


class Metrics:
    def __init__(self):
        self.groups = defaultdict(Counter)

    def add(self, r):
        for key in ("overall", "level/" + r["level"], "type/" + r["type"],
                    "null_duration" if r["null_duration"] else "non_null"):
            group = self.groups[key]
            group["n"] += 1
            group["empty"] += not r["answers"]
            for field in ("hits_at_1", "exact_set_em", "f1", "steps", "calls", "extra", "reward"):
                group[field] += r[field]

    def report(self):
        return {key: {"n": c["n"], "hits": c["hits_at_1"], "exact": c["exact_set_em"],
                      "empty": c["empty"], **{k: v/c["n"] for k, v in c.items() if k not in ("n", "empty")}}
                for key, c in self.groups.items()}
