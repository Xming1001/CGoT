"""Optional CRON verification after the agent. Input is limited to the question, KG and prediction.

No question ID, split, annotated event, answer type or target enters these functions.
The common solver and the default agent keep their original semantics.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from unicodedata import normalize

from solver import execute, known_side, solve, time_bounds


def text_key(text):
    return " ".join(normalize("NFKC", text).casefold().split())


def unique_names(names):
    """Case-insensitive aliases with collisions deliberately left unresolved."""
    table = {}
    for name in names:
        key = text_key(name)
        if table.setdefault(key, name) != name:
            table[key] = None
    return table


def splits(s):
    for m in re.finditer(" ", s):
        yield s[:m.start()], s[m.end():]


CUES = {
    "after": "AFTER", "later than": "AFTER", "following": "AFTER",
    "before": "BEFORE", "prior to": "BEFORE", "earlier than": "BEFORE",
    "in advance of": "BEFORE", "preceding": "BEFORE", "ahead of": "BEFORE", "early than": "BEFORE",
    "during": "DURING", "in the course of": "DURING", "temporally contains": "CONTAINS",
    "at the same time as": "EQUAL", "equal": "EQUAL", "starts": "STARTS",
    "startedby": "STARTED_BY", "finishes": "FINISHES", "finishedby": "FINISHED_BY",
    "meets": "MEETS", "metby": "MET_BY", "overlaps": "OVERLAPS", "overlappedby": "OVERLAPPED_BY",
}
CUE = re.compile(r"(?:^|(?<= ))(?:(\d+) days )?(" + "|".join(sorted(CUES, key=len, reverse=True)) + r") ")
WINDOW = re.compile(r"(.+) from (\d{4}-\d\d-\d\d) to (\d{4}-\d\d-\d\d)")
WHO = re.compile(r"who(?:/which organi[sz]ation)? (.+)")
ORG = r"which organi[sz]ation"
# Some natural questions contain a literal explanation in place of a time preposition.
# Accept only an unambiguous direction. Never evaluate the embedded dictionary.
META = re.compile(r"""\{['"]relation['"]:\s*['"]x ([<>]) y['"][^{}]*?['"]semantic['"]:\s*['"](before|after)['"]\}""")


def direction(match):
    sign, word = match.groups()
    return word if (sign == "<") == (word == "before") else match[0]


def edge_fields(cue):
    days, word = cue.groups()
    if days is None:
        return {"relation": CUES[word]}
    if word not in {"before", "after"} or len(days) > 7 or not int(days):
        return None
    return {"relation": "OFFSET_DAYS", "days": int(days) * (-1 if word == "before" else 1)}


@dataclass
class Solution:
    graph: dict
    domains: dict
    answers: list
    reason: str


@dataclass
class Decision:
    rank_only: list
    checked: list
    answers: list
    proof: Solution | None
    contradicted: bool


def run(index, graph, reason, *, indexed=True):
    domains, _ = solve(index, graph, indexed=indexed, propagate=indexed)
    answers, _ = execute(graph, domains)
    if not answers or not all(domains.values()):
        return None
    return Solution(graph, domains, answers, reason)


def support_order(graph, domains, answers):
    """One vote per distinct surviving target fact. Stable ties preserve the previous ordering."""
    op = graph["operator"]
    if op["type"] != "SELECT_ENTITY" or len(answers) <= 1:
        return answers
    target = op["target"]
    node = next(n for n in graph["nodes"] if n["id"] == target)
    side = known_side(node)
    counts = Counter(getattr(f, side) for f in set(domains[target]))
    if set(counts) != set(answers):
        raise ValueError("Candidate set differs from the executed graph")
    return sorted(answers, key=lambda s: -counts[s])


class CronRefiner:
    def __init__(self, index):
        self.index = index
        self.names = unique_names(index.entity_names)
        self.rels = unique_names(index.relation_names)

    def triple(self, text):
        """Locate an exact directed KG triple, allowing a comma before the object."""
        matches = set()
        for prefix, rest in splits(text):
            s = self.names.get(prefix)
            if not s:
                continue
            for raw, suffix in splits(rest):
                r = self.rels.get(raw.removesuffix(","))
                o = self.names.get(suffix)
                if r and o and any(f.relation == r for f in self.index.pairs.get((s, o), ())):
                    matches.add((s, r, o))
        if len(matches) == 1:
            return next(iter(matches))

    def target(self, text, *, allow_missing=False):
        """Resolve the known role and predicate, keeping the requested slot unbound."""
        choices = set()

        def add(side, ent, rel):
            name, label = self.names.get(ent), self.rels.get(rel)
            if name and label and (side, name, label) in self.index.adjacency:
                choices.add((side, name, label))

        who = WHO.fullmatch(text)
        if who:
            parts = list(splits(who[1]))
            for head, tail in parts:
                add("object", tail, head)
            if allow_missing and not choices and not any(h in self.rels for h, _ in parts):
                # A corrupt predicate can consist of an entity name. Discard it.
                # Only the object and temporal anchors may determine the new subject.
                suffixes = {self.names[o] for h, o in parts if self.names.get(o)
                            and (h == "[mask]" or self.names.get(h))
                            and ("object", self.names[o]) in self.index.relations_by_side}
                if len(suffixes) == 1:
                    return "object", next(iter(suffixes)), None
        passive = re.fullmatch(r"(.+) is (.+) by who", text)
        if passive:
            add("object", passive[1], passive[2])
        front = re.fullmatch(ORG + r" is (.+?) by (.+)", text)
        if front:
            add("subject", front[2], front[1])
            if not choices and front[1].endswith("ed"):
                add("subject", front[2], front[1][:-2])
        other = re.fullmatch(r"(.+) " + ORG, text) or re.fullmatch("in " + ORG + r",? (.+)", text)
        if other:
            for head, tail in splits(other[1]):
                add("subject", head, tail)
        if len(choices) == 1:
            return next(iter(choices))

    def parse(self, question):
        """Parse only complete, independently checkable entity constraints."""
        text = META.sub(direction, text_key(question).removesuffix("?"))
        if "{" in text or "}" in text:
            return None
        window = WINDOW.fullmatch(text)
        if window:
            try:
                if time_bounds(window[2])[0] > time_bounds(window[3])[1]:
                    return None
            except ValueError:
                return None
            target = self.target(window[1])
            return (target, [], [window[2], window[3]]) if target else None

        cues = list(CUE.finditer(text))
        if not 1 <= len(cues) <= 2:
            return None
        anchors = []
        if cues[0].start() == 0:
            if len(cues) > 1:
                return None
            parts = text[cues[0].end():].split(", ")
            valid = []
            for i in range(1, len(parts)):
                triple = self.triple(", ".join(parts[:i]))
                target = self.target(", ".join(parts[i:]))
                if triple and target:
                    valid.append((target, triple))
            if len(valid) != 1:
                return None
            target, triple = valid[0]
            anchors.append((edge_fields(cues[0]), triple))
        else:
            if len(cues) == 2 and any(not text[:m.start()].endswith(", ") for m in cues):
                return None
            head = text[:cues[0].start()].rstrip(", ")
            target = self.target(head, allow_missing=len(cues) == 2)
            if not target:
                return None
            for i, m in enumerate(cues):
                end = cues[i + 1].start() if i + 1 < len(cues) else len(text)
                anchors.append((edge_fields(m), self.triple(text[m.end():end].rstrip(", "))))
        side, known, predicate = target
        for edge, triple in anchors:
            if not edge or not triple:
                return None
            if predicate == triple[1] and known == triple[0 if side == "subject" else 2]:
                # The supposed anchor may just restate the target. Do not
                # infer a missing reference or promote the visible other role.
                return None
        return target, anchors, None

    def entity_solution(self, question, *, indexed=True):
        parsed = self.parse(question)
        if not parsed:
            return None
        (side, entity, relation), anchors, window = parsed
        refs, edges = [], []
        target = f"E{len(anchors) + 1}"
        for i, (fields, (s, r, o)) in enumerate(anchors, 1):
            refs.append({"id": f"E{i}", "subject": s, "relation": r, "object": o})
            edges.append({"target": target, "ref": f"E{i}", **fields})
        node = {"id": target, side: entity}
        if window:
            node.update(time=window, time_relation="EQUAL")
        graph = {"nodes": [*refs, node], "edges": edges,
                 "operator": {"type": "SELECT_ENTITY", "target": target}}
        if relation:
            node["relation"] = relation
            return run(self.index, graph, "explicit_window" if window else "explicit_edges", indexed=indexed)

        # Check all incoming predicates in a single solver pass. Each remaining
        # target fact has to satisfy BOTH anchors. Never bind the name in the gap.
        node["relation_candidates"] = sorted(self.index.relations_by_side[side, entity])
        result = run(self.index, graph, "missing_predicate", indexed=indexed)
        if not result:
            return None
        feasible = {f.relation for f in result.domains[target]}
        if len(feasible) == 1:
            node["relation"], = feasible
            del node["relation_candidates"]
        elif len(result.answers) == 1:
            # Several possible predicates, but the answer is invariant.
            node["relation_candidates"] = sorted(feasible)
        else:
            return None
        return result

    def interval_solution(self, question, answers, *, indexed=True):
        """A single reported interval must belong to a real fact, not two different tenures."""
        text = text_key(question).removesuffix("?")
        match = re.fullmatch(r"(from when to when did|during what time|how long did|what is the duration of) (.+)", text)
        if not match:
            return None
        triple = self.triple(match[2])
        if not triple:
            return None
        s, r, o = triple
        duration = match[1] in {"how long did", "what is the duration of"}
        op = {"type": "DURATION", "target": "E1", "unit": "cron_difference"} if duration else {
            "type": "TIME_RANGE", "target": "E1"}
        graph = {"nodes": [{"id": "E1", "subject": s, "relation": r, "object": o}],
                 "operator": op, "edges": []}
        domains, _ = solve(self.index, graph, indexed=indexed, propagate=indexed)
        facts = sorted(domains["E1"], key=lambda f: (f.start, f.end, f.evidence()))
        options = list(dict.fromkeys(execute(graph, {"E1": {f}})[0][0] for f in facts))
        if not options or (answers and answers[0] in options):
            return None
        return Solution(graph, domains, options, "observed_intervals")

    def stable_comparison(self, question, *, indexed=True):
        """A comparison may be provable even when the lengths themselves are not unique."""
        text = text_key(question).removesuffix("?")
        match = re.fullmatch(r"is the duration of (.+) (?:longer|shorter|equals) the duration of (.+)", text)
        if not match:
            return None
        nodes = []
        for i, raw in enumerate(match.groups(), 1):
            triple = self.triple(raw)
            if not triple:
                return None
            s, r, o = triple
            nodes.append({"id": f"E{i}", "subject": s, "relation": r, "object": o})
        graph = {"nodes": nodes, "edges": [], "operator": {"type": "DURATION_COMPARE", "group": ["E1", "E2"]}}
        domains, _ = solve(self.index, graph, indexed=indexed, propagate=indexed)
        if not all(domains.values()):
            return None
        a, b = [{f.end - f.start for f in domains[k]} for k in ("E1", "E2")]
        if max(a) < min(b):
            value = "shorter"
        elif min(a) > max(b):
            value = "longer"
        elif len(a) == 1 and a == b:
            value = "equals"
        else:
            return None
        return Solution(graph, domains, [value], "stable_comparison")

    def refine(self, question, answers, *, indexed=True):
        """Check explicit contradictions before changing a nonempty result.

        The count-only ablation can never change the answer set. For unknown
        predicates the extracted candidate set is independent of the old guess.
        """
        proof = (self.entity_solution(question, indexed=indexed)
                 or self.interval_solution(question, answers, indexed=indexed)
                 or self.stable_comparison(question, indexed=indexed))
        if not proof:
            return Decision(answers, answers, answers, None, False)
        before, supported = set(answers), set(proof.answers)
        contradicted = bool(before - supported)
        rank_only = answers
        if before == supported:
            rank_only = support_order(proof.graph, proof.domains, answers)
        if not before or contradicted or proof.reason == "missing_predicate":
            checked = proof.answers
            final = support_order(proof.graph, proof.domains, checked)
        else:
            checked, final = answers, rank_only
        return Decision(rank_only, checked, final, proof, contradicted)
