"""Bounded graph repair on top of the unmodified CGoT compiler and solver.

The model only controls read tools and an index into proposed edits. No free
text can become an answer, ID, constant, operator or Python expression.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field

from compiler import compact, normalize_graph
from compiler_dsl import DSLCompilerV2
from grounding import recover_explicit_pair_relations
from solver import UNBOUNDED, execute, explicit_box, solve

SLOTS = ("subject", "relation", "object")
INVERSE = {"BEFORE": "AFTER", "AFTER": "BEFORE", "MEETS": "MET_BY", "MET_BY": "MEETS",
           "CONTAINS": "DURING", "DURING": "CONTAINS", "OVERLAPS": "OVERLAPPED_BY",
           "OVERLAPPED_BY": "OVERLAPS"}
SEARCH, INSPECT, STOP = "search_vocab()", "inspect_facts()", "stop()"
MENU = {SEARCH: "R", INSPECT: "ST"}
MAX_STEPS = 4


def display_answers(dataset, answers):
    return [answer.replace("_", " ") for answer in answers] if dataset == "MultiTQ" else answers


class Tools:
    def __init__(self, index, grounder, dataset):
        self.index, self.grounder, self.dataset = index, grounder, dataset
        self.parser = DSLCompilerV2()

    def compile_dsl(self, question, dsl):
        graph = self.parser.parse(dsl, self.dataset)
        return recover_explicit_pair_relations(self.index, graph, question)[0]

    def bind(self, graphs):
        return self.grounder.ground_graphs(graphs, 3, 5)

    def search_vocab(self, query, kind="relation", top_k=5):
        if kind not in {"relation", "entity"} or not 1 <= top_k <= 10 or not query.strip():
            raise ValueError("Invalid vocabulary request")
        self.grounder._remember_queries([query])
        self.grounder._rank_mentions(kind, [query], top_k)
        return list(self.grounder.ranks[kind][query][:top_k])

    def inspect_facts(self, subject=None, relation=None, obj=None, limit=3, bounds=UNBOUNDED):
        if not (subject or obj) or not 0 <= limit <= 10:
            raise ValueError("A bound entity and a limit of 0..10 are required")
        node = {"subject": subject, "relation": relation, "object": obj}
        if bounds == UNBOUNDED and not limit and relation and (not subject or not obj):
            bucket = self.index.adjacency.get(("subject" if subject else "object", subject or obj, relation))
            return {"total": len(bucket.by_start) if bucket else 0, "sample": []}
        facts = self.index.query(node, bounds, {"scanned": 0})
        sample = sorted(f.evidence() for f in facts)[:limit] if limit else []
        return {"total": len(facts), "sample": sample}

    def update_graph(self, bound, edit):
        """Copy-on-write. Rebuild normalized nodes and all affected candidate slots."""
        graph = deepcopy(bound)
        nodes = {n["id"]: n for n in graph["nodes"]}
        if not edit.targets or len(set(edit.targets)) != len(edit.targets):
            raise ValueError("Expected distinct targets")
        if edit.kind in ("R", "S"):
            for key in edit.targets:
                n = nodes[key]
                raw = n["mentions"]
                if edit.kind == "R":
                    if edit.value not in self.index.relation_names:
                        raise ValueError("Unbound relation")
                    raw["relation"] = edit.value
                    n["relation_candidates"] = [edit.value]
                else:
                    for data, suffix in ((raw, ""), (n, "_candidates")):
                        a, b = "subject" + suffix, "object" + suffix
                        left, right = data.pop(a, None), data.pop(b, None)
                        if left:
                            data[b] = left
                        if right:
                            data[a] = right
                # Otherwise normalize_node falls back to stale top-level values.
                for role in SLOTS:
                    n.pop(role, None)
        elif edit.kind == "T":
            pos, = edit.targets
            if type(pos) is not int or not 0 <= pos < len(graph["edges"]):
                raise ValueError("Unknown edge")
            edge = graph["edges"][pos]
            if edge["relation"] == "OFFSET_DAYS":
                edge["days"] = -edge["days"]
            else:
                edge["relation"] = INVERSE[edge["relation"]]
        else:
            raise ValueError("Unsupported patch type")
        clean = normalize_graph(graph, self.dataset)
        for n in clean["nodes"]:
            for role in SLOTS:
                if role in n:
                    key = role + "_candidates"
                    n[key] = nodes[n["id"]][key]
                    if not n[key]:
                        raise ValueError("No binding for edited role")
        return clean

    def solve_and_execute(self, bound, *, indexed=True):
        """Same Top-1 then widen entities to three policy as the default pipeline."""
        for width in (1, 3):
            graph = {**bound, "nodes": [
                {k: (v[:1 if k == "relation_candidates" else width] if k.endswith("_candidates") else v)
                 for k, v in n.items()} for n in bound["nodes"]]}
            try:
                domains, _ = solve(self.index, graph, indexed=indexed)
                answers, status = execute(graph, domains)
            except (KeyError, TypeError, ValueError, OverflowError, RecursionError) as error:
                return Result(graph, {}, [], {}, width, str(error))
            if answers:
                break
        return Result(graph, domains, display_answers(self.dataset, answers), status, width)


@dataclass
class Result:
    graph: dict
    domains: dict
    answers: list
    status: dict
    width: int
    error: str = ""

    @property
    def complete(self):
        return bool(self.answers and self.domains and all(self.domains.values()))

    def evidence(self):
        return {k: sorted(list(f.evidence()) for f in v) for k, v in self.domains.items()}


@dataclass(frozen=True)
class Edit:
    kind: str
    targets: tuple
    value: str = ""
    rank: int = 0

    def describe(self, graph):
        if self.kind == "T":
            edge = graph["edges"][self.targets[0]]
            label = edge["relation"]
            rel = f"offset {-edge['days']} days" if label == "OFFSET_DAYS" else INVERSE[label]
            return f"{edge['target']} {rel} {edge['ref']}"
        verb = "set predicate " + self.value if self.kind == "R" else "swap subject and object"
        return f"{','.join(self.targets)} {verb}"


def edit_menu(bound):
    """Ordered without access to labels. One atomic change, no relaxed filters."""
    groups = {}
    for n in bound["nodes"]:
        groups.setdefault(n["relation"], []).append(n)
    for pos in range(1, 5):
        for group in groups.values():
            choices = group[0]["relation_candidates"]
            if len(choices) > pos:
                yield Edit("R", tuple(n["id"] for n in group), choices[pos], pos + 1)
    ids = tuple(n["id"] for n in bound["nodes"])
    for key in ids:
        yield Edit("S", (key,))
    if len(ids) > 1:
        yield Edit("S", ids)
    for pos, edge in enumerate(bound["edges"]):
        if edge["relation"] in INVERSE or edge.get("days"):
            yield Edit("T", (pos,))


@dataclass
class Option:
    id: str
    edit: Edit
    width: int
    counts: list
    answers: tuple  # for offline comparisons only, excluded from all observations


@dataclass
class State:
    tools: Tools
    question: str
    bound: dict
    version: int = 0
    history: list = field(default_factory=list)
    # Only the interactive policy may request edits for an existing answer.
    review: bool = False

    def __post_init__(self):
        self.result = self.tools.solve_and_execute(self.bound)
        self.options = {}
        self.attempts = 0

    def propose(self):
        if (self.result.answers and not self.review) or self.attempts:
            return self.options
        for edit in edit_menu(self.bound):
            self.attempts += 1
            candidate = self.tools.update_graph(self.bound, edit)
            result = self.tools.solve_and_execute(candidate)
            if result.complete:
                number = 1 + sum(k.startswith(edit.kind) for k in self.options)
                key = f"{edit.kind}{number}"
                self.options[key] = Option(key, edit, result.width, [len(v) for v in result.domains.values()],
                                           tuple(result.answers))
        return self.options

    def baseline(self, kinds="RS", max_rank=5):
        return next((p for p in self.propose().values()
                     if p.edit.kind in kinds and p.edit.rank <= max_rank), None)

    def apply(self, key, expected_version):
        """Commit only a successful, previously proposed edit at the same revision."""
        if expected_version != self.version or key not in self.options or (self.result.answers and not self.review):
            raise ValueError("Unlisted edit, stale version or completed graph")
        option = self.options[key]
        bound = self.tools.update_graph(self.bound, option.edit)
        result = self.tools.solve_and_execute(bound)
        if not result.complete or tuple(result.answers) != option.answers:
            raise ValueError("Proposed edit no longer has a complete solution")
        self.history.append((self.bound, self.result, self.options, self.attempts))
        self.bound, self.result = bound, result
        self.version += 1
        self.options, self.attempts = {}, 0
        return result

    def rollback(self):
        self.bound, self.result, self.options, self.attempts = self.history.pop()
        self.version += 1

    def observation(self):
        summary = []
        for n in self.bound["nodes"]:
            s, r, o = [n.get(k + "_candidates", [None])[0] for k in SLOTS]
            raw = self.tools.inspect_facts(s, r, o, 0)["total"]
            window = self.tools.inspect_facts(s, r, o, 0, explicit_box(n))["total"] if n.get("time") else raw
            summary.append({
                "id": n["id"], "fact": [s or "?x", r, o or "?x"], "phrase": n["relation"],
                **{k: n[k] for k in ("time", "time_relation", "selection", "selection_key") if k in n},
                "counts": [raw, window, len(self.result.domains.get(n["id"], ()))],
            })
        return compact({"dataset": self.tools.dataset, "question": self.question, "events": summary,
                        "constraints": self.bound["edges"], "return": self.bound["operator"],
                        "error": self.result.error or ("" if self.result.answers else "empty")})

    def lookup(self, tool):
        if tool not in MENU:
            raise ValueError("Unknown read tool")
        lines = []
        exposed = set()
        for key, p in self.propose().items():
            if p.edit.kind in MENU[tool]:
                exposed.add(key)
                lines.append(f"{key} {p.edit.describe(self.bound)} | entity K={p.width}, facts={p.counts}")
        return ("Tool result\n" + ("\n".join(lines) or "No complete edits. Try the other tool.")), exposed
