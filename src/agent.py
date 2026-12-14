"""Shared CGoT tool environment for supervised demonstrations and live policies."""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from string import ascii_letters, digits

from compiler import compact
from graph_agent import INSPECT, MAX_STEPS, SEARCH, STOP, State
from solver import known_side

DATASET = "TimelineCRON"
SYMBOLS = ascii_letters[26:] + ascii_letters[:26] + digits
RETRY, VERIFY, NEXT = "recompile()", "verify_graph()", "next_page()"
PAGE = 8
SYSTEM = """Control a temporal KG query. Reply with one listed letter only.
stop() returns the current first answer or gives up if empty. A promote action selects a listed answer and finishes.
search_vocab() shows alternative predicates. inspect_facts() checks reversed roles and time edges.
update_graph applies a previously inspected edit. recompile() requests another program.
verify_graph() checks the question against the KG. next_page() shows more candidates.
Use the query, time constraints and evidence. Never write an answer yourself."""


def dates(facts):
    """Bound the observation, never the candidate set or the constraint search."""
    spans = sorted({(f.raw_start, f.raw_end) for f in facts})
    labels = [a if a == b else a + ".." + b for a, b in spans]
    if len(labels) > 3:
        labels = [labels[0], "...", labels[-1]]
    return ", ".join(labels)


@dataclass(frozen=True)
class Request:
    kind: str
    messages: list
    options: tuple = ()
    slots: tuple = ()

    def allowed_tokens(self, symbols):
        return tuple(symbols[i] for i in self.slots) if self.slots else symbols[:len(self.options)]


@dataclass(frozen=True)
class Turn:
    kind: str
    prompt: tuple
    tokens: tuple
    text: str
    stopped: bool = True
    allowed: tuple = ()


@dataclass
class Episode:
    question: str
    state: State | None = None
    turns: list = field(default_factory=list)
    actions: list = field(default_factory=list)
    lookups: dict = field(default_factory=dict)
    visible: set = field(default_factory=set)
    answers: list = field(default_factory=list)
    evidence: object = None
    page: int = 0
    error: str = ""
    need_compile: bool = True
    done: bool = False
    dataset: str = DATASET

    @property
    def steps(self):
        # The initial compile costs one. A recompile() and its DSL are a single
        # operation. A terminal stop is free, as are automatic KG lookups.
        return 1 + sum(a != STOP for a in self.actions)

    def set_result(self):
        self.evidence = self.state.result if self.state else None
        self.answers = list(self.evidence.answers) if self.evidence else []
        self.error = self.evidence.error if self.evidence else self.error
        self.visible.clear()
        self.lookups.clear()
        self.page = 0

    def candidates(self):
        start = self.page * PAGE
        labels = self.answers[start:start + PAGE]
        witnesses = defaultdict(set)
        if self.evidence and self.evidence.graph["operator"]["type"] == "SELECT_ENTITY":
            graph = self.evidence.graph
            key = graph["operator"]["target"]
            node = next(n for n in graph["nodes"] if n["id"] == key)
            if self.evidence.domains.get(key):
                side = known_side(node)
                for fact in self.evidence.domains[key]:
                    candidate = getattr(fact, side)
                    if self.dataset == "MultiTQ":
                        candidate = candidate.replace("_", " ")
                    if candidate in labels:
                        witnesses[candidate].add(fact)
        return [{"index": start+i, "answer": a, "dates": dates(witnesses[a]),
                 "support": len(witnesses[a])} for i, a in enumerate(labels)]

    def request(self, compiler, *, verifier_enabled=True):
        if self.need_compile:
            retry = bool(self.turns)
            feedback = None
            if retry:
                feedback = self.error or "Recheck roles, event references and temporal constraints."
                feedback += "\nPrevious DSL:\n" + self.turns[0].text
            return Request("retry" if retry else "compile",
                           compiler.messages(self.question, self.dataset, feedback))
        options = [STOP]
        if RETRY not in self.actions:
            options.append(RETRY)
        info = {"question": self.question, "error": self.error, "actions": self.actions,
                "current": self.answers[:1], "total": len(self.answers), "candidates": self.candidates()}
        if self.state:
            info["graph"] = json.loads(self.state.observation())
            info["graph"].pop("question", None)
            info["observations"] = self.lookups
            if self.evidence is not self.state.result:
                info["verified_graph"] = self.evidence.graph
            options.extend(k for k in (SEARCH, INSPECT) if k not in self.lookups)
            options.extend(f"update_graph({k})" for k in sorted(self.visible))
            if self.dataset == DATASET and VERIFY not in self.actions:
                options.append(VERIFY)
        # No ranker can introduce an answer or discard alternatives.
        options.extend(f"promote({r['index']})" for r in info["candidates"] if r["index"] != 0)
        if len(self.answers) > (self.page+1)*PAGE and self.steps < MAX_STEPS:
            options.append(NEXT)
        if len(options) > len(SYMBOLS):
            raise ValueError("Action menu exceeds the tokenizer alphabet")
        # Leave the verifier's letter unused in ablations. Renumbering promote()
        # would change the other action logits even for an identical graph.
        can_verify = self.dataset == DATASET and verifier_enabled
        slots = tuple(i for i, action in enumerate(options) if can_verify or action != VERIFY)
        menu = "\n".join(f"{SYMBOLS[i]}. {options[i]}" for i in slots)
        system = SYSTEM if can_verify else SYSTEM.replace("verify_graph() checks the question against the KG. ", "")
        return Request("action", [{"role": "system", "content": system},
                                  {"role": "user", "content": compact(info) + "\n" + menu}],
                       tuple(options[i] for i in slots), slots)

    def apply(self, action, verifier):
        self.actions.append(action)
        if action == STOP:
            self.done = True
        elif action == RETRY:
            self.need_compile = True
        elif action in (SEARCH, INSPECT):
            observation, options = self.state.lookup(action)
            self.lookups[action] = observation
            self.visible.update(options)
        elif action.startswith("update_graph("):
            key = action[len("update_graph("):-1]
            if key not in self.visible:
                raise ValueError("Unseen edit")
            self.state.apply(key, self.state.version)
            self.set_result()
        elif action == VERIFY:
            # Reuse the frozen verifier only when chosen. It cannot salvage
            # an invalid parse or unconditionally overwrite the agent's choice.
            if self.dataset != DATASET or verifier is None:
                raise ValueError("Missing graph verifier")
            result = verifier.refine(self.question, self.answers)
            if result.proof:
                # The old verifier also provides a support-count ranking. The
                # agent itself decides whether to promote a supported candidate.
                self.answers = list(result.checked)
                self.evidence = result.proof
                self.page = 0
                self.error = ""
                self.lookups[VERIFY] = result.proof.reason
            else:
                self.lookups[VERIFY] = "No independent proof"
        elif action == NEXT:
            self.page += 1
        elif action.startswith("promote("):
            i = int(action[len("promote("):-1])
            if not self.page * PAGE <= i < min(len(self.answers), (self.page + 1)*PAGE):
                raise ValueError("Unlisted candidate")
            self.answers.insert(0, self.answers.pop(i))
            self.done = True
        else:
            raise ValueError("Unlisted action")
        if not self.need_compile and self.steps >= MAX_STEPS + 1:
            self.done = True

    def result(self):
        if not self.done:
            raise ValueError("Unfinished rollout")
        graph = self.evidence.graph if self.evidence else None
        domains = self.evidence.domains if self.evidence else {}
        complete = bool(self.answers and graph and domains and all(domains.values()))
        return {"answers": list(self.answers), "complete": complete, "steps": self.steps,
                "nodes": len(graph["nodes"]) if graph else 0, "actions": list(self.actions),
                "error": self.error, "graph": graph,
                "calls": len(self.turns), "generated": sum(len(t.tokens) for t in self.turns),
                "programs": [t.text for t in self.turns if t.kind != "action"]}


class Environment:
    def __init__(self, compiler, tools, verifier):
        self.compiler, self.tools, self.verifier = compiler, tools, verifier

    def run(self, questions, respond):
        """One output per input. respond() never receives grading metadata."""
        episodes = [Episode(q, dataset=self.tools.dataset) for q in questions]
        # Four paid actions, at most one recompile and one terminal choice.
        for _ in range(MAX_STEPS + 3):
            active = [e for e in episodes if not e.done]
            if not active:
                break
            requests = [e.request(self.compiler, verifier_enabled=self.verifier is not None) for e in active]
            turns = respond(requests)
            if len(turns) != len(active):
                raise ValueError("Incomplete policy response")
            pending = []
            for e, req, turn in zip(active, requests, turns):
                if turn.kind != req.kind or not turn.tokens or not turn.prompt:
                    raise ValueError("Missing sampled tokens")
                e.turns.append(turn)
                if req.options:
                    if turn.text not in req.options:
                        raise ValueError("Illegal policy action")
                    e.apply(turn.text, self.verifier)
                    continue
                e.need_compile = False
                e.state = None
                try:
                    if not turn.stopped:
                        raise ValueError("Truncated DSL")
                    g = self.tools.compile_dsl(e.question, turn.text)
                except (LookupError, ValueError, SyntaxError, TypeError, OverflowError, RecursionError) as exc:
                    e.error = " ".join(str(exc).split())[:200]
                    e.set_result()
                    if RETRY in e.actions:
                        e.done = True
                else:
                    pending.append((e, g))
            if pending:
                grounded = self.tools.bind([g for _, g in pending])
                if len(grounded) != len(pending):
                    raise RuntimeError("Incomplete grounding")
                for (e, _), bound in zip(pending, grounded):
                    e.state = State(self.tools, e.question, bound, review=True)
                    e.set_result()
                    if e.steps >= MAX_STEPS+1:
                        e.done = True
        if any(not e.done for e in episodes):
            raise RuntimeError("Trajectory exceeded action budget")
        return episodes
