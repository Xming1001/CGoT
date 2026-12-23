"""One conversation owns one evolving graph, never the shared KG index."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from html import escape
import json

from .bi_layer_graph import BiLayerEvidenceGraph
from .prompts import ProtocolError, SYSTEM_PROMPT, feedback, has_think, parse_action
from .readout import readout
from .schema import NEG_INF, POS_INF

DEFAULT_MAX_TURNS = 12
REPAIR_PENALTY = 0.03


@dataclass
class TraceStats:
    updates: int = 0
    bindings: int = 0
    tightenings: int = 0
    corrected: bool = False
    repeats: int = 0
    soft_errors: int = 0
    recovered: int = 0
    requests: Counter = field(default_factory=Counter)
    context_tokens: list[int] = field(default_factory=list)
    think_flags: list[bool] = field(default_factory=list)


def _triple(edge):
    return edge.subj, edge.rel, edge.obj


def render_state(graph, tokenizer=None):
    lines = ["[Structure Layer] target=" + graph.target_expr]
    for key, e in graph.edges.items():
        count = sum(len(b.spans) for b in e.bindings)
        status = e.status
        if count:
            status += f": {len(e.bindings)} triples, {count} spans"
        elif e.notes:
            status += " " + e.notes
        lines.append(f"{key}: ({e.subj}) --[{e.rel}]--> ({e.obj}) [{status}]")
        if not graph.timeline_enabled:
            for b in e.bindings:
                for s in b.spans:
                    lines.append(f"  {b.subj} -> {b.obj} {s}")
    if graph.timeline_enabled:
        timeline = graph.timeline()
        lines.append(f"[Timeline Layer] {len(timeline)} spans")
        topology = graph.describe_topology()
        if topology:
            lines.append(topology)
        windows = {k: graph.compute_active_window(k) for k in graph.edges}
        for cid in graph.constraints:
            lines.append(graph.describe_constraint(cid))
        for k, w in windows.items():
            if graph.edges[k].status in ("DRAFT", "EMPTY") and w.bounds != (NEG_INF, POS_INF):
                lines.append(f"{k} Active Window: {w.describe()}")
        for i, (key, subj, _, obj, span) in enumerate(timeline, 1):
            duration = ("open" if span.ts == NEG_INF or span.te == POS_INF
                        else f"{span.dur_days}d")
            gaps = "".join(f" gap({ref})={gap}d" for ref, gap in windows[key].gaps(span))
            lines.append(f"{i}) {key} {subj} -> {obj} {span} dur={duration}{gaps}")
    return feedback("gq_state", f'step="{graph.step}"', lines, tokenizer)


class BiLayerEnv:
    def __init__(self, engine, *, tokenizer=None, max_turns=DEFAULT_MAX_TURNS, timeline=True, dynamic=True,
                 max_retries=2):
        if type(max_retries) is not int or not 0 <= max_retries <= 2:
            raise ValueError("Each episode permits at most two repairs")
        self.max_retries = max_retries
        self.engine = engine
        self.tokenizer = tokenizer
        self.max_turns = max_turns
        self.timeline = timeline
        self.dynamic = dynamic

    def reset(self, question, hint="", *, system_prompt=SYSTEM_PROMPT):
        self.question = question
        self.graph = None
        self.pending = None
        self.answer = None
        self.readout_spec = None
        self.last_error = None
        self.error = None
        self.turns = 0
        self.done = False
        self.stats = TraceStats()
        prompt = question + (f"\nAnswerFormatHint: {hint}" if hint else "")
        self.messages = [{"role": "system", "content": system_prompt},
                         {"role": "user", "content": prompt}]
        return prompt, {}

    def _evolve(self, ops):
        graph = self.graph
        if self.pending is None:
            raise ProtocolError("Retrieve one edge before evolving")
        if not self.dynamic and any(op["op"] not in ("bind_cands", "bind_group", "bind_slice_all")
                                    for op in ops):
            raise ProtocolError("G0 is locked in the static ablation")
        updated = graph.evolve(ops)
        result = render_state(updated, self.tokenizer)
        stats = replace(self.stats, updates=self.stats.updates + 1)
        for k, old in graph.edges.items():
            new = updated.edges[k]
            if old.status in ("DRAFT", "EMPTY") and new.status == "BOUND":
                stats.bindings += 1
            if _triple(old) != _triple(new) or old.status != "PRUNED" and new.status == "PRUNED":
                stats.corrected = True
            if (new.status in ("DRAFT", "EMPTY") and
                    updated.compute_active_window(k).narrower_than(graph.compute_active_window(k))):
                stats.tightenings += 1
        if graph.constraints != updated.constraints or graph.edges.keys() != updated.edges.keys():
            stats.corrected = True
        self.stats = stats
        self.graph, self.pending = updated, None
        return result

    def _transition(self, tag, payload):
        if self.graph is None:
            if tag != "init_gq":
                raise ProtocolError("Initialize the graph first")
            graph = BiLayerEvidenceGraph.from_init(self.question, payload)
            graph.timeline_enabled = self.timeline
            if not self.dynamic:
                self.engine.lock_initial(graph)
            result = render_state(graph, self.tokenizer)
            self.graph = graph
            return result
        if tag == "retrieve":
            key = payload["edge_id"]
            if self.pending is not None and self.pending != key:
                raise ProtocolError("Refine the same edge or evolve first")
            # A failed observation (including an oversized header) must not
            # invalidate the current handle set.
            trial = replace(self.graph)
            lines = self.engine.retrieve(trial, payload, static=not self.dynamic)
            mode = payload["mode"]
            result = feedback("evidence", f'edge="{key}" mode="{mode}"', lines, self.tokenizer)
            request = (key, mode, payload.get("t_cond"))
            self.stats.repeats += int(self.stats.requests[request] > 0)
            self.stats.requests[request] += 1
            self.graph, self.pending = trial, key
            return result
        if tag == "evolve":
            return self._evolve(payload["ops"])
        if tag == "answer" and self.pending is None:
            if isinstance(payload, dict):
                values = readout(self.graph, payload)
                # Keep commas, semicolons and multi-answer names lossless.
                self.answer = json.dumps(values, ensure_ascii=False)
                self.readout_spec = payload
            else:
                self.answer = payload
            return ""
        raise ProtocolError("Unexpected action in current state")

    def step(self, action):
        """Gym-style step. Only the separate scorer has access to answer labels."""
        if self.done:
            raise RuntimeError("Call reset before starting another episode")
        self.turns += 1
        self.stats.think_flags.append(has_think(action))
        self.messages.append({"role": "assistant", "content": action})
        try:
            observation = self._transition(*parse_action(action))
        except (ValueError, KeyError, TypeError, AttributeError, OverflowError, RecursionError) as exc:
            detail = " ".join(str(exc).split())[:155]
            self.last_error = f"{type(exc).__name__}: {detail}"
            if self.stats.soft_errors < self.max_retries and self.turns < self.max_turns:
                self.stats.soft_errors += 1
                required = ("Start with init_gq." if self.graph is None else
                            f"Refine or evolve {self.pending}." if self.pending else
                            "Correct the action.")
                safe = escape(detail, quote=False).encode("utf-8", "replace")[:156].decode("utf-8", "ignore")
                observation = f"<error>{safe} {required[:64]}</error>"
                self.messages.append({"role": "user", "content": observation})
                return observation, -REPAIR_PENALTY, False, False, {
                    "retry": self.stats.soft_errors, "soft_error": True}
            self.error = self.last_error
            self.done = True
            return "", -0.2, True, False, {"error": self.error}
        if self.last_error is not None:
            self.stats.recovered += 1
            self.last_error = None
        if observation:
            self.messages.append({"role": "user", "content": observation})
        terminal = self.answer is not None
        truncated = self.turns >= self.max_turns and not terminal
        self.done = terminal or truncated
        return observation, 0.0, terminal, truncated, {"answer": self.answer, "step": self.graph.step}
