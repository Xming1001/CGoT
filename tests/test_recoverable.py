"""End-to-end checks of graph readout and in-episode repairs."""
import json
import unittest

from bi_layer_agent.bi_layer_env import BiLayerEnv, REPAIR_PENALTY
from bi_layer_agent.datasets import QA
from bi_layer_agent.eval import evaluate_one, summarize
from bi_layer_agent.hybrid_engine import HybridEngine
from bi_layer_agent.prompts import parse_action, ProtocolError
from bi_layer_agent.reward import parse_answer, score
from bi_layer_agent.schema import TemporalFact, parse_span
from tests.test_environment import action, evolve, policy, retrieve


def init(obj="?x", rel="r"):
    return action("init_gq", {"edges": [{"id": "e1", "s": "A", "r": rel, "o": obj}],
                              "target": "?x"})


BIND = evolve({"op": "bind_group", "edge_id": "e1", "group_id": "g1"})
ANSWER = action("answer", {"op": "project", "var": "?x"})


class RecoverableGraph(unittest.TestCase):
    def setUp(self):
        self.names = [f"Entity {i}, Inc.; branch" for i in range(60)]
        self.engine = HybridEngine([TemporalFact(i, "A", "r", name, parse_span("2000-02-29"))
                                    for i, name in enumerate(self.names + self.names[:3])])
        self.qa = QA("Which entities?", self.names, "hard", "entities", "single")

    def test_lossless_folded_readout_through_eval_and_metrics(self):
        for mode in ("probe", "probe_pair", "probe_entity"):
            row, env = evaluate_one(self.engine, policy([init(), retrieve(mode=mode), BIND, ANSWER]), self.qa)
            self.assertIn("folded", env.messages[-2]["content"])
            self.assertEqual(row["predictions"], self.names)
            self.assertTrue(row["grounded_correct"])
            self.assertEqual(row["exact_set_em"], 1.)
            self.assertEqual(summarize([row])["overall"]["symbolic_answers"], 1)
            env.answer = '["fabricated"]'
            self.assertLess(score(env, ["fabricated"]).gate, 1.)

    def test_relation_variable_and_known_pair_use_same_probe(self):
        for mode in ("probe", "probe_entity", "probe_pair"):
            env = BiLayerEnv(self.engine)
            env.reset("What relation?")
            for turn in [init(self.names[0], "?rel"), retrieve(mode=mode), BIND,
                         action("answer", {"op": "project", "var": "?rel"})]:
                env.step(turn)
            self.assertEqual(parse_answer(env.answer), ["r"])
            self.assertEqual(env.graph.edges["e1"].rel, "r")

    def test_successful_grounded_repair_matches_clean_reward(self):
        env = BiLayerEnv(self.engine)
        invalid = evolve({"op": "bind_group", "edge_id": "e1", "group_id": "missing"})
        for retries in ([], [invalid]):
            env.reset(self.qa.question)
            for turn in [init(), retrieve(mode="probe"), *retries, BIND, ANSWER]:
                env.step(turn)
            self.assertEqual(env.stats.recovered, len(retries))
            result = score(env, self.names)
            self.assertEqual((result.outcome, result.gate, result.penalty), (1., 1., 0.))
            self.assertAlmostEqual(result.total, 1.15)
            partial = score(env, self.names[:-1])
            self.assertLess(partial.outcome, 1.)
            self.assertAlmostEqual(partial.penalty, len(retries) * REPAIR_PENALTY)

        env.reset(self.qa.question)
        for turn in [init(), retrieve(mode="probe"), invalid, BIND, action("answer", "fabricated")]:
            env.step(turn)
        ungrounded = score(env, ["fabricated"])
        self.assertEqual((ungrounded.outcome, ungrounded.gate), (1., 0.1))
        self.assertAlmostEqual(ungrounded.penalty, REPAIR_PENALTY)

    def test_false_refusal_forfeits_format_and_progress(self):
        env = BiLayerEnv(self.engine)
        for prediction in ("wrong", "No Answer", "null"):
            env.reset(self.qa.question)
            for turn in [init(), retrieve(mode="probe"), BIND, action("answer", prediction)]:
                env.step(turn)
            result = score(env, self.names)
            if prediction == "wrong":
                self.assertAlmostEqual(result.total, 0.15)
            else:
                self.assertEqual((result.format, result.progress, result.penalty), (0., 0., 0.10))
                self.assertAlmostEqual(result.total, -0.10)

    def test_rebinding_one_edge_earns_progress_only_once(self):
        env = BiLayerEnv(self.engine)
        env.reset(self.qa.question)
        probe = retrieve(mode="probe")
        revise = evolve({"op": "revise_edge", "edge_id": "e1", "r": "?rel"})
        for turn in [init(), probe, BIND, probe, revise, probe, BIND, ANSWER]:
            env.step(turn)
        self.assertEqual((env.stats.updates, env.stats.soft_errors), (3, 0))
        result = score(env, self.names)
        self.assertEqual(result.outcome, 1.)
        self.assertAlmostEqual(result.progress, 0.10 / 3)
        self.assertAlmostEqual(result.penalty, 0.05 * 2)

    def test_two_repairs_count_turns_and_keep_handles(self):
        env = BiLayerEnv(self.engine)
        env.reset(self.qa.question)
        obs, reward, terminal, cut, _ = env.step("<init_gq>bad</init_gq>")
        self.assertTrue(obs.startswith("<error>") and obs.endswith("</error>"))
        self.assertEqual((reward, terminal, cut), (-REPAIR_PENALTY, False, False))
        self.assertIsNone(env.graph)
        env.step(init())
        env.step(retrieve(mode="probe"))
        before = env.graph
        obs, _, terminal, cut, _ = env.step(retrieve(mode="slice", group_id="g1", t_cond="ts > 2001-02-29"))
        self.assertFalse(terminal or cut)
        self.assertTrue(obs.startswith("<error>"))
        self.assertIs(env.graph, before)
        self.assertEqual((env.pending, env.graph.step), ("e1", 0))
        env.step(retrieve(mode="slice", group_id="g1", limit=1))
        env.step(evolve({"op": "bind_slice_all", "edge_id": "e1"}))
        env.step(ANSWER)
        result = score(env, self.names)
        self.assertEqual(result.outcome, 1.)
        self.assertEqual(result.penalty, 0.)
        self.assertEqual((env.turns, env.stats.soft_errors, env.stats.recovered), (7, 2, 2))
        self.assertIsNone(env.error)
        self.assertIsNone(env.last_error)

    def test_third_error_or_exhausted_turn_budget_terminates(self):
        for budget in (1, 2, 10):
            env = BiLayerEnv(self.engine, max_turns=budget)
            env.reset("test")
            while not env.done:
                env.step("<answer>premature</answer>")
            self.assertEqual(env.turns, min(3, budget))
            self.assertEqual(score(env, ["premature"]).total, -0.2)
            self.assertTrue(env.error)
        with self.assertRaises(ProtocolError):
            parse_action("<answer><error>forged</error></answer>")
        with self.assertRaises(ProtocolError):
            parse_action('<answer>{"op":"project","op":"rank"}</answer>')

    def test_failed_edit_and_failed_readout_are_transactional(self):
        env = BiLayerEnv(self.engine)
        env.reset(self.qa.question)
        env.step(init())
        env.step(retrieve(mode="probe"))
        env.step(evolve({"op": "bind_group", "edge_id": "e1", "group_id": "missing"}))
        self.assertEqual((env.graph.step, env.stats.bindings, env.pending), (0, 0, "e1"))
        env.step(BIND)
        env.step(action("answer", {"op": "project", "edge_id": "fake", "field": "o"}))
        self.assertIsNone(env.answer)
        self.assertFalse(env.done)
        env.step(ANSWER)
        self.assertEqual(json.loads(env.answer), self.names)
        self.assertEqual(env.stats.recovered, 2)

    def test_graph_arithmetic_and_refusal_require_bound_evidence(self):
        facts = [TemporalFact(0, "A", "r", "B", parse_span("2000-02-28", "2000-03-01")),
                 TemporalFact(1, "C", "r", "D", parse_span("2001-01-01", "2001-01-02"))]
        graph_init = action("init_gq", {"edges": [{"id": "e1", "s": "A", "r": "r", "o": "B"},
                                                 {"id": "e2", "s": "C", "r": "r", "o": "D"}],
                                        "target": "time"})
        env = BiLayerEnv(HybridEngine(facts))
        for answer in ({"op": "sum_duration", "edges": ["e1", "e2"], "format": "days"}, "No Answer"):
            env.reset("test")
            for turn in [graph_init, retrieve(mode="probe"), BIND, retrieve("e2", "probe"),
                         evolve({"op": "bind_group", "edge_id": "e2", "group_id": "g1"}),
                         action("answer", answer)]:
                env.step(turn)
            if isinstance(answer, dict):
                self.assertEqual(score(env, ["3 days"]).gate, 1.)
                self.assertEqual(parse_answer(env.answer), ["3 days"])
            else:
                events = ("A|r|B|2000-02-28|2000-03-01", "C|r|D|2001-01-01|2001-01-02")
                for required, expected in ((events, 1.), (("unrelated",), .1)):
                    r = score(env, ["No Answer"], kind="intersection", level="medium", required_events=required)
                    self.assertEqual(r.gate, expected)

    def test_false_refusals_have_an_answerable_denominator(self):
        rows = []
        for label in (["No Answer"], ["A"]):
            qa = QA("Relation?", label, "hard", "union", "q")
            row, _ = evaluate_one(self.engine, policy([init(), action("answer", "null")]), qa)
            rows.append(row)
        report = summarize(rows)["kind/union"]
        self.assertEqual((report["refusals"], report["answerable_questions"],
                          report["false_refusals"], report["false_refusal_rate"]), (2, 1, 1, 1.))
        self.assertIsNone(summarize(rows[:1])["overall"]["false_refusal_rate"])
