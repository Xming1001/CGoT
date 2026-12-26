"""End-to-end checks of graph readout and in-episode repairs."""
import json
import unittest

from bi_layer_agent.bi_layer_env import BiLayerEnv, REPAIR_PENALTY
from bi_layer_agent.datasets import QA
from bi_layer_agent.eval import evaluate_one, summarize
from bi_layer_agent.hybrid_engine import HybridEngine
from bi_layer_agent.prompts import parse_action, ProtocolError
from bi_layer_agent.reward import metrics, normalize, parse_answer, score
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

    def test_successful_grounded_repair_has_smaller_cost(self):
        env = BiLayerEnv(self.engine)
        invalid = evolve({"op": "bind_group", "edge_id": "e1", "group_id": "missing"})
        for retries in ([], [invalid], [invalid, invalid]):
            env.reset(self.qa.question)
            for turn in [init(), retrieve(mode="probe"), *retries, BIND, ANSWER]:
                env.step(turn)
            self.assertEqual(env.stats.soft_errors, len(retries))
            self.assertEqual(env.stats.recovered, int(bool(retries)))
            for profile, cost in (("v4", 0.), ("v5", 0.02)):
                with self.subTest(profile=profile, retries=len(retries)):
                    result = score(env, self.names, reward_profile=profile)
                    self.assertEqual((result.outcome, result.gate), (1., 1.))
                    self.assertAlmostEqual(result.penalty, cost * len(retries))
                    self.assertAlmostEqual(result.total, 1.15 - cost * len(retries))
                    partial = score(env, self.names[:-1], reward_profile=profile)
                    self.assertLess(partial.outcome, 1.)
                    self.assertAlmostEqual(partial.penalty, len(retries) * 0.03)
            self.assertEqual(score(env, self.names), score(env, self.names, reward_profile="v5"))

        env.reset(self.qa.question)
        for turn in [init(), retrieve(mode="probe"), invalid, BIND, action("answer", "fabricated")]:
            env.step(turn)
        for profile in ("v4", "v5"):
            ungrounded = score(env, ["fabricated"], reward_profile=profile)
            self.assertEqual((ungrounded.outcome, ungrounded.gate), (1., 0.1))
            self.assertAlmostEqual(ungrounded.penalty, 0.03)

    def test_reward_profiles_share_single_answer_em_and_multi_answer_set_f1(self):
        env = BiLayerEnv(self.engine)
        env.reset(self.qa.question)
        for turn in [init(), retrieve(mode="probe"), BIND, action("answer", self.names[:2])]:
            env.step(turn)
        self.assertEqual(parse_answer(env.answer), self.names[:2])
        for profile in ("v4", "v5"):
            with self.subTest(profile=profile):
                single = score(env, self.names[:1], reward_profile=profile)
                multiple = score(env, self.names[:3], reward_profile=profile)
                self.assertEqual((single.gate, multiple.gate), (1., 1.))
                self.assertEqual(single.outcome, 0.)
                self.assertAlmostEqual(multiple.outcome, 4 / 5)
        with self.assertRaises(ValueError):
            score(env, self.names, reward_profile="unknown")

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
        self.assertEqual(result.penalty, 0.04)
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
        edges = ["e1", "e2"]
        for answer in ({"op": "sum_duration", "edges": edges, "format": "days"}, "No Answer",
                       {"op": "intersection", "edges": edges}, {"op": "union", "edges": edges}):
            env.reset("test")
            for turn in [graph_init, retrieve(mode="probe"), BIND, retrieve("e2", "probe"),
                         evolve({"op": "bind_group", "edge_id": "e2", "group_id": "g1"}),
                         action("answer", answer)]:
                env.step(turn)
            self.assertEqual((env.done, env.error, env.stats.soft_errors), (True, None, 0))
            if isinstance(answer, dict) and answer["op"] == "sum_duration":
                self.assertEqual(score(env, ["3 days"]).gate, 1.)
                self.assertEqual(parse_answer(env.answer), ["3 days"])
            else:
                op = answer["op"] if isinstance(answer, dict) else "intersection"
                self.assertEqual(parse_answer(env.answer), ["No Answer"])
                if isinstance(answer, dict):
                    wrong = "intersection" if op == "union" else "union"
                    self.assertEqual(score(env, ["No Answer"], kind=wrong, level="medium").gate, 0.1)
                    self.assertEqual(score(env, ["nonempty"], kind=op, level="medium").total, -0.1)
                events = ("A|r|B|2000-02-28|2000-03-01", "C|r|D|2001-01-01|2001-01-02")
                for profile in ("v4", "v5"):
                    verified_gate = 0.1 if profile == "v4" and isinstance(answer, dict) else 1.
                    for required, expected in ((events, verified_gate), (("unrelated",), .1)):
                        with self.subTest(profile=profile, answer=answer, evidence=required):
                            r = score(env, ["No Answer"], kind=op, level="medium",
                                      required_events=required, reward_profile=profile)
                            self.assertEqual((r.outcome, r.gate), (1., expected))

    def test_icews_open_pairs_match_only_at_their_respective_boundaries(self):
        lo, hi = "0001-01-01T00:00:00.000000", "9999-12-31T23:59:59.999999"
        left, right = "beginning of time", "end of time"
        finite = "2001-01-01"
        for start, end in ((left, right), (left, finite), (finite, right)):
            raw = f"({start}, {end})"
            label = f"({lo if start == left else start},{hi if end == right else end})"
            self.assertEqual(metrics([raw], [label]), dict(hits_at_1=1., exact_set_em=1., f1=1.))
            self.assertEqual(metrics([label], [raw])["exact_set_em"], 1.)
        for a, b in ((lo, left), (hi, right), (f"({hi}, {lo})", f"({right}, {left})"),
                     (f"(0001-01-01, {finite})", f"({left}, {finite})"),
                     (f"Team ({lo}, {hi})", f"Team ({left}, {right})")):
            self.assertNotEqual(normalize(a), normalize(b))

    def test_ood_open_intersection_keeps_raw_surface_and_scores_exactly(self):
        span = parse_span("beginning of time", "end of time")
        facts = [TemporalFact(i, name, "r", "X", span) for i, name in enumerate(("A", "B"))]
        edges = [{"id": f"e{i}", "s": name, "r": "r", "o": "X"}
                 for i, name in enumerate(("A", "B"), 1)]
        turns = [action("init_gq", {"edges": edges, "target": "intersection of e1 and e2"}),
                 retrieve(mode="probe"), BIND, retrieve("e2", "probe"),
                 evolve({"op": "bind_group", "edge_id": "e2", "group_id": "g1"}),
                 action("answer", {"op": "intersection", "edges": ["e1", "e2"]})]
        qa = QA("Time?", ["(0001-01-01T00:00:00.000000, 9999-12-31T23:59:59.999999)"],
                "hard", "intersection", "example", level="medium")
        row, env = evaluate_one(HybridEngine(facts), policy(turns), qa)
        self.assertEqual(row["predictions"], ["(beginning of time, end of time)"])
        self.assertEqual(env.graph.edges["e1"].bindings[0].spans[0].raw_ts, "beginning of time")
        self.assertEqual(env.graph.edges["e2"].bindings[0].spans[0].raw_te, "end of time")
        self.assertTrue(row["grounded_correct"])
        self.assertEqual(row["exact_set_em"], 1.)
        for profile, expected in (("v4", 0.), ("v5", 1.)):
            result = score(env, qa.answers, kind=qa.kind, level=qa.level, reward_profile=profile)
            self.assertEqual((result.outcome, result.gate), (expected, 1.))
        self.assertEqual(metrics(row["predictions"], qa.answers)["exact_set_em"], 1.)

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
