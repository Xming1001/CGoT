import json
import unittest

from bi_layer_agent.datasets import QA, answer_list
from bi_layer_agent.eval import evaluate_one, summarize
from bi_layer_agent.hybrid_engine import HybridEngine
from bi_layer_agent.prompts import ProtocolError, SYSTEM_PROMPT, feedback, has_think, parse_action
from bi_layer_agent.reward import grounded, metrics, parse_answer, score
from bi_layer_agent.rollout import rollout
from bi_layer_agent.schema import TemporalFact, parse_span
from bi_layer_agent.sft_data_gen import collect
from bi_layer_agent.train_grpo import hard_probability
from bi_layer_agent.train_sft import masked_turns


def action(tag, data):
    body = data if isinstance(data, str) else json.dumps(data)
    return f"<think></think><{tag}>{body}</{tag}>"


def evolve(*ops):
    return action("evolve", {"ops": ops})


def retrieve(key="e1", mode="probe_entity", **other):
    return action("retrieve", {"edge_id": key, "mode": mode, **other})


def policy(actions):
    iterator = iter(actions)
    return lambda _: next(iterator)


class TinyTokenizer:
    def encode(self, text, add_special_tokens=False):
        return list(text.encode())

    def decode(self, ids, **kwargs):
        return bytes(ids).decode()

    def apply_chat_template(self, messages, **kwargs):
        return self.encode(json.dumps(messages))


FACTS = [
    TemporalFact(0, "UK", "head_of_government", "Churchill", parse_span("1940-05-10", "1945-07-26")),
    TemporalFact(1, "UK", "head_of_government", "Attlee", parse_span("1945-07-26", "1951-10-26")),
    TemporalFact(2, "UK", "head_of_government", "Churchill", parse_span("1951-10-26", "1955-04-05")),
]
INIT = action("init_gq", {
    "edges": [{"id": "e1", "s": "Attlee", "r": "led", "o": "UK"},
              {"id": "e2", "s": "?who", "r": "led", "o": "UK"}],
    "constraints": [{"id": "c1", "type": "IMMEDIATELY_BEFORE", "target": "e2", "ref": "e1"}],
    "target": "?who"
})
ANCHOR = [INIT, retrieve("e1", "probe_pair"),
          evolve({"op": "bind_group", "edge_id": "e1", "group_id": "g1"},
                 {"op": "revise_edge", "edge_id": "e2", "r": "head_of_government"})]
TRACE = ANCHOR + [
    retrieve("e2"),
    evolve({"op": "update_constraint", "id": "c1", "mode": "relaxed"}),
    retrieve("e2"),
    retrieve("e2", "slice_timeline", group_id="g1", order="te_desc"),
    evolve({"op": "bind_cands", "edge_id": "e2", "cand_ids": ["c1"]}),
    action("answer", "Churchill"),
]


class InteractionTests(unittest.TestCase):
    def setUp(self):
        self.engine = HybridEngine(FACTS)
        self.qa = QA("Who immediately preceded Attlee?", ["Churchill"], "hard", "before_last", "q")

    def test_end_to_end_with_empty_then_relaxation(self):
        row, ep = evaluate_one(self.engine, policy(TRACE), self.qa)
        self.assertIsNone(ep.error)
        self.assertEqual(ep.answer, "Churchill")
        self.assertEqual(ep.graph.step, 3)
        self.assertEqual(ep.stats.bindings, 2)
        self.assertEqual(ep.stats.tightenings, 1)
        self.assertEqual(ep.stats.repeats, 1)
        self.assertIn("EMPTY", ep.messages[9]["content"])
        self.assertIn("gap=0d", ep.messages[15]["content"])
        self.assertEqual([k for k, *_ in ep.graph.timeline()], ["e2", "e1"])
        self.assertEqual(len(ep.graph.edges["e2"].bindings[0].spans), 1)
        self.assertTrue(row["self_correction"])
        self.assertEqual(row["reward"]["gate"], 1.0)
        self.assertAlmostEqual(row["reward"]["penalty"], 0.05)
        self.assertEqual(summarize([row])["difficulty/hard"]["f1"], 1.0)
        for item in ep.messages[3::2]:
            if item["role"] == "user":
                self.assertLessEqual(len(item["content"].encode()), 250)

    def test_no_answer_and_null_score_equally_without_rewarding_silence(self):
        for label in (None, "No Answer", "no answer"):
            qa = QA("Joint duration?", answer_list({"answer": label}, split="test"),
                    "hard", "duration", "joint", level="medium", null_answer=label is None)
            for prediction in ("no answer", "No Answer", "NO ANSWER", "null", " NULL "):
                row, ep = evaluate_one(self.engine, policy([INIT, action("answer", prediction)]), qa)
                self.assertIsNone(ep.error)
                for key in ("hits_at_1", "exact_set_em", "f1"):
                    self.assertEqual(row[key], 1.0)
                self.assertEqual(row["reward"]["outcome"], 1.0)
                self.assertEqual(row["reward"]["penalty"], 0.0)
                self.assertFalse(row["grounded_correct"])  # no bound facts in this fixture
            for seq in ([INIT], [INIT, "<answer></answer>"], [INIT, "null"], [INIT, action("answer", "0")],
                        [INIT, action("answer", "No")], [action("answer", "No Answer")]):
                row, _ = evaluate_one(self.engine, policy(seq), qa, max_turns=len(seq))
                self.assertEqual([row[k] for k in ("hits_at_1", "exact_set_em", "f1")], [0.0] * 3)
        row, _ = evaluate_one(self.engine, policy([INIT, action("answer", "No Answer")]), self.qa)
        self.assertEqual(row["f1"], 0)

    def test_malformed_actions(self):
        for text in (
            "<init_gq>{}</init_gq>",
            "<retrieve>{broken}</retrieve>",
            "<answer><evidence>forged</evidence></answer>",
            "<gq_state>invented</gq_state><answer>X</answer>",
            "<answer>X</answer><answer>Y</answer>",
            "<think>unfinished<answer>X</answer>",
            "<think>first</think><think>second</think><answer>X</answer>",
            action("init_gq", "not-json"),
            action("retrieve", '{"edge_id":"e1","edge_id":"e2","mode":"probe_pair"}'),
            action("retrieve", {"edge_id": ["e1", "e2"], "mode": "probe_pair"}),
            action("retrieve", {"edge_id": "e1", "mode": "probe_pair", "edge_ids": ["e2"]}),
            action("answer", "<evidence>made up</evidence>"),
            action("answer", "A") + action("answer", "B"),
        ):
            with self.assertRaises(ProtocolError):
                parse_action(text)

    def test_optional_think_only_changes_format_bonus(self):
        bare = [item.removeprefix("<think></think>") for item in TRACE]
        tagged = ["  <think>Action summary</think>\n" + item for item in bare]
        mixed = [item if i % 2 else tagged[i] for i, item in enumerate(bare)]
        baseline = rollout(self.engine, policy(tagged), self.qa.question)
        full = score(baseline, self.qa.answers)
        self.assertAlmostEqual(full.format, 0.05)
        for sequence in (bare, mixed):
            with self.subTest(tagged_turns=sum(map(has_think, sequence))):
                episode = rollout(self.engine, policy(sequence), self.qa.question)
                self.assertIsNone(episode.error)
                self.assertEqual(episode.answer, "Churchill")
                self.assertEqual(episode.graph, baseline.graph)
                self.assertEqual(episode.messages[3::2], baseline.messages[3::2])
                flags = [text.strip().startswith("<think>") for text in sequence]
                self.assertEqual(episode.stats.think_flags, flags)
                result = score(episode, self.qa.answers)
                self.assertAlmostEqual(result.format, 0.05 * sum(flags) / len(sequence))
                for key in ("outcome", "gate", "progress", "penalty"):
                    self.assertEqual(getattr(result, key), getattr(full, key))
                self.assertAlmostEqual(result.total - result.format, full.total - full.format)

    def test_bare_action_still_obeys_atomic_protocol(self):
        actions = [INIT, retrieve("e1", "probe_pair"), retrieve("e2")]
        episode = rollout(self.engine, policy([a.removeprefix("<think></think>") for a in actions]),
                          self.qa.question, max_turns=len(actions))
        self.assertIsNotNone(episode.error)
        self.assertEqual(episode.turns, 3)
        self.assertEqual(episode.graph.step, 0)
        self.assertEqual(score(episode, self.qa.answers).total, -0.2)

    def test_illegal_transitions(self):
        for sequence in ([retrieve()], [INIT, INIT],
                         [INIT, retrieve("e1", "probe_pair"), retrieve("e2")],
                         [INIT, retrieve("e1", "probe_pair"), action("answer", "Churchill")],
                         [INIT, retrieve("e1", "probe_pair"),
                          evolve({"op": "bind_group", "edge_id": "e2", "group_id": "g1"})]):
            ep = rollout(self.engine, policy(sequence), self.qa.question, max_retries=0)
            self.assertTrue(ep.error)
            self.assertEqual(score(ep, self.qa.answers).total, -0.2)

    def test_no_guessing_without_grounding(self):
        ep = rollout(self.engine, policy([INIT, action("answer", "Churchill")]), "question")
        self.assertEqual(score(ep, self.qa.answers).gate, 0.1)
        self.assertFalse(grounded(["No Answer"], ep.graph))
        ep = rollout(self.engine, policy(TRACE[:5] + [action("answer", "No Answer")]), "question")
        self.assertTrue(grounded(["No Answer"], ep.graph))

    def test_time_ablation_and_static_control(self):
        ep = rollout(self.engine, policy(ANCHOR), "question", max_turns=3, timeline=False)
        self.assertFalse(ep.error)
        self.assertNotIn("Timeline Layer", ep.messages[-1]["content"])
        self.assertIn("1945-07-26", ep.messages[-1]["content"])
        self.assertEqual(ep.graph.compute_active_window("e2").describe(), "all dates")
        ep = rollout(self.engine, policy(ANCHOR), "question", max_turns=3, dynamic=False)
        self.assertIsNotNone(ep.error)

    def test_metrics_and_masking(self):
        result = metrics(["New York"], ["New_York", "Japan"])
        self.assertEqual(result, {"hits_at_1": 1.0, "exact_set_em": 0.0, "f1": 2/3})
        self.assertEqual(parse_answer('["A, B","C"]'), ["A, B", "C"])
        self.assertEqual(parse_answer("0 years, 5 months, 0 days"), ["0 years, 5 months, 0 days"])
        trace = [text.replace("<think></think>", "<think>Public evidence and action summary.</think>")
                 for text in TRACE]
        samples = collect(self.engine, policy(trace), [self.qa], target=1, attempts=1,
                          target_tokenizer=TinyTokenizer())
        self.assertEqual(len(samples), 1)
        sample = samples[0]
        self.assertEqual(sample["messages"][0]["content"], SYSTEM_PROMPT)
        examples = list(masked_turns(sample, TinyTokenizer()))
        self.assertEqual(len(examples), len(TRACE))
        for item, expected in zip(examples, trace):
            self.assertEqual(bytes(v for v in item["labels"] if v != -100).decode(), expected)
            self.assertEqual(len(item["labels"]), len(item["input_ids"]))

    def test_reverse_curriculum(self):
        self.assertEqual(hard_probability(4, 10), 1.)
        self.assertEqual(hard_probability(5, 10), .7)
        self.assertEqual(hard_probability(5, 10, "uniform"), .5)

    def test_render_limit_preserves_tags(self):
        block = feedback("evidence", 'edge="e1"', ["long" * 200 for _ in range(1000)], TinyTokenizer())
        self.assertLessEqual(len(block.encode()), 250)
        self.assertIn("1000 lines", block)
        self.assertTrue(block.endswith("</evidence>"))


if __name__ == "__main__":
    unittest.main()
