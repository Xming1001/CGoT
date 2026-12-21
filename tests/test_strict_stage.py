"""Offline integrity and numerical interface checks. No teacher calls or real training."""
import io
import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from bi_layer_agent.bi_layer_env import BiLayerEnv
from bi_layer_agent.bi_layer_graph import BiLayerEvidenceGraph
from bi_layer_agent.export_sft import check_messages, export_row
from bi_layer_agent.datasets import QA
from bi_layer_agent.hybrid_engine import HybridEngine
from bi_layer_agent.prompts import STUDENT_PROMPTS
from bi_layer_agent.reward import grounded, metrics
from bi_layer_agent.rollout import configure_tokenizer, turn_end, chat_ids, LLAMA3
from bi_layer_agent.schema import FoldedTripleBinding, QueryEdge, TimelineConstraint, parse_span
from bi_layer_agent.sft_data_gen import RemoteTeacher, RequestExhausted, ResponsesTeacher, collect, resume_state
from tests.test_environment import FACTS, TinyTokenizer, action, evolve, retrieve, TRACE
from tests.test_synthesis import WordTokenizer
from bi_layer_agent.train_sft import masked_turns
from bi_layer_agent.zero_leakage_audit import (TRAIN_FILES, source_ref, physical_check, overlaps,
                                              verify_lock, save_json, fingerprint)


def events(*intervals):
    graph = BiLayerEvidenceGraph(0, "A R X, B R X and C R X", "comparison")
    for i, spans in enumerate(intervals):
        s = chr(ord("A") + i)
        binding = FoldedTripleBinding(s, "R", "X", [parse_span(*pair) for pair in spans])
        graph.edges[s] = QueryEdge(s, s, "R", "X", "BOUND", [binding])
    return graph


class ProofTests(unittest.TestCase):
    def test_no_positive_joint_duration_including_touching_endpoints(self):
        g = events([("1998-01-01", "2002-01-01")], [("2002-01-01", "2004-01-01")])
        self.assertTrue(grounded(["no answer"], g, kind="duration", level="medium"))
        self.assertFalse(grounded(["No Answer"], g, kind="intersection", level="medium"))
        self.assertFalse(grounded(["No Answer"], g, kind="duration", level="complex"))
        g.edges["B"].bindings[0].spans.append(parse_span("2001-01-01", "2004-01-01"))
        self.assertFalse(grounded(["No Answer"], g, kind="duration", level="medium"))
        g = events([("1998", "2002")], [("2001", "2005")], [("2004", "2008")])
        self.assertTrue(grounded(["null"], g, kind="duration", level="complex"))
        g.edges["B"].status = "EMPTY"
        self.assertFalse(grounded(["No Answer"], g, kind="duration", level="complex"))

    def test_interval_refusal_requires_complete_disconnected_witness(self):
        g = events([("1998", "2002")], [("2001", "2005")], [("2004", "2008")])
        self.assertTrue(grounded(["No Answer"], g, kind="intersection", level="complex"))
        self.assertFalse(grounded(["No Answer"], g, kind="union", level="complex"))
        g.edges["C"].bindings[0].spans = [parse_span("2010", "2012")]
        self.assertTrue(grounded(["No Answer"], g, kind="union", level="complex"))
        g.edges["C"].bindings[0].spans.append(parse_span("2001", "2002"))
        for operation in ("intersection", "union"):
            self.assertFalse(grounded(["No Answer"], g, kind=operation, level="complex"))
        g.edges["C"].status = "EMPTY"
        self.assertFalse(grounded(["No Answer"], g, kind="intersection", level="complex"))
        two = events([("2001", "2002")], [("2005", "2006")])
        for operation in ("intersection", "union"):
            self.assertTrue(grounded(["No Answer"], two, kind=operation, level="medium"))
            self.assertFalse(grounded(["No Answer"], two, kind=operation, level="complex"))

    def test_connected_union_and_missing_bound_occurrence(self):
        g = events([("1998", "2002")], [("2001", "2005")])
        self.assertTrue(grounded(["(1998, 2005)"], g, kind="union", level="medium"))
        self.assertTrue(grounded(["(2001, 2002)"], g, kind="intersection", level="medium"))
        self.assertFalse(grounded(["(1998, 2005)"], g, kind="intersection", level="medium"))
        self.assertFalse(grounded(["(1998, 2002)"], g, kind="union", level="medium"))
        g.edges["B"].bindings[0].spans = [parse_span("2010", "2012")]
        self.assertFalse(grounded(["(1998, 2012)"], g, kind="union", level="medium"))
        g.edges["A"].status = "DRAFT"
        self.assertFalse(grounded(["(2010, 2012)"], g, kind="union", level="medium"))

    def test_derived_rank_is_not_an_unconditional_range(self):
        g = events([("2002", "2010")], [("2001", "2010")], [("2001", "2009")])
        for op, correct in (("rank_start_time", 3), ("rank_end_time", 2)):
            for i in range(1, 4):
                self.assertEqual(grounded([str(i)], g, kind=op, level="complex"), i == correct)
        g.edges = dict(reversed(list(g.edges.items())))
        self.assertTrue(grounded(["2nd"], g, kind="rank_end_time", level="complex"))
        g.edges["C"].status = "DRAFT"
        self.assertFalse(grounded(["2"], g, kind="rank_end_time", level="complex"))

    def test_boolean_requires_a_shared_witness(self):
        g = events([("1998", "2002"), ("2020", "2021")], [("2003", "2005")])
        self.assertFalse(grounded(["yes"], g))
        g.constraints["C"] = TimelineConstraint("C", "BEFORE", "A", "B")
        self.assertTrue(grounded(["true"], g))
        self.assertFalse(grounded(["no"], g))
        g.constraints["D"] = TimelineConstraint("D", "AFTER", "A", "B")
        self.assertTrue(grounded(["No"], g))
        self.assertFalse(grounded(["yes"], g))
        g.edges["B"].status = "DRAFT"
        self.assertFalse(grounded(["no"], g))

    def test_occurrences_are_alternatives_for_duration(self):
        g = events([("2000-01-01", "2000-01-01"), ("2010-01-01", "2011-01-01")],
                   [("1931-01-01", "1935-01-01")])
        self.assertTrue(grounded(["4 years, 0 months, 1 days, 0 hours, 0 minutes, 0 seconds"],
                                 g, kind="sum", level="medium"))
        self.assertTrue(grounded(["730 days"], g, kind="average", level="medium"))
        self.assertFalse(grounded(["1096 days"], g, kind="sum", level="medium"))
        self.assertFalse(grounded(["1461 days"], g, kind="sum", level="complex"))
        self.assertTrue(grounded(["1931-01-01 to 1935-01-01"], g, kind="timeline"))
        self.assertEqual(metrics(["1931-01-01 to 1935-01-01"], ["1931-01-01 and 1935-01-01"])["f1"], 0)


class StrictTests(unittest.TestCase):
    def test_exact_physical_origin(self):
        raw = dict(quid=31, question="T?", answers=["A"], qtype="equal", qlabel="Single",
                   time_level="day", answer_type="entity")
        table = {"31": (5, raw)}
        source = TRAIN_FILES["multitq"]
        r = dict(raw, split="train", source=source_ref(source, 5, raw))
        self.assertEqual(physical_check("multitq", r, source, table, "train")[0], "t")
        for changed in (dict(question="U?"), dict(answers=["B"]), dict(resampled=True), dict(split="test"),
                        dict(source=dict(r["source"], file="MultiTQ/dev.json")),
                        dict(source=dict(r["source"], row=4)), dict(source=dict(r["source"], sha256="0"))):
            with self.assertRaises(ValueError):
                physical_check("multitq", dict(r, **changed), source, table, "train")

    def test_six_intersections_and_hash_lock(self):
        sets = {k: {k} for k in ("sft", "val", "test", "grpo", "dev600")}
        self.assertEqual(sum(overlaps(sets).values()), 0)
        for pair in overlaps(sets):
            a, b = pair.split("_intersect_")
            with self.assertRaises(ValueError):
                overlaps(dict(sets, **{a: sets[b]}))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            file = root / "data"
            file.write_text("a")
            save_json(root / "zero_leakage_audit.json", {"status": "passed", "strict_only": True,
                                                       "scope": "manifests", "files": {"data": fingerprint(file)}})
            verify_lock(root, file)
            with self.assertRaises(ValueError):
                verify_lock(root, file, final=True)
            file.write_text("b")
            with self.assertRaises(ValueError):
                verify_lock(root, file)

    def test_http_400_is_local_and_cannot_repeat(self):
        with tempfile.TemporaryDirectory() as folder:
            args = SimpleNamespace(output=Path(folder) / "run.jsonl", model="gpt-6.1-terra",
                                   api_call_limit=4, max_tokens=2048, reasoning_effort="none")
            remote = ResponsesTeacher.__new__(ResponsesTeacher)
            RemoteTeacher.__init__(remote, args)
            remote.request = Mock(side_effect=[RuntimeError("OpenAI HTTP 400 (invalid_request_error)"),
                                               {"status": "completed", "output_text": "valid"}])
            remote.begin_sample("bad", 1)
            for _ in range(2):
                with self.assertRaises(RequestExhausted):
                    remote([])
            remote.begin_sample("good", 1)
            self.assertEqual(remote([]), "valid")
            self.assertEqual(remote.request.call_count, 2)
            fresh = ResponsesTeacher.__new__(ResponsesTeacher)
            RemoteTeacher.__init__(fresh, args)
            fresh.begin_sample("bad", 1)
            with self.assertRaises(RequestExhausted):
                fresh([])
            self.assertEqual(fresh.calls, 2)

    def test_uncorrected_successes_all_kept(self):
        init = action("init_gq", {"edges": [{"id":"e1","s":"UK","r":"head_of_government","o":"Attlee"}],
                                  "target":"object"})
        actions = [init, retrieve("e1","probe_pair"),
                   evolve({"op":"bind_group","edge_id":"e1","group_id":"g1"}), action("answer","Attlee")]
        texts = iter([x.replace("<think></think>", "<think>" + "summary " * 40 + "</think>") for x in actions]*4)
        qs = [QA("Who?", ["Attlee"], "easy", "equal", str(i)) for i in range(4)]
        stream = io.StringIO()
        records = collect(HybridEngine(FACTS), lambda _:next(texts), qs, target=4, attempts=4,
                          target_tokenizer=WordTokenizer(), eligible=stream)
        self.assertEqual(len(records), 4)
        self.assertFalse(any(x["corrected"] for x in records))
        self.assertEqual(len(stream.getvalue().splitlines()), 4)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.jsonl"
            path.with_suffix(".eligible.jsonl").write_text(stream.getvalue())
            path.with_suffix(".attempts.jsonl").write_text("".join(
                json.dumps(dict(r, passed=True, replay_ok=True, reject_reasons=[])) + "\n" for r in records))
            remaining, cached = resume_state(path, qs, 2, 3)
            self.assertEqual(remaining, [])
            self.assertEqual(cached, records)
            interrupted = QA("Who?", ["Attlee"], "easy", "equal", "next")
            with path.with_suffix(".attempts.jsonl").open("a") as journal:
                for draw, reason in [(1, "outcome"), (2, "api_call_limit")]:
                    print(json.dumps(dict(id="next", sample=draw, passed=False,
                                          reject_reasons=[reason])), file=journal)
            resume_draws = {}
            remaining, cached = resume_state(path, qs + [interrupted], 2, 3, resume_draws=resume_draws)
            self.assertEqual(remaining, [interrupted])
            self.assertEqual(cached, records)
            texts = iter(m["content"] for m in records[0]["messages"][2::2])
            new, = collect(HybridEngine(FACTS), lambda _:next(texts), remaining, target=1, attempts=1,
                           target_tokenizer=WordTokenizer(), resume_draws=resume_draws)
            self.assertEqual((new["id"], new["sample"]), ("next", 2))

    def test_export_masks_observations_and_rejects_injected_feedback(self):
        actions = iter([s.replace("<think></think>", "<think>" + "word " * 38 + "</think>") for s in TRACE])
        q = QA("Who immediately preceded Attlee?", ["Churchill"], "hard", "equal", "q")
        sample, = collect(HybridEngine(FACTS), lambda _: next(actions), [q], target=1, attempts=1,
                          target_tokenizer=WordTokenizer())
        item = dict(sample, dataset="multitq", sft_key="e", source={}, split="train", bucket="x",
                    phase="primary")
        for variant, prompt in STUDENT_PROMPTS.items():
            exported = export_row(item, variant)
            self.assertEqual(check_messages(exported["messages"], prompt, q.question), "Churchill")
            turns = list(masked_turns(exported, TinyTokenizer()))
            self.assertEqual(len(turns), len(TRACE))
            for turn, message in zip(turns, exported["messages"][2::2]):
                self.assertEqual(bytes(x for x in turn["labels"] if x != -100).decode(), message["content"])
            exported["messages"][3]["loss_mask"] = 1
            with self.assertRaises(ValueError):
                list(masked_turns(exported, TinyTokenizer()))
            exported["messages"][3]["content"] += "[Retry current turn]"
            with self.assertRaises(ValueError):
                check_messages(exported["messages"], prompt, q.question)

    def test_expired_group_is_precisely_diagnosed(self):
        env = BiLayerEnv(HybridEngine(FACTS))
        env.reset("Who?")
        for line in TRACE[:3]:
            env.step(line)
        env.step(retrieve("e1", "slice_timeline", group_id="g1"))
        self.assertFalse(env.done)
        self.assertIsNone(env.error)
        self.assertIn("group_id=g1", env.last_error)
        self.assertIn("expires", env.last_error)

    def test_header_template_does_not_add_tools(self):
        class Header(TinyTokenizer):
            all_special_tokens = ["<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"]
            def convert_tokens_to_ids(self, text):
                return 30
        tok = configure_tokenizer(Header())
        self.assertEqual(tok.chat_template, LLAMA3)
        self.assertEqual(turn_end(tok), 30)
        self.assertNotIn("tool_call", tok.chat_template)
        self.assertIsInstance(chat_ids(tok,[{"role":"user","content":"abc"}]), list)

    @unittest.skipUnless(find_spec("torch"), "numerical check requires PyTorch")
    def test_master_weights_accumulate_tiny_updates(self):
        import torch
        from bi_layer_agent.train_sft import BF16MasterAdamW
        p = torch.nn.Parameter(torch.ones(2,dtype=torch.bfloat16))
        opt = BF16MasterAdamW([p], 2e-6)
        p.grad = torch.ones_like(p)
        opt.step()
        self.assertLess(float(opt.groups[0][1][0][0]), 1.)
        self.assertEqual(p.dtype,torch.bfloat16)
        self.assertFalse(p.grad is not None)
