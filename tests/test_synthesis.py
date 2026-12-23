"""Offline checks with fixed actions. No model, API request or training is needed."""
import io
import json
import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from contextlib import redirect_stdout
from importlib.util import find_spec

from bi_layer_agent.clean_splits import fingerprint, write
from bi_layer_agent.datasets import QA
from bi_layer_agent.export_sft import audit_dialogue, audit_export, export_row, replay_candidate
from bi_layer_agent.hybrid_engine import HybridEngine
from bi_layer_agent.prompts import LEGACY_PROMPTS, PROTOCOL, STUDENT_PROMPTS, SYSTEM_PROMPT, parse_action
from bi_layer_agent.rollout import QWEN, chat_ids
from bi_layer_agent.sft_data_gen import (FEW_SHOT, TEACHER_INSTRUCTIONS, RemoteTeacher, RequestExhausted,
                                          ResponsesTeacher, collect, student_tokenizer)
from tests.test_environment import FACTS, TRACE, TinyTokenizer
from bi_layer_agent.train_sft import masked_turns, select_sft, upgrade_protocol
from bi_layer_agent.zero_leakage_audit import digest, save_json


class SynthesisTests(unittest.TestCase):
    def test_remote_workers_preserve_ids_and_reuse_requests(self):
        actions = [s.replace("<think></think>", "<think>" + "word " * 35 + "</think>") for s in TRACE]
        questions = [QA("Who immediately preceded Attlee?", ["Churchill"], "easy", "equal", str(i))
                     for i in range(5)]
        with tempfile.TemporaryDirectory() as folder:
            args = SimpleNamespace(output=Path(folder) / "run.jsonl", model="gpt-6.1-terra",
                                   api_call_limit=5 * len(TRACE), max_tokens=2048, reasoning_effort="none")
            for cached in (False, True):
                remote = ResponsesTeacher.__new__(ResponsesTeacher)
                RemoteTeacher.__init__(remote, args)
                remote.request = Mock(side_effect=lambda payload: {
                    "status": "completed", "output_text": actions[remote.local.turn[0]]})
                stream = io.StringIO()
                samples = collect(HybridEngine(FACTS), remote, questions, target=5, attempts=5,
                                  workers=2, eligible=stream, target_tokenizer=WordTokenizer(), dry_run=True)
                self.assertEqual(len(samples), 5)
                self.assertEqual([json.loads(s)["id"] for s in stream.getvalue().splitlines()], list("01234"))
                self.assertEqual(remote.request.call_count, 0 if cached else 5 * len(TRACE))
                entries = [json.loads(s) for s in remote.ledger.read_text().splitlines()]
                self.assertEqual({(e["question_id"], e["turn"]) for e in entries if e.get("started")},
                                 {(q.qid, i) for q in questions for i in range(len(TRACE))})

    def test_resampling_draw_limits(self):
        good = [s.replace("<think></think>", "<think>" + "word " * 35 + "</think>") for s in TRACE]
        for difficulty, failures, draws, keep in (("easy", 1, 2, 1), ("easy", 2, 2, 0), ("hard", 2, 3, 1),
                                                  ("hard", 3, 3, 0), ("hard", 0, 1, 1)):
            with self.subTest(difficulty=difficulty, failures=failures):
                qa = QA("Who immediately preceded Attlee?", ["Churchill"], difficulty, "before_last", "q")
                start = []
                actions = iter(["invalid"] * failures + good)
                def teacher(messages):
                    if len(messages) == 2:
                        start.append(messages[1]["content"])
                    return next(actions)
                samples = collect(HybridEngine(FACTS), teacher, [qa], attempts=1, target=1,
                                  target_tokenizer=WordTokenizer(), dry_run=True, turn_retries=0)
                self.assertEqual(start, [qa.question] * draws)
                self.assertEqual(len(samples), keep)
                if keep:
                    self.assertEqual(samples[0]["sample"], draws)

    def test_local_repair_and_replay(self):
        qa = QA("Who immediately preceded Attlee?", ["Churchill"], "hard", "before_last", "q")
        clean = [a.replace("<think></think>", "<think>" + "word " * 35 + "</think>") for a in TRACE]
        actions = iter(["<answer>Guess</answer>"] + clean[:-1] + ["<oops>", "<oops>"] + clean[-1:])
        history = []

        def teacher(messages):
            history.append([dict(m) for m in messages])
            return next(actions)

        journal = io.StringIO()
        with redirect_stdout(io.StringIO()):
            samples = collect(HybridEngine(FACTS), teacher, [qa], target=1, attempts=1,
                              target_tokenizer=WordTokenizer(), journal=journal, dry_run=True)
        row = json.loads(journal.getvalue())
        self.assertTrue(row["replay_ok"])
        self.assertEqual(len(row["turn_repairs"]), 3)
        self.assertEqual(row["sample"], 1)
        self.assertEqual(row["turns"], len(clean))
        self.assertEqual([m["content"] for m in samples[0]["messages"] if m["role"] == "assistant"], clean)
        self.assertIn("Retry current turn", history[1][-1]["content"])
        self.assertIn("Retry current turn", history[-1][-1]["content"])
        self.assertEqual(history[-1][:-1], history[-3][:-1])
        self.assertNotIn("Retry current turn", json.dumps(samples))
        self.assertNotIn("Guess", json.dumps(samples))
        self.assertNotIn("oops", json.dumps(samples))
        self.assertFalse(any("<error>" in m["content"] for m in samples[0]["messages"][1:]))

    def reviewed(self, *, symbolic):
        qa = QA("Who immediately preceded Attlee?", ["Churchill"], "hard", "before_last", "q")
        src = dict(qlabel="Multiple", qtype="before_last", question=qa.question,
                   answers=qa.answers, source={"id": qa.qid}, sft_key="fixture")
        actions = [s.replace("<think></think>", "<think>" + "word " * 35 + "</think>") for s in TRACE]
        if symbolic:
            actions[-1] = actions[-1].replace("Churchill", '{"op":"project","var":"?who"}')
        engine, tok = HybridEngine(FACTS), WordTokenizer()
        stream = iter(actions)
        sample, = collect(engine, lambda _: next(stream), [qa], target=1, attempts=1,
                          target_tokenizer=tok, dry_run=True)
        info = replay_candidate(engine, tok, qa, sample)
        receipt = dict(id=qa.qid, dataset="multitq", sft_key=src["sft_key"], source=src["source"],
                       split="train", bucket="Multiple/before_last", phase="primary", sample=1,
                       replay_ok=True, corrected=info["corrected"], grounded=info["gate"],
                       exact_set_em=info["exact_set_em"], set_f1=info["f1"])
        if symbolic:
            receipt["readout_values"] = info["readout_values"]
        return src, receipt, sample["messages"]

    def test_replayed_symbolic_answer_uses_receipt_for_both_variants(self):
        src, receipt, messages = self.reviewed(symbolic=True)
        self.assertEqual(receipt["readout_values"], ["Churchill"])
        receipt["messages_sha256"] = digest(messages)
        for variant in STUDENT_PROMPTS:
            row = export_row(dict(receipt, messages=messages), variant)
            self.assertNotIn("readout_values", row)
            def audit(r):
                return audit_dialogue(row, r, src, variant, {"multitq": {"hints": {}}})
            self.assertEqual(audit(receipt), ["Churchill"])
            for values in (None, [], ["Attlee"], ["Churchill", "Churchill"]):
                with self.assertRaises(ValueError):
                    audit(dict(receipt, readout_values=values))
            row["messages"][-1]["content"] = row["messages"][-1]["content"].replace("?who", "?other")
            with self.assertRaisesRegex(ValueError, "modified dialogue"):
                audit(receipt)
        answers = [parse_action(line)[1] for line in FEW_SHOT.splitlines() if "<answer>" in line]
        self.assertEqual([a["op"] for a in answers], ["project", "rank"])
        self.assertNotRegex(TEACHER_INSTRUCTIONS, "probe_pair|probe_entity|slice_timeline")

    def test_refresh_rebuilds_observations_and_replays_equivalent_action(self):
        from bi_layer_agent.refresh_sft import refresh_row
        src, receipt, messages = self.reviewed(symbolic=False)
        qa = QA(src["question"], src["answers"], "hard", "before_last", receipt["id"])
        messages[0]["content"] = LEGACY_PROMPTS["standard"]
        messages[3]["content"] = "<gq_state step=\"0\">stale</gq_state>"
        receipt["messages_sha256"] = digest(messages)
        row = export_row(dict(receipt, messages=messages), "standard")
        migrated = refresh_row(row, receipt, qa, HybridEngine(FACTS), WordTokenizer())
        self.assertEqual(migrated["previous_messages_sha256"], digest(messages))
        self.assertEqual(migrated["messages_sha256"], digest(migrated["messages"]))
        self.assertEqual(migrated["readout_values"], ["Churchill"])
        self.assertNotIn("stale", migrated["messages"][3]["content"])
        self.assertIn("stale", row["messages"][3]["content"])
        self.assertEqual(parse_action(migrated["messages"][-1]["content"])[1]["op"], "project")
        for variant in STUDENT_PROMPTS:
            exported = export_row(migrated, variant)
            pred = audit_dialogue(exported, migrated, src, variant, {"multitq": {"hints": {}}})
            self.assertEqual(pred, ["Churchill"])
        with patch("bi_layer_agent.symbolic_conversion.choose_readout",
                   return_value={"op": "project", "edge_id": "e1", "field": "s"}):
            with self.assertRaisesRegex(ValueError, "Non-equivalent readout"):
                refresh_row(row, receipt, qa, HybridEngine(FACTS), WordTokenizer())

    def test_refresh_verifies_prior_symbolic_values_before_upgrading_prompts(self):
        from bi_layer_agent.prompts import READOUT_V1_PROMPTS
        from bi_layer_agent.refresh_sft import refresh_row
        src, receipt, messages = self.reviewed(symbolic=True)
        qa = QA(src["question"], src["answers"], "hard", "before_last", receipt["id"])
        messages[0]["content"] = READOUT_V1_PROMPTS["standard"]
        receipt["messages_sha256"] = digest(messages)
        row = export_row(dict(receipt, messages=messages), "standard")
        upgraded = refresh_row(row, receipt, qa, HybridEngine(FACTS), WordTokenizer())
        self.assertEqual(upgraded["messages"][0]["content"], SYSTEM_PROMPT)
        self.assertEqual(upgraded["readout_values"], ["Churchill"])
        self.assertEqual(upgraded["messages"][-1], messages[-1])
        with self.assertRaisesRegex(ValueError, "Prior symbolic values"):
            refresh_row(row, dict(receipt, readout_values=["Attlee"]), qa, HybridEngine(FACTS), WordTokenizer())

    def test_original_replay_hash_before_in_memory_protocol_upgrade(self):
        src, receipt, messages = self.reviewed(symbolic=False)
        messages[0]["content"] = LEGACY_PROMPTS["standard"]
        for i, message in enumerate(messages):
            if message["content"].startswith("<evidence "):
                body = messages[i-1]["content"].split("<retrieve>")[1].split("</retrieve>")[0]
                mode = json.loads(body)["mode"]
                message["content"] = message["content"].replace('mode="probe"', f'mode="{mode}"').replace(
                    'mode="slice"', f'mode="{mode}"')
        receipt["messages_sha256"] = digest(messages)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write(root / "replay_receipts.jsonl", [receipt])
            save_json(root / "retention.json", {"buckets": {"x": {"kept": 1}},
                                                "phases": {"primary": {"accepted": 1}}})
            (root / "RETENTION.md").touch()
            for variant, prompt in LEGACY_PROMPTS.items():
                row = export_row(dict(receipt, messages=messages), variant)
                write(root / "strict" / f"sft.{variant}.jsonl", [row])
                (root / f"student.{variant}.txt").write_text(prompt + "\n")
            report = {"status": "passed", "strict_only": True, "scope": "final"}
            args = (root, {("multitq", "q"): src}, report, {"sft": set()}, {"sft": set()})
            files = audit_export(*args)
            report["files"] = {str(p.relative_to(root)): fingerprint(p) for p in files}
            save_json(root / "zero_leakage_audit.json", report)
            for variant, prompt in STUDENT_PROMPTS.items():
                path = root / "strict" / f"sft.{variant}.jsonl"
                (sample,), meta = select_sft(path, "multitq")
                self.assertEqual(meta["protocol"], PROTOCOL)
                self.assertEqual(upgrade_protocol(sample), sample)
                self.assertEqual(sample["messages"][0]["content"], prompt)
                self.assertEqual(sample["messages"][-1], json.loads(path.read_text())["messages"][-1])
                self.assertEqual(fingerprint(path), report["files"][str(path.relative_to(root))])
                for old, new in zip(messages[1:], sample["messages"][1:]):
                    text = old["content"]
                    if "<retrieve>" in text or text.startswith("<evidence "):
                        text = text.replace("probe_entity", "probe").replace("probe_pair", "probe")
                        text = text.replace("slice_timeline", "slice")
                    self.assertEqual(new["content"], text)
            (root / "student.standard.txt").write_text(SYSTEM_PROMPT + "\n")
            with self.assertRaisesRegex(ValueError, "prompt file differs"):
                audit_export(*args)
            with self.assertRaisesRegex(ValueError, "audited selection"):
                select_sft(root / "strict/sft.standard.jsonl")

    def test_divergent_replay_is_rejected(self):
        qa = QA("Who immediately preceded Attlee?", ["Churchill"], "easy", "equal", "q")
        engine = HybridEngine(FACTS)
        original = engine.retrieve
        calls = 0

        def changed(*args, **kwargs):
            nonlocal calls
            calls += 1
            evidence = original(*args, **kwargs)
            if calls > sum("<retrieve>" in s for s in TRACE):
                evidence.insert(0, "Different observation in replay")
            return evidence

        engine.retrieve = changed
        actions = iter([a.replace("<think></think>", "<think>" + "word " * 38 + "</think>") for a in TRACE])
        journal = io.StringIO()
        with redirect_stdout(io.StringIO()):
            samples = collect(engine, lambda _: next(actions), [qa], target=1, attempts=1,
                              target_tokenizer=WordTokenizer(), journal=journal, dry_run=True, easy_samples=1)
        self.assertFalse(samples)
        self.assertIn("replay_mismatch", json.loads(journal.getvalue())["reject_reasons"])

    def test_independent_http_retries_and_cache(self):
        with tempfile.TemporaryDirectory() as folder:
            args = SimpleNamespace(output=Path(folder) / "run.jsonl", model="gpt-6.1-terra",
                                   api_call_limit=20, max_tokens=2048, reasoning_effort="none")
            remote = ResponsesTeacher.__new__(ResponsesTeacher)
            RemoteTeacher.__init__(remote, args)
            good = {"status": "completed", "output": [
                {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "hidden"}]},
                {"type": "message", "role": "assistant", "phase": "final_answer",
                 "content": [{"type": "output_text", "text": "<answer>OK</answer>"}]}]}
            remote.request = Mock(side_effect=[TimeoutError(), {}, {"status": "completed", "output": []}, good,
                                              good, good, {}, {}, {}, {}])
            remote.begin_sample("id", 1)
            remote.begin_turn(2, 0)
            with patch("bi_layer_agent.sft_data_gen.time.sleep") as sleep:
                self.assertEqual(remote([]), "<answer>OK</answer>")
                self.assertEqual([s.args[0] for s in sleep.call_args_list], [1, 2, 4])
                self.assertEqual(remote([]), "<answer>OK</answer>")
                self.assertEqual(remote.calls, 4)
                remote.begin_turn(2, 1)
                remote([])
                remote.begin_sample("id", 2)
                remote([])
                self.assertEqual(remote.calls, 6)
                remote.begin_turn(3, 0)
                with self.assertRaises(RequestExhausted):
                    remote([])
                self.assertEqual(remote.calls, 10)
            self.assertNotIn("hidden", remote.ledger.read_text())
            self.assertEqual(remote.payload([])["reasoning"], {"effort": "none"})
            self.assertEqual(remote.payload([])["max_output_tokens"], 2048)

    def sample(self, sizes, tokenizer):
        qa = QA("Who immediately preceded Attlee?", ["Churchill"], "hard", "before_last", "q")
        actions = []
        for size, text in zip(sizes, TRACE):
            body = " ".join(["word"] * size) if size else ""
            prefix = "" if size is None else f"<think>  \n{body}\n </think>\n"
            actions.append(prefix + text.removeprefix("<think></think>"))
        prompts = []

        def teacher(messages):
            prompts.append(messages[0]["content"])
            return actions[len(prompts) - 1]

        # Count in the student's vocabulary, even when the teacher uses different tokens.
        teacher.tokenizer = TinyTokenizer()
        journal = io.StringIO()
        with redirect_stdout(io.StringIO()):
            samples = collect(HybridEngine(FACTS), teacher, [qa], attempts=1, target=1,
                              target_tokenizer=tokenizer, journal=journal, hard_samples=1, turn_retries=0)
        record = json.loads(journal.getvalue())
        self.assertEqual(prompts, [SYSTEM_PROMPT + "\n\n" + TEACHER_INSTRUCTIONS] * len(TRACE))
        self.assertEqual(record["messages"][0]["content"], SYSTEM_PROMPT)
        self.assertEqual([m["content"] for m in record["messages"] if m["role"] == "assistant"],
                         actions)
        self.assertEqual(record["think_lengths"], sizes)
        self.assertEqual(record["outcome"], 1)
        self.assertEqual(record["gate"], 1)
        self.assertIsNone(record["error"])
        return samples, record

    def test_inclusive_bounds_and_teacher_isolation(self):
        sizes = [30, 80] + [50] * (len(TRACE) - 2)
        samples, record = self.sample(sizes, WordTokenizer())
        self.assertEqual(record["reject_reasons"], [])
        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0]["think_lengths"], sizes)
        self.assertEqual(samples[0]["messages"], record["messages"])

    def test_one_bad_turn_rejects_full_trajectory_after_execution(self):
        for length in (None, 0, 29, 81):
            with self.subTest(length=length):
                sizes = [50] * len(TRACE)
                sizes[1] = length
                samples, record = self.sample(sizes, WordTokenizer())
                self.assertFalse(samples)
                self.assertFalse(record["passed"])
                suffix = "missing_or_malformed" if length is None else "length"
                self.assertEqual(record["reject_reasons"], ["turn_2_think_" + suffix])

    @unittest.skipUnless(QWEN.is_dir() and find_spec("transformers"), "Local Qwen tokenizer required")
    def test_local_qwen_counts(self):
        sizes = [29, 30, 80, 81] + [50] * (len(TRACE) - 4)
        samples, record = self.sample(sizes, student_tokenizer())
        self.assertFalse(samples)
        self.assertEqual(record["reject_reasons"], ["turn_1_think_length", "turn_4_think_length"])

    @unittest.skipUnless(QWEN.is_dir() and find_spec("transformers"), "Local Qwen tokenizer required")
    def test_qwen_rollout_prefix_and_sft_labels(self):
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(QWEN, local_files_only=True)
        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": "Who immediately preceded Attlee?"}]
        native = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        self.assertEqual(chat_ids(tokenizer, messages), native)
        for i, action in enumerate(TRACE):
            if i:
                messages.append({"role": "user", "content": "Observation"})
            # Exercise a leading newline, an untagged action and a span over 96 tokens.
            text = action.replace("<think></think>", "" if i == 1 else
                                  "\n<think>" + "word " * 110 + "</think>")
            messages.append({"role": "assistant", "content": text,
                             "tool_calls": [{"type": "function", "function": {"name": "dummy"}}]})
        sample = {"messages": messages, "loss_mask": [int(m["role"] == "assistant") for m in messages]}
        turns = list(masked_turns(sample, tokenizer))
        previous = []
        for pos, turn in enumerate(turns):
            offset = 2 + 2 * pos
            prefix = chat_ids(tokenizer, messages[:offset])
            self.assertEqual(prefix[:len(previous)], previous)
            self.assertEqual(turn["input_ids"][:len(prefix)], prefix)
            labels = turn["labels"]
            self.assertEqual(labels[:len(prefix)], [-100] * len(prefix))
            self.assertEqual(labels[-1], tokenizer.eos_token_id)
            target = labels[len(prefix):-1]
            self.assertEqual(tokenizer.decode(target), messages[offset]["content"])
            self.assertNotIn(tokenizer.convert_tokens_to_ids("<think>"), target)
            self.assertNotIn(tokenizer.convert_tokens_to_ids("</think>"), target)
            previous = turn["input_ids"]
        rendered = tokenizer.apply_chat_template(messages, tokenize=False,
                                                  tools=[{"type": "function", "function": {"name": "dummy"}}])
        self.assertNotIn("<tool_call>", rendered)
        self.assertNotIn("dummy", rendered)
        self.assertNotIn("<tool_call>", tokenizer.decode(previous))
        with self.assertRaises(ValueError):
            chat_ids(tokenizer, messages + [{"role": "tool", "content": "unexpected"}])


class WordTokenizer:
    def encode(self, text, add_special_tokens=False):
        return text.split()
