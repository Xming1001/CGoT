"""Exercise the real SFT selection, portable shell routing and offline OOD inputs."""
from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import io
import json
import os
import shutil
import subprocess
import unittest

from bi_layer_agent import datasets, eval as evaluation, train_grpo, train_sft
from bi_layer_agent.clean_splits import fingerprint, write
from bi_layer_agent.rollout import check_checkpoint_dataset
from bi_layer_agent.train_grpo import default_steps, reverse_capacity, stage_counts
from bi_layer_agent.zero_leakage_audit import save_json
from tests.test_base_compatibility import dialogue, header_tokenizer


class SftSelection(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.path = self.root / "with_no_answer/sft.standard.jsonl"
        self.samples = []
        for i, dataset in enumerate(("multitq", "cron", "cron")):
            row = dict(dialogue(), id=str(i), dataset=dataset, split="train", phase="primary",
                       source={"file": "train.json", "id": str(i)})
            if i == 2:
                row.update(phase="derived", source={"type": "derived_train", "parents": [{"id": "p"}],
                                                    "proof_sha256": "1" * 64})
            self.samples.append(row)
        self.lock()

    def lock(self):
        write(self.path, self.samples)
        prompt = self.root / "student.standard.txt"
        prompt.write_text(self.samples[0]["messages"][0]["content"] + "\n")
        save_json(self.root / "zero_leakage_audit.json", {
            "status": "passed", "scope": "final", "strict_only": False, "strict_official_manifests": True,
            "default_sft": "with_no_answer", "files": {"with_no_answer/" + self.path.name: fingerprint(self.path),
                                                      prompt.name: fingerprint(prompt)},
            "final_sft": {"rows": 2}, "derived_sft": {"rows": 1},
            "combined_sft": {"rows": 3, "derived_train": 1, "by_dataset": {"cron": 2, "multitq": 1}}})

    def run_cli(self, *opts):
        argv = ["train_sft", "--data", str(self.path), "--device", "cpu",
                "--output", str(self.root / "output"), *opts]
        output = io.StringIO()
        with patch("sys.argv", argv), redirect_stdout(output):
            train_sft.main()
        return json.loads(output.getvalue().splitlines()[-1])

    def test_check_data_reports_selection_and_legacy_default_without_weights(self):
        with patch.object(train_sft, "load_model", side_effect=AssertionError("unexpected weights")):
            for dataset, size in (("multitq", 1), ("cron", 2), ("all", 3)):
                opts = [] if dataset == "all" else ["--dataset", dataset]
                info = self.run_cli("--check-data", *opts)
                self.assertEqual((info["sft_dataset"], info["sft_rows"], info["sft_actions"]),
                                 (dataset, size, size * 2))
            self.assertFalse((self.root / "output").exists())

    def test_excluded_rows_are_still_hash_and_provenance_checked(self):
        self.samples[-1]["source"].pop("parents")
        write(self.path, self.samples)
        with self.assertRaisesRegex(ValueError, "audited selection"):
            self.run_cli("--dataset", "multitq", "--check-data")
        self.lock()
        with self.assertRaisesRegex(ValueError, "provenance"):
            self.run_cli("--dataset", "multitq", "--check-data")

    @unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "CPU PyTorch and tokenizer required")
    def test_only_selected_actions_reach_optimizer_and_metadata(self):
        import torch
        tok = header_tokenizer()

        class TinyActor(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.bias = torch.nn.Parameter(torch.zeros(len(tok)))
                self.config = SimpleNamespace(use_cache=True)
                self.device, self.dtype = self.bias.device, self.bias.dtype

            def forward(self, input_ids, logits_to_keep, use_cache):
                return SimpleNamespace(logits=self.bias.expand(1, logits_to_keep, -1))

            def save_pretrained(self, path, safe_serialization):
                path.mkdir(exist_ok=True)

        original_hash = fingerprint(self.path)
        for dataset, ids in (("multitq", ["0"]), ("cron", ["1", "2"])):
            with self.subTest(dataset=dataset), patch.object(train_sft, "load_model", return_value=(TinyActor(), tok)), \
                    patch.object(train_sft, "masked_turns", wraps=train_sft.masked_turns) as turns:
                self.run_cli("--dataset", dataset, "--epochs", "2", "--gradient-accumulation-steps", "2")
                self.assertCountEqual([c.args[0]["id"] for c in turns.call_args_list], ids * 2)
                info = json.loads((self.root / "output/bilayer.json").read_text())
                self.assertEqual(info["sft_dataset"], dataset)
                self.assertEqual(info["sft_sha256"], original_hash)
                self.assertEqual((info["sft_rows"], info["sft_actions"]), (len(ids), 2 * len(ids)))
                self.assertEqual((info["trained_rows"], info["trained_actions"]), (2 * len(ids), 4 * len(ids)))
                self.assertEqual(info["updates"], 2 * len(ids))
        self.assertEqual(fingerprint(self.path), original_hash)


class HandoffRoutes(unittest.TestCase):
    def test_icews_eval_uses_frozen_hints_with_only_test_and_graph(self):
        with TemporaryDirectory() as folder, patch.object(datasets, "TIMELINE", Path(folder)):
            directory = Path(folder) / "icews-actor-official-sample"
            directory.mkdir()
            kg, qa = datasets.paths("icews", "test")
            kg.write_text("id,subject,predicate,object,start_time,end_time\n1,A,led,B,2000-01-01,2002-01-01\n")
            with self.assertRaisesRegex(FileNotFoundError, "ICEWS"):
                datasets.icews_test_info()
            row = {"split": "test", "question": "Who led B?", "id": 1, "answer": "A",
                   "question_level": "simple", "answer_type": "subject"}
            save_json(qa, [row, dict(row, id=2, answer=None)])
            self.assertEqual(datasets.icews_test_info(), {"dataset": "icews", "split": "test",
                "facts": 1, "raw": 2, "scored": 2, "unlabeled": 0, "null_answers": 1})
            output = directory / "result"
            argv = ["eval", "--dataset", "icews", "--domain", "ood", "--split", "test",
                    "--eval-backend", "hf",
                    "--model", str(directory), "--lexical-only", "--output", str(output)]
            from tests.test_environment import INIT, policy
            actions = [INIT, "<answer>A</answer>", INIT, "<answer>no answer</answer>"]
            with patch("sys.argv", argv), patch.object(evaluation, "load_model",
                    return_value=(SimpleNamespace(dtype="fp32"), None)), \
                    patch.object(evaluation, "LocalPolicy", return_value=policy(actions)), \
                    patch.object(evaluation, "evaluate_one", wraps=evaluation.evaluate_one) as evaluate, \
                    patch("bi_layer_agent.rollout.calibrate", side_effect=AssertionError("runtime calibration")), \
                    redirect_stdout(io.StringIO()):
                evaluation.main()
            self.assertEqual(evaluate.call_count, 2)
            self.assertEqual([c.args[2].hint for c in evaluate.call_args_list], ["canonical name"] * 2)
            self.assertEqual(evaluate.call_args.args[2].answers, ["No Answer"])
            report = json.loads((output / "report.json").read_text())
            self.assertEqual(report["test_counts"]["null_answers"], 1)
            self.assertEqual(report["summary"]["overall"]["n"], 2)
            self.assertEqual(report["summary"]["null_answer"]["exact_set_em"], 1.0)
            self.assertEqual(len((output / "predictions.jsonl").read_text().splitlines()), 2)
            self.assertEqual((report["domain"], report["dataset"]), ("ood", "icews"))
            self.assertNotIn("test_views", report)

    def test_shell_dispatch_without_gpu(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            script = root / "b200/run.sh"
            script.parent.mkdir()
            shutil.copyfile(Path(__file__).resolve().parents[1] / "b200/run.sh", script)
            stage = root / "run"
            stage.mkdir()
            save_json(stage / "zero_leakage_audit.json", {"default_sft": "with_no_answer"})
            (root / "config.json").write_text("{}")
            stub = root / "capture"
            stub.write_text('#!/bin/bash\ncase "$2" in\n-c) echo with_no_answer ;;\n'
                            '-m) printf "%s\\n" "$@" ;;\n-) cat >/dev/null ;;\n*) exit 1 ;;\nesac\n')
            stub.chmod(0o700)
            env = dict(os.environ, PYTHON_BIN=str(stub), BILAYER_STAGE_DIR=str(stage),
                       BILAYER_E5=str(root), SFT_SOURCE="auto", PROMPT_VARIANT="standard")
            env.pop("MAX_TURNS", None)
            for name in ("STEPS", "BATCH_SIZE", "GROUP_SIZE", "SAVE_EVERY", "FULL_POOL", "RESUME_FROM",
                         "REWARD_PROFILE", "ROLLOUT_BACKEND", "MICRO_BATCH_SIZE", "REF_BATCH_SIZE", "HF_BATCH_SIZE"):
                env.pop("GRPO_" + name, None)

            def call(mode, task, ok=True):
                res = subprocess.run(["bash", str(script), mode, "base", task, "out"],
                                     env=env, text=True, capture_output=True)
                self.assertEqual(res.returncode, 0 if ok else 2, res.stderr)
                return res.stdout.splitlines()

            def options(args, option):
                return [args[i+1] for i, v in enumerate(args) if v == option]

            for task in ("multitq", "cron", "all"):
                args = call("sft", task)
                self.assertEqual(options(args, "--dataset"), [task])
                self.assertEqual(options(args, "--max_turns"), ["12"])
                self.assertNotIn("--reward-profile", args)
            for mode, copies in (("check", 4), ("grpo", 1)):
                args = call(mode, "cron")
                self.assertEqual(options(args, "--reward-profile"), ["v4", "v5"] * 2 if mode == "check" else ["v5"])
                if mode == "check":
                    self.assertEqual(args.count("bi_layer_agent.train_sft"), 12)
                    self.assertEqual(options(args, "--dataset")[-4:], ["cron", "cron", "multitq", "multitq"])
                self.assertEqual(options(args, "--max_turns"), ["12"] * (16 if mode == "check" else 1))
                for opt, value in (("--steps", "500"), ("--batch-size", "16"),
                                   ("--group-size", "8"), ("--save-every", "100"),
                                   ("--rollout-backend", "auto"), ("--micro-batch-size", "4"),
                                   ("--ref-batch-size", "8"), ("--hf-batch-size", "8")):
                    self.assertEqual(options(args, opt), [value] * copies)
            for task in ("cron", "multitq"):
                args = call("grpo-pair", task)
                self.assertEqual(args.count("bi_layer_agent.train_grpo"), 2)
                self.assertEqual(options(args, "--model"), ["base", "base"])
                self.assertEqual(options(args, "--dataset"), [task, task])
                self.assertEqual(options(args, "--reward-profile"), ["v4", "v5"])
                self.assertEqual(options(args, "--output"), ["out/v4", "out/v5"])
            env["GRPO_REWARD_PROFILE"] = "v4"
            self.assertEqual(options(call("grpo", "multitq"), "--reward-profile"), ["v4"])
            env.pop("GRPO_REWARD_PROFILE")
            env.update(GRPO_STEPS="20", GRPO_BATCH_SIZE="2", GRPO_GROUP_SIZE="6", GRPO_SAVE_EVERY="0",
                       GRPO_ROLLOUT_BACKEND="hf", GRPO_MICRO_BATCH_SIZE="2", GRPO_REF_BATCH_SIZE="3",
                       BILAYER_RETRIEVER_DEVICE="cpu")
            for mode in ("grpo", "check"):
                args = call(mode, "multitq")
                for opt, value in (("--steps", "20"), ("--batch-size", "2"),
                                   ("--group-size", "6"), ("--save-every", "0"),
                                   ("--rollout-backend", "hf"), ("--micro-batch-size", "2"),
                                   ("--ref-batch-size", "3"), ("--retriever-device", "cpu")):
                    self.assertEqual(args[args.index(opt) + 1], value)
            env.update(GRPO_FULL_POOL="1", GRPO_RESUME_FROM="step-100")
            call("grpo-pair", "cron", ok=False)
            args = call("grpo", "cron")
            self.assertIn("--full-pool", args)
            self.assertNotIn("--steps", args)
            self.assertEqual(args[args.index("--resume-from") + 1], "step-100")
            for task in ("multitq", "cron", "icews"):
                args = call("test", task)
                self.assertEqual(args[args.index("--max_turns") + 1], "12")
                self.assertEqual(args[args.index("--split") + 1], "test")
                self.assertEqual(args[args.index("--domain") + 1], "ood" if task == "icews" else "in")
                self.assertEqual("--dual-test" in args, task != "icews")
                self.assertEqual(args[args.index("--eval-backend") + 1], "auto")
                self.assertEqual(args[args.index("--eval-batch-size") + 1], "128")
            env.update(EVAL_BACKEND="vllm", EVAL_BATCH_SIZE="64", EVAL_VLLM_MEMORY_FRACTION="0.7", MAX_TURNS="10")
            for mode in ("dev", "test"):
                args = call(mode, "cron")
                self.assertEqual(args[args.index("--max_turns") + 1], "10")
                for opt, value in (("--eval-backend", "vllm"), ("--eval-batch-size", "64"),
                                   ("--vllm-memory-fraction", "0.7")):
                    self.assertEqual(args[args.index(opt) + 1], value)
            env.pop("GRPO_RESUME_FROM")
            for mode in ("sft", "grpo", "grpo-pair", "dev"):
                call(mode, "icews", ok=False)
            for mode in ("grpo", "grpo-pair", "dev", "test"):
                call(mode, "all", ok=False)

    def test_checkpoint_compatibility(self):
        with TemporaryDirectory() as folder:
            meta = Path(folder) / "bilayer.json"
            for info in ({}, {"sft_dataset": "all"}, {"sft_dataset": "cron"}, {"dataset": "cron"}):
                save_json(meta, info)
                self.assertEqual(check_checkpoint_dataset(folder, "cron"), info)
            for info in ({"dataset": "multitq"}, {"sft_dataset": "multitq"}):
                save_json(meta, info)
                with self.assertRaisesRegex(ValueError, "cron"):
                    check_checkpoint_dataset(folder, "cron")

    def test_expanded_and_legacy_step_budgets(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            plan = root / "strict/grpo_plan.json"
            plan.parent.mkdir()
            lock = root / "zero_leakage_audit.json"
            audit = {"status": "passed", "scope": "final", "strict_only": True, "files": {}}
            save_json(lock, audit)
            self.assertEqual(default_steps(root, "cron", "reverse", "both"), 500)
            budgets = {"cron": (11995, 2843, 14628), "multitq": (102700, 282592, 125244)}
            save_json(plan, {"datasets": {k: {"steps": n} for k, (_, _, n) in budgets.items()}})
            audit["files"]["strict/grpo_plan.json"] = fingerprint(plan)
            save_json(lock, audit)
            for task, (hard, easy, total) in budgets.items():
                self.assertEqual(reverse_capacity(hard, easy), total)
                self.assertEqual(default_steps(root, task, "reverse", "both"), 500)
                self.assertEqual(default_steps(root, task, "reverse", "1"), 200)
                self.assertEqual(default_steps(root, task, "reverse", "2"), 300)
                self.assertEqual(default_steps(root, task, "reverse", "both", full_pool=True), total // 16)
                self.assertEqual(default_steps(root, task, "reverse", "both", batch_size=1,
                                               full_pool=True), total)
                self.assertEqual(sum(stage_counts(total)[:2]), hard)
                self.assertGreater(sum(stage_counts(total + 1)[:2]), hard)
            plan.write_text("{}")
            with self.assertRaises(ValueError):
                default_steps(root, "cron", "reverse", "both", full_pool=True)


class GrpoBatches(unittest.TestCase):
    def setUp(self):
        # Transformers memory-maps weights. NFS can leave an open .nfs file
        # during cleanup, so keep these tiny synthetic checkpoints node-local.
        scratch = os.environ.get("SLURM_TMPDIR") or ("/tmp" if Path("/tmp").is_dir() else None)
        folder = TemporaryDirectory(dir=scratch)
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.base = self.root / "sft"
        self.base.mkdir()
        self.kg = self.root / "kg.csv"
        self.kg.write_text("id,subject,predicate,object,start_time,end_time\n1,A,R,B,2000,2002\n")

    def pools(self, hard, easy, *, intervals=False):
        files = {}
        for stage, size in ((1, hard), (2, hard + easy)):
            path = self.root / "strict" / f"cron.rl_s{stage}.jsonl"
            write(path, (dict(id=i, question=f"Question {i}?", answer="A", split="train",
                              temporal_relation="union" if intervals and i < 1000 else "other",
                              question_level="medium" if i < hard else "simple") for i in range(size)))
            files[str(path.relative_to(self.root))] = fingerprint(path)
        save_json(self.root / "zero_leakage_audit.json",
                  {"status": "passed", "scope": "final", "strict_only": True, "files": files})

    def cli(self, output, *extra):
        argv = ["grpo", "--dataset", "cron", "--data-root", str(self.root), "--model", str(self.base),
                "--kg", str(self.kg), "--lexical-only", "--device", "cpu", "--output", str(output), *extra]
        stream = io.StringIO()
        with patch("sys.argv", argv), redirect_stdout(stream):
            train_grpo.main()
        return json.loads(stream.getvalue().splitlines()[0])

    def test_check_data_default_500_batches_and_no_reuse_across_stages(self):
        self.pools(6560, 1440)
        output = self.root / "unused"
        report = self.cli(output, "--check-data")
        v4 = self.cli(output, "--check-data", "--reward-profile", "v4")
        self.assertEqual((report["dataset"], report["reward_profile"]), ("cron", "v5"))
        self.assertEqual((v4["dataset"], v4["reward_profile"]), ("cron", "v4"))
        self.assertRegex(report["schedule_sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual(report["schedule_sha256"], v4["schedule_sha256"])
        changed = self.cli(output, "--check-data", "--seed", "43")
        self.assertNotEqual(report["schedule_sha256"], changed["schedule_sha256"])
        self.assertFalse(output.exists())
        self.assertEqual([report[k] for k in ("steps", "batch_size", "group_size", "save_every")],
                         [500, 16, 8, 100])
        self.assertEqual([report[k] for k in ("total_questions", "unique_ids", "unique_questions",
                                               "total_rollouts")], [8000, 8000, 8000, 64000])
        self.assertEqual(report["stages"], {"1/hard": 3200, "2/hard": 3360, "2/easy": 1440})
        plan = train_grpo.schedule(self.root, "cron", 500, 42)
        self.assertEqual([phase for phase, _ in plan], [1] * 3200 + [2] * 4800)
        args = SimpleNamespace(steps=500, batch_size=16, group_size=8)
        with self.assertRaisesRegex(ValueError, "normalized question"):
            duplicate = datasets.QA(" QUESTION  " + plan[1][1].qid + "!!", ["A"], "hard", "medium", "new")
            train_grpo.schedule_summary(args, [(1, duplicate)] + plan[1:])
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            self.cli(output, "--check-data", "--steps", "501")

    def test_refusals_replace_hard_slots_within_each_stage(self):
        self.pools(7000, 1500, intervals=True)
        folder = self.root / "rl_refusal"
        folder.mkdir()
        records, proofs = [], []
        parent = 0
        for level, size in (("medium", 2), ("complex", 3)):
            for op in ("union", "intersection"):
                for _ in range(40):
                    qid = f"cron_rl_na_{len(records)}"
                    refs = [{"id": str(1000 + i)} for i in range(parent, parent + size)]
                    parent += size
                    records.append(dict(id=qid, question=f"Separate {qid}?", answer="No Answer",
                                        temporal_relation=op, question_level=level, split="train",
                                        source={"parents": refs}))
                    proofs.append(dict(id=qid, events=[str(int(p["id"]) % 200) for p in refs]))
        write(folder / "cron.jsonl", records)
        write(folder / "proofs.jsonl", proofs)
        save_json(folder / "audit.json", {})
        with patch("bi_layer_agent.rl_refusal.verify") as verify:
            summary = self.cli(self.root / "unused", "--check-data")
            # Only medium/union has positives, yet all four buckets participate.
            self.assertEqual(summary["refusals"], 40)
            self.assertEqual(summary["official_questions"], 7960)
            self.assertEqual(summary["refusals_by_stage"], {"1": 16, "2": 24})
            self.assertEqual(summary["refusal_batches"], 40)
            self.assertEqual(summary["refusal_distinct_events"], 100)
            self.assertEqual(summary["refusal_event_uses"], 100)
            self.assertEqual(summary["max_refusal_event_uses"], 1)
            self.assertEqual(summary["max_refusals_per_batch"], 1)
            self.assertEqual(set(summary["refusal_batch_gaps"]), {"12", "13"})
            self.assertEqual(sum(summary["refusal_batch_gaps"].values()), 39)
            self.assertEqual(summary["stages"], {"1/hard": 3200, "2/hard": 3360, "2/easy": 1440})
            self.assertEqual(summary["refusal_buckets"],
                             {f"{stage}/{level}/{op}": n for stage, n in ((1, 4), (2, 6))
                              for level in ("medium", "complex") for op in ("intersection", "union")})
            verify.assert_called_once_with(self.root, folder)
            plan = train_grpo.schedule(self.root, "cron", 500, 42, refusal_dir=folder)
            positive = train_grpo.schedule(self.root, "cron", 500, 42)
            self.assertEqual(plan, train_grpo.schedule(self.root, "cron", 500, 42, refusal_dir=folder))
            changed = [(a, b) for a, b in zip(positive, plan) if a != b]
            def donor_ids(rows):
                ids = {q.qid for _, q in rows if q.required_events}
                return {p["id"] for r in records if r["id"] in ids for p in r["source"]["parents"]}

            donors = donor_ids(plan)
            self.assertEqual(len(donors), 100)
            self.assertTrue(donors.isdisjoint(q.qid for _, q in plan))
            self.assertTrue(all(a.kind == "other" and a.difficulty == b.difficulty == "hard"
                                and (b.required_events or a.qid in donors)
                                for (_, a), (_, b) in changed))
            first = train_grpo.schedule(self.root, "cron", 200, 42, stage="1", refusal_dir=folder)
            used = {q.qid for _, q in first}
            self.assertEqual(sum(bool(q.required_events) for _, q in first), 16)
            second = train_grpo.schedule(self.root, "cron", 300, 42, stage="2", exclude=used,
                                         refusal_dir=folder)
            self.assertTrue(used.isdisjoint(q.qid for _, q in second))
            self.assertTrue(donor_ids(first + second).isdisjoint(q.qid for _, q in first + second))
            self.assertEqual(sum(bool(q.required_events) for _, q in second), 24)
            self.assertEqual(len({e for _, q in first + second for e in q.required_events}), 100)
            with self.assertRaisesRegex(ValueError, "MultiTQ"):
                train_grpo.schedule(self.root, "multitq", 500, 42, refusal_dir=folder)
            verify.reset_mock()
            official = self.cli(self.root / "unused", "--check-data", "--rl-source", "official")
            self.assertEqual(official["official_questions"], 8000)
            self.assertEqual(official["refusals"], 0)
            verify.assert_not_called()

    def test_small_refusal_buckets_preserve_positives_and_exclude_parents(self):
        from bi_layer_agent.train_grpo import _mix_refusals, _refusal_targets
        self.assertEqual(_refusal_targets(160, 240), (1, 1))
        self.assertEqual(_refusal_targets(0, 199), (0, 0))
        plan = [(1, datasets.QA(f"Q{i}", ["A"], "hard", "union" if i < 8 else
                                "intersection" if i < 11 else "other", str(i), level="medium"))
                for i in range(400)]
        original = list(plan)
        grouped = {}
        parents = {}
        for op in ("union", "intersection"):
            group = [datasets.QA(f"N{i}", ["No Answer"], "hard", op, op + str(i), level="medium",
                                 required_events=(op + str(i),)) for i in range(5)]
            grouped["medium", op] = group
            parents.update({q.qid: {f"blocked-{op}"} if i == 4 else {f"U-{op}-{i}"}
                            for i, q in enumerate(group)})
        prior = {"blocked-union", "blocked-intersection"}
        _mix_refusals(plan, grouped, parents, prior, {1: []}, 42, 10)
        self.assertEqual(plan[:11], original[:11])
        self.assertEqual({q.kind for _, q in plan if q.required_events}, {"union", "intersection"})
        self.assertTrue({"union4", "intersection4"}.isdisjoint(q.qid for _, q in plan))
        self.assertEqual([i // 10 for i, (_, q) in enumerate(plan) if q.required_events], [10, 30])
        with self.assertRaisesRegex(ValueError, "previous stage used"):
            _mix_refusals(original, grouped, parents, prior | {"union4"}, {1: []}, 42, 10)
        with self.assertRaisesRegex(ValueError, "requires 2 independent"):
            _mix_refusals(original, grouped, parents, set(parents), {1: []}, 42, 10)

    def test_fill_interval_positives_only_from_unused_hard_spares(self):
        from bi_layer_agent.train_grpo import _mix_refusals
        def qa(i, kind="other", proof=()):
            return datasets.QA(f"Q{i}", ["No Answer" if proof else "A"], "hard", kind, str(i),
                               level="medium", required_events=proof)

        grouped = {("medium", "union"): [qa(401, "union", ("a",)), qa(402, "union", ("b",))]}
        parents = {"401": {"33"}, "402": {"55"}}
        for spares, total in (([qa(403, "intersection"), qa(404), qa(405)], 2), ([qa(404), qa(405)], 1)):
            plan = [(1, qa(0, "union"))] + [(1, qa(i)) for i in range(1, 400)]
            _mix_refusals(plan, grouped, parents, set(), {1: spares}, 42, 10)
            self.assertEqual(plan[0], (1, qa(0, "union")))
            self.assertEqual(sum(q.kind in ("union", "intersection") and not q.required_events
                                 for _, q in plan), total)
            self.assertEqual(len({q.qid for _, q in plan}), 400)
            self.assertTrue({"33", "55"}.isdisjoint(q.qid for _, q in plan))

    def test_stage2_reads_legacy_and_batched_ids(self):
        self.pools(16, 8)
        trace = self.base / "training.jsonl"
        save_json(self.base / "bilayer.json", {"dataset": "cron", "stage": "1"})
        write(trace, [{"question_id": "0"}, {"question_id": "1"}])
        self.assertEqual(train_grpo.stage1_ids(self.base, "cron"), {"0", "1"})
        with self.assertRaisesRegex(ValueError, "reward_profile"):
            train_grpo.stage1_ids(self.base, "cron", reward_profile="v4")
        save_json(self.base / "bilayer.json", {"dataset": "cron", "stage": "1", "batch_size": 2, "steps": 2})
        write(trace, [{"stage": 1, "question_ids": ["0", "1"]}, {"stage": 1, "question_ids": ["2", "3"]}])
        used = train_grpo.stage1_ids(self.base, "cron")
        self.assertEqual(used, {"0", "1", "2", "3"})
        second = train_grpo.schedule(self.root, "cron", 1, 42, stage="2", exclude=used)
        self.assertTrue(used.isdisjoint(q.qid for _, q in second))
        write(trace, [{"stage": 1, "question_ids": ["0", "1"]}, {"stage": 1, "question_ids": ["1", "3"]}])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            train_grpo.stage1_ids(self.base, "cron")

    @unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "Requires CPU PyTorch")
    def test_real_tiny_weights_batched_log_checkpoint_and_resume(self):
        import torch
        from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM
        from bi_layer_agent.rollout import Turn
        self.pools(68, 20)
        tok = header_tokenizer()
        config = LlamaConfig(vocab_size=len(tok), hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                             num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=64)
        LlamaForCausalLM(config).save_pretrained(self.base)
        tok.save_pretrained(self.base)
        save_json(self.base / "bilayer.json", {"sft_dataset": "cron", "prompt_variant": "standard"})
        output = self.root / "trained"
        resumed = self.root / "continued"
        samples = []

        def sample(engine, policy, question, **opts):
            index = len(samples)
            samples.append(question)
            # One active question in each batch except batch three, which is flat.
            reward = float(index % 2 if index % 128 < 8 and index // 128 != 2 else 0)
            return SimpleNamespace(samples=[Turn("test", [3, 5, 6], [7 + index % 2])], total=reward)

        def sample_batch(engine, policy, questions, **opts):
            self.assertEqual(len(questions), 128)
            return [sample(engine, policy, question) for question in questions]

        def score(ep, *args, reward_profile, **kwargs):
            self.assertEqual(reward_profile, "v4")
            return ep

        with patch.object(train_grpo, "rollout_batch", new=sample_batch), \
                patch.object(train_grpo, "score", new=score):
            opts = ("--steps", "5", "--reward-profile", "v4")
            run = self.cli(output, *opts, "--batch_size", "16", "--save-every", "2")
            self.assertEqual(len(samples), 5 * 16 * 8)
            self.assertEqual(len(set(samples)), 5 * 16)
            rows = [json.loads(line) for line in (output / "training.jsonl").read_text().splitlines()]
            self.assertEqual({(r["dataset"], r["reward_profile"]) for r in rows}, {("cron", "v4")})
            self.assertEqual([r["stage"] for r in rows], [1, 1, 2, 2, 2])
            self.assertEqual([r["updated"] for r in rows], [True, True, False, True, True])
            self.assertEqual([r["active_questions"] for r in rows], [1, 1, 0, 1, 1])
            self.assertEqual([r["step"] for r in rows], list(range(1, 6)))
            self.assertTrue(all(len(r["question_ids"]) == len(r["rewards"]) == 16 for r in rows))
            self.assertEqual(len({qid for r in rows for qid in r["question_ids"]}), 80)
            self.assertEqual(rows[0]["mean_reward"], 4/128)
            self.assertEqual(rows[2]["loss"], 0)
            self.assertEqual({p.name for p in output.glob("step-*")}, {"step-2", "step-4"})
            for path, steps, updates in ((output / "step-2", 2, 2), (output / "step-4", 4, 3), (output, 5, 4)):
                info = json.loads((path / "bilayer.json").read_text())
                self.assertEqual((info["dataset"], info["reward_profile"]), ("cron", "v4"))
                self.assertEqual(info["schedule_sha256"], run["schedule_sha256"])
                self.assertEqual((info["steps"], info["updated_steps"], info["batch_size"]), (steps, updates, 16))
                self.assertEqual((info["total_questions"], info["total_rollouts"]), (steps*16, steps*128))
                self.assertEqual(len((path / "training.jsonl").read_text().splitlines()), steps)
                self.assertTrue((path / "model.safetensors").is_file())
                self.assertEqual(AutoTokenizer.from_pretrained(path).get_vocab(), tok.get_vocab())
                self.assertTrue(LlamaForCausalLM.from_pretrained(path).config.use_cache)
            step2 = output / "step-2"
            self.assertEqual(len(train_grpo.stage1_ids(step2, "cron", reward_profile="v4")), 32)
            with self.assertRaisesRegex(ValueError, "reward_profile"):
                train_grpo.stage1_ids(step2, "cron", reward_profile="v5")
            initial = LlamaForCausalLM.from_pretrained(self.base)
            trained = LlamaForCausalLM.from_pretrained(output)
            self.assertFalse(torch.equal(initial.lm_head.weight, trained.lm_head.weight))
            with self.assertRaisesRegex(ValueError, "reward_profile"):
                self.cli(resumed, "--steps", "5", "--resume-from", str(step2), "--check-data")
            with self.assertRaisesRegex(ValueError, "seed"):
                self.cli(resumed, *opts, "--resume-from", str(step2), "--seed", "10", "--check-data")
            sample_order = list(samples)
            del samples[2*128:]
            summary = self.cli(resumed, *opts, "--resume-from", str(step2), "--save-every", "0")
            self.assertEqual(summary["completed_steps"], 2)
            self.assertEqual(sample_order, samples)
            self.assertFalse(list(resumed.glob("step-*")))
            resumed_log = [json.loads(line) for line in (resumed / "training.jsonl").read_text().splitlines()]
            self.assertEqual(resumed_log[:2], rows[:2])
            self.assertEqual([r["question_ids"] for r in resumed_log], [r["question_ids"] for r in rows])
            self.assertTrue(json.loads((resumed / "bilayer.json").read_text())["optimizer_reinitialized"])
            write(step2 / "training.jsonl", [rows[0], dict(rows[1], reward_profile="v5")])
            with self.assertRaisesRegex(ValueError, "reward_profile"):
                self.cli(resumed, *opts, "--resume-from", str(step2), "--check-data")
            with self.assertRaisesRegex(ValueError, "reward_profile"):
                train_grpo.stage1_ids(step2, "cron", reward_profile="v4")
