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

from bi_layer_agent import datasets, eval as evaluation, train_sft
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
        save_json(self.root / "zero_leakage_audit.json", {
            "status": "passed", "scope": "final", "strict_only": False, "strict_official_manifests": True,
            "default_sft": "with_no_answer", "files": {"with_no_answer/" + self.path.name: fingerprint(self.path)},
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
                                                         "facts": 1, "raw": 2, "scored": 1, "unlabeled": 1})
            output = directory / "result"
            argv = ["eval", "--dataset", "icews", "--domain", "ood", "--split", "test",
                    "--model", str(directory), "--lexical-only", "--output", str(output)]
            with patch("sys.argv", argv), patch.object(evaluation, "load_model",
                    return_value=(SimpleNamespace(dtype="fp32"), None)), patch.object(evaluation, "LocalPolicy"), \
                    patch.object(evaluation, "evaluate_one", return_value=({"id": "1"}, None)) as evaluate, \
                    patch.object(evaluation, "summarize", return_value={"overall": {"n": 1}}), \
                    patch("bi_layer_agent.rollout.calibrate", side_effect=AssertionError("runtime calibration")), \
                    redirect_stdout(io.StringIO()):
                evaluation.main()
            evaluate.assert_called_once()
            self.assertEqual(evaluate.call_args.args[2].hint, "canonical name")
            report = json.loads((output / "report.json").read_text())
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

            def call(mode, task, ok=True):
                res = subprocess.run(["bash", str(script), mode, "base", task, "out"],
                                     env=env, text=True, capture_output=True)
                self.assertEqual(res.returncode, 0 if ok else 2, res.stderr)
                return res.stdout.splitlines()

            for task in ("multitq", "cron", "all"):
                args = call("sft", task)
                self.assertEqual(args[args.index("--dataset") + 1], task)
            for task in ("multitq", "cron", "icews"):
                args = call("test", task)
                self.assertEqual(args[args.index("--split") + 1], "test")
                self.assertEqual(args[args.index("--domain") + 1], "ood" if task == "icews" else "in")
                self.assertEqual("--dual-test" in args, task != "icews")
            for mode in ("sft", "grpo", "dev"):
                call(mode, "icews", ok=False)
            for mode in ("grpo", "dev", "test"):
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
            self.assertEqual(default_steps(root, "cron", "reverse", "both"), 300)
            budgets = {"cron": (11995, 2843, 14628), "multitq": (102700, 282592, 125244)}
            save_json(plan, {"datasets": {k: {"steps": n} for k, (_, _, n) in budgets.items()}})
            audit["files"]["strict/grpo_plan.json"] = fingerprint(plan)
            save_json(lock, audit)
            for task, (hard, easy, total) in budgets.items():
                self.assertEqual(reverse_capacity(hard, easy), total)
                self.assertEqual(default_steps(root, task, "reverse", "both"), total)
                self.assertEqual(sum(stage_counts(total)[:2]), hard)
                self.assertGreater(sum(stage_counts(total + 1)[:2]), hard)
            plan.write_text("{}")
            with self.assertRaises(ValueError):
                default_steps(root, "cron", "reverse", "both")
