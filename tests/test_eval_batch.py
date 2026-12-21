"""Offline batch evaluation with a real tokenizer and scripted model outputs."""
from contextlib import redirect_stdout
from importlib.util import find_spec
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from bi_layer_agent import eval as evaluation
from bi_layer_agent.datasets import QA
from bi_layer_agent.hybrid_engine import HybridEngine
from bi_layer_agent.vllm_policy import select_backend
from tests.test_batch_rollout import Scripted, chatml_tokenizer
from tests.test_environment import FACTS, INIT, policy


def questions():
    return [
        QA("First?", ["Alpha"], "hard", "entity", "7", hint="canonical name"),
        QA("Second?", ["No Answer"], "hard", "time", "3", null_answer=True),
        QA("Third?", ["Beta"], "easy", "entity", "6", required_events=("hidden proof",)),
    ]


@unittest.skipUnless(find_spec("transformers") and find_spec("torch"), "Requires CPU PyTorch and transformers")
class EvaluationBatches(unittest.TestCase):
    def test_batch_matches_serial_and_keeps_gold_and_proofs_private(self):
        qa = questions()
        engine = HybridEngine(FACTS)
        waves = [[INIT, "bad"], ["<answer>Alpha</answer>", INIT], ["<answer>null</answer>"],
                 [INIT], ["<answer>Beta</answer>"]]
        tok = chatml_tokenizer()
        batched = Scripted(tok, waves)
        with patch.object(evaluation, "rollout_batch", wraps=evaluation.rollout_batch) as rollout:
            rows = list(evaluation.evaluate_batches(engine, batched, iter(qa), batch_size=2))
        self.assertEqual(batched.sizes, [2, 2, 1, 1, 1])
        self.assertEqual([call.args[2] for call in rollout.call_args_list], [["First?", "Second?"], ["Third?"]])
        self.assertEqual(rollout.call_args_list[0].kwargs["hints"], ["canonical name", ""])
        self.assertEqual([r["id"] for r, _ in rows], ["7", "3", "6"])
        self.assertEqual(rows[1][0]["recovered"], 1)
        for question, (row, episode) in zip(qa, rows, strict=True):
            prompt = tok.decode(episode.samples[0].prompt)
            self.assertNotIn("hidden proof", prompt)
            self.assertNotIn("Alpha", prompt)
            self.assertNotIn("Beta", prompt)
            actions = [s.text for s in episode.samples]
            serial, _ = evaluation.evaluate_one(engine, policy(actions), question)
            self.assertEqual(dict(row, context_tokens=0), serial)

    def test_vllm_eval_loads_one_static_engine_and_reuses_dual_test_predictions(self):
        from transformers import GenerationConfig, Qwen3Config
        tok = chatml_tokenizer()
        waves = iter([[INIT, INIT], ["<answer>Alpha</answer>", "<answer>No Answer</answer>"],
                      [INIT], ["<answer>Beta</answer>"]])
        factory, sampling_params = Mock(), Mock()

        def generate(requests, **kwargs):
            actions = next(waves)
            self.assertEqual(len(requests), len(actions))
            return [SimpleNamespace(outputs=[SimpleNamespace(
                token_ids=tok.encode(text, add_special_tokens=False) + [tok.eos_token_id])]) for text in actions]

        factory.return_value.generate.side_effect = generate
        manifest = dict(evaluation._test_counts(["7", "3", "6"], ["3"]), excluded_ids={"7": ["sft"]})
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            tok.save_pretrained(folder)
            Qwen3Config(max_position_embeddings=12000).save_pretrained(folder)
            GenerationConfig(eos_token_id=tok.eos_token_id).save_pretrained(folder)
            argv = ["eval", "--dataset", "cron", "--dual-test", "--lexical-only", "--precision", "fp32",
                    "--model", tmp, "--output", tmp, "--eval-batch-size", "2", "--save-traces"]
            with patch("sys.argv", argv), patch.object(evaluation, "load_test_manifest", return_value=manifest), \
                    patch.object(evaluation, "inputs", return_value=(HybridEngine(FACTS), iter(questions()))), \
                    patch("bi_layer_agent.vllm_policy.version", return_value="0.11.0"), \
                    patch("torch.cuda.is_available", return_value=True), patch("torch.cuda.empty_cache"), \
                    patch.object(evaluation, "vllm_api"), \
                    patch("bi_layer_agent.vllm_policy.vllm_api", return_value=(factory, sampling_params)), \
                    patch.object(evaluation, "load_model", side_effect=AssertionError("extra actor")), \
                    redirect_stdout(io.StringIO()):
                evaluation.main()
            factory.assert_called_once()
            self.assertFalse(factory.call_args.kwargs["enable_sleep_mode"])
            self.assertTrue(factory.call_args.kwargs["enable_prefix_caching"])
            self.assertEqual(factory.call_args.kwargs["max_num_seqs"], 2)
            self.assertEqual(factory.call_args.kwargs["model"], tmp)
            self.assertEqual(factory.return_value.generate.call_count, 4)
            factory.return_value.sleep.assert_not_called()
            factory.return_value.apply_model.assert_not_called()
            rows = [json.loads(s) for s in (folder / "predictions.jsonl").read_text().splitlines()]
            self.assertEqual([r["id"] for r in rows], ["7", "3", "6"])
            self.assertTrue(all("messages" in r for r in rows))
            report = json.loads((folder / "report.json").read_text())
            self.assertEqual((report["eval_backend"], report["eval_batch_size"]), ("vllm", 2))
            self.assertEqual(report["vllm_max_model_len"], 12000)
            self.assertEqual(report["test_views"]["official"]["overall"]["n"], 3)
            self.assertEqual(report["test_views"]["clean"]["overall"]["n"], 2)
            self.assertEqual(report["test_views"]["clean"]["null_answer"]["exact_set_em"], 1.)

    def test_cpu_fallback_honors_microbatch_and_limit(self):
        with patch("bi_layer_agent.vllm_policy.version", return_value="0.11.0"):
            self.assertEqual(select_backend("auto", "cuda:0", False, evaluation=True), "hf")
            with self.assertRaisesRegex(ValueError, "eval-backend"):
                select_backend("vllm", "cpu", True, evaluation=True)
        with TemporaryDirectory() as tmp:
            argv = ["eval", "--dataset", "icews", "--domain", "ood", "--device", "cpu",
                    "--model", tmp, "--output", tmp, "--limit", "2", "--eval-hf-batch-size", "1"]
            scripted = Scripted(chatml_tokenizer(), [[INIT, INIT],
                                ["<answer>Alpha</answer>", "<answer>null</answer>"]])
            with patch("sys.argv", argv), patch.object(evaluation, "LocalPolicy", return_value=scripted) as hf, \
                    patch.object(evaluation, "inputs", return_value=(HybridEngine(FACTS), iter(questions()))), \
                    patch.object(evaluation, "load_model", return_value=(SimpleNamespace(dtype="fp32"), None)), \
                    patch.object(evaluation, "vllm_api", side_effect=AssertionError("unexpected GPU")), \
                    redirect_stdout(io.StringIO()):
                evaluation.main()
            self.assertEqual(hf.call_args.kwargs["batch_size"], 1)
            self.assertEqual(scripted.sizes, [2, 2])
            report = json.loads((Path(tmp) / "report.json").read_text())
            self.assertEqual((report["eval_backend"], report["eval_hf_batch_size"]), ("hf", 1))
            self.assertEqual(report["summary"]["overall"]["n"], 2)
            self.assertEqual(report["summary"]["null_answer"]["exact_set_em"], 1.)
            self.assertNotIn("test_views", report)
