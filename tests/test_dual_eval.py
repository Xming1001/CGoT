"""Offline cohort checks. No model, teacher requests, or training are required."""
import io
import unittest
from contextlib import redirect_stderr
from unittest.mock import patch

from bi_layer_agent.datasets import load_questions, paths
from bi_layer_agent.eval import _id_digest, dual_test_summary, load_test_manifest, main


class DualTestReports(unittest.TestCase):
    def test_full_official_ids_match_frozen_masks(self):
        for dataset, total, scored, clean, excluded in (
            ("cron", 8344, 8146, 7981, 165), ("multitq", 54584, 54584, 54583, 1)
        ):
            with self.subTest(dataset=dataset):
                manifest = load_test_manifest(dataset)
                ids = [qa.qid for qa in load_questions(paths(dataset, "test")[1], split="test")]
                removed = set(manifest["excluded_ids"])
                self.assertEqual(manifest["raw"], total)
                self.assertEqual(len(ids), scored)
                self.assertEqual(_id_digest(ids), manifest["scored_ids_sha256"])
                self.assertEqual(len(removed), excluded)
                self.assertTrue(removed.issubset(ids))
                self.assertEqual(len(set(ids) - removed), clean)
                self.assertEqual(manifest["clean_scored"], clean)
                self.assertEqual(manifest["clean_raw"], total - excluded)
        self.assertEqual(load_test_manifest("cron")["overlap_by_level"], {"simple": 165})

    def test_dual_report_reuses_the_same_predictions(self):
        def record(qid, correct):
            return dict(id=qid, level="simple", difficulty="easy", kind="time", hits_at_1=correct,
                        exact_set_em=correct, f1=correct, updates=1, self_correction=False,
                        initialized=True, retrieved=True, bound=True, answered=True,
                        grounded_correct=bool(correct), turns=4, context_tokens=400,
                        error=None, truncated=False)

        rows = [record("1", 1), record("2", 0), record("3", 1)]
        mask = dict(scored=3, scored_ids_sha256=_id_digest(["1", "2", "3"]),
                    excluded_ids={"1": ["sft"]})
        views = dual_test_summary(rows, mask)
        self.assertAlmostEqual(views["official"]["overall"]["f1"], 2 / 3)
        self.assertEqual(views["clean"]["overall"]["f1"], 0.5)
        self.assertEqual(views["historical_overlap"]["level/simple"]["f1"], 1.0)
        for invalid in (rows[:2], rows + rows[:1], rows[:2] + [record("4", 1)]):
            with self.assertRaises(ValueError):
                dual_test_summary(invalid, mask)

    def test_reject_non_official_data_before_model_load(self):
        for option in (["--qa", "subset.jsonl"], ["--limit", "2"], ["--split", "dev"], ["--paraphrase"]):
            args = ["eval", "--dataset", "cron", "--dual-test", "--output", "unused", *option]
            with patch("sys.argv", args), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as err:
                main()
            self.assertEqual(err.exception.code, 2)
