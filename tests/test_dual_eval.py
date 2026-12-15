"""Offline cohort checks. No model, teacher requests, or training are required."""
import io
import json
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from bi_layer_agent.datasets import answer_list, load_questions, paths
from bi_layer_agent.eval import _id_digest, dual_test_summary, load_test_manifest, main


class DualTestReports(unittest.TestCase):
    def test_full_official_ids_match_frozen_masks(self):
        for dataset, total, null_count, clean, excluded in (
            ("cron", 8344, 198, 8179, 165), ("multitq", 54584, 0, 54583, 1)
        ):
            with self.subTest(dataset=dataset):
                manifest = load_test_manifest(dataset)
                questions = list(load_questions(paths(dataset, "test")[1], split="test"))
                ids = [qa.qid for qa in questions]
                nulls = [qa.qid for qa in questions if qa.null_answer]
                removed = set(manifest["excluded_ids"])
                self.assertEqual((manifest["raw"], manifest["scored"], manifest["unlabeled"]),
                                 (total, total, 0))
                self.assertEqual(len(ids), total)
                self.assertEqual((len(nulls), manifest["null_answers"]), (null_count, null_count))
                self.assertEqual(_id_digest(nulls), manifest["null_ids_sha256"])
                self.assertTrue(removed.isdisjoint(nulls))
                self.assertTrue(all(qa.answers == ["No Answer"] for qa in questions if qa.null_answer))
                self.assertEqual(_id_digest(ids), manifest["scored_ids_sha256"])
                self.assertEqual(len(removed), excluded)
                self.assertTrue(removed.issubset(ids))
                self.assertEqual(len(set(ids) - removed), clean)
                self.assertEqual(manifest["clean_scored"], clean)
                self.assertEqual(manifest["clean_raw"], total - excluded)
        self.assertEqual(load_test_manifest("cron")["overlap_by_level"], {"simple": 165})

    def test_null_is_explicit_and_test_only(self):
        for field in ("answer", "answers"):
            self.assertEqual(answer_list({field: None}, split="test"), ["No Answer"])
            for split in ("train", "dev", "validation", None):
                self.assertEqual(answer_list({field: None}, split=split), [])
        for malformed in ({}, {"answers": []}, {"answer": " "}, {"answers": [None]}):
            with self.assertRaisesRegex(ValueError, "Missing test answer"):
                answer_list(malformed, split="test")

    def test_reject_modified_legacy_or_full_mask(self):
        mask = load_test_manifest("cron")
        with TemporaryDirectory() as temp, patch("bi_layer_agent.eval.TEST_MASKS", Path(temp)):
            path = Path(temp) / "cron.historical.json"
            path.write_text(json.dumps(mask))
            self.assertEqual(load_test_manifest("cron"), mask)
            for field in ("null_ids_sha256", "scored_ids_sha256", "excluded_ids_sha256", "clean_scored"):
                path.write_text(json.dumps(dict(mask, **{field: "bad"})))
                with self.assertRaises(ValueError):
                    load_test_manifest("cron")
            del mask["null_answers"]
            del mask["null_ids_sha256"]
            mask.update(scored=8146, unlabeled=198, clean_scored=7981)
            path.write_text(json.dumps(mask))
            with self.assertRaisesRegex(ValueError, "legacy"):
                load_test_manifest("cron")

    def test_dual_report_reuses_the_same_predictions(self):
        def record(qid, correct):
            return dict(id=qid, level="simple", difficulty="easy", kind="time", hits_at_1=correct,
                        exact_set_em=correct, f1=correct, updates=1, self_correction=False,
                        initialized=True, retrieved=True, bound=True, answered=True,
                        grounded_correct=bool(correct), turns=4, context_tokens=400,
                        error=None, truncated=False)

        rows = [record("1", 1), record("2", 0), dict(record("3", 1), null_answer=True)]
        mask = dict(scored=3, scored_ids_sha256=_id_digest(["1", "2", "3"]),
                    excluded_ids={"1": ["sft"]}, null_ids_sha256=_id_digest(["3"]))
        views = dual_test_summary(rows, mask)
        self.assertAlmostEqual(views["official"]["overall"]["f1"], 2 / 3)
        self.assertEqual(views["clean"]["overall"]["f1"], 0.5)
        self.assertEqual(views["clean"]["null_answer"]["n"], 1)
        self.assertEqual(views["official"]["null_answer"]["f1"], 1.0)
        with self.assertRaisesRegex(ValueError, "null"):
            dual_test_summary(rows[:2] + [record("3", 1)], mask)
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
