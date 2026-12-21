"""CPU-only regression cases for the separate RL refusal lock and witnesses."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from bi_layer_agent import rl_refusal as rl
from bi_layer_agent.datasets import load_questions


def inventory():
    # Several independent physical parents can mention one event.
    donors = {}
    for i in range(160):
        year = 1900 + 10 * (i % 8)
        event = (f"S{i}", "led", f"O{i}", f"{year}-01-01", f"{year+2}-01-01")
        donors[event] = [(event, {"id": f"{i}/{j}"}, f"parent {i}/{j}", {"row": i})
                         for j in range(3)]
    roles = ("sft", "grpo", "val", "test", "dev600")
    return rl.Inventory(donors, set(), set(), {r: set() for r in roles},
                        {r: set() for r in roles}, set(), set())


class RefusalPoolTests(unittest.TestCase):
    def test_reproducible_proofs_and_no_repeated_event_pairs(self):
        inv = inventory()
        records = rl._select(inv)
        self.assertEqual(records, rl._select(inv))
        result = rl._validate(inv, records)
        self.assertEqual(result["rows"], 160)
        self.assertEqual(result["physical_parents"], 400)
        self.assertEqual(result["unique_event_pairs"], 320)
        self.assertLessEqual(result["max_event_uses"], 3)
        self.assertEqual(result["by_type"], {f"{level}/{op}": 40 for level in ("medium", "complex")
                                             for op in ("intersection", "union")})
        self.assertFalse(any(result["normalized_question_overlap"].values()))
        self.assertFalse(any(result["source_id_overlap"].values()))
        for row, proof in records:
            self.assertTrue(row["id"].startswith("cron_rl_na_"))
            self.assertEqual(row["id"], proof["id"])
            self.assertEqual(row["source"]["proof_sha256"], rl.digest(proof))
            self.assertGreater(proof["uncovered_days"], 0)

    def test_rejects_changed_proofs_wrong_parents_and_reused_pairs(self):
        records = rl._select(inventory())
        row, proof = records[0]
        bad = deepcopy(row)
        bad["source"]["parents"][0]["id"] = "not-in-train"
        with self.assertRaisesRegex(ValueError, "physical parent"):
            rl._validate(inventory(), [(bad, proof)])
        with self.assertRaisesRegex(ValueError, "differs from physical"):
            rl._validate(inventory(), [(row, dict(proof, uncovered_days=0))])
        with self.assertRaisesRegex(ValueError, "event pair"):
            rl._validate(inventory(), [records[0], records[0]])
        inv = inventory()
        inv.blocked.add(rl.key(row))
        with self.assertRaisesRegex(ValueError, "held-out"):
            rl._validate(inv, records)
        inv = inventory()
        inv.reserved_events.add(rl.dc.event_parts(proof["events"][0]))
        with self.assertRaisesRegex(ValueError, "refusal SFT"):
            rl._validate(inv, records)

    def test_reverse_and_invalid_kg_occurrences_break_uniqueness(self):
        event = ("A", "led", "B", "2001-01-01", "2002-01-01")
        with TemporaryDirectory() as d:
            kg = Path(d) / "graph.csv"
            content = "id,subject,predicate,object,start_time,end_time\n1," + ",".join(event) + "\n"
            with patch.object(rl.dc, "KG", kg):
                kg.write_text(content)
                self.assertEqual(rl._unique_pairs([event])[event]["row"], 1)
                kg.write_text(content + "2,B,other,A,bad,date\n")
                self.assertFalse(rl._unique_pairs([event]))

    def test_atomic_build_verify_and_tamper_detection(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            folder = root / "rl_refusal"
            kg = root / "fixture.csv"
            kg.write_text("dummy")
            with patch.object(rl.dc, "KG", kg), patch.object(rl, "_base", return_value={}), \
                    patch.object(rl, "_inventory", side_effect=lambda *_: inventory()):
                report = rl.build(root, folder)
                self.assertEqual(rl.verify(root, folder), report)
                self.assertEqual(rl.audit(root, folder), report)
                rows = list(load_questions(folder / "cron.jsonl", split="train"))
                self.assertEqual(len(rows), 160)
                self.assertTrue(all(q.answers == ["No Answer"] and q.difficulty == "hard" for q in rows))
                with self.assertRaisesRegex(ValueError, "unused"):
                    rl.build(root, folder)
                (folder / "proofs.jsonl").write_text("{}\n")
                with self.assertRaisesRegex(ValueError, "Unverified"):
                    rl.verify(root, folder)
