"""Independent CRON training negatives with physical parents and full-KG witnesses.

Only a strict RL question can donate an occurrence. The scheduler reserves the
parent IDs, so neither their original questions nor the SFT supplement are sampled
as these negatives. No language model or validation/test labels are used.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

from . import derived_cron as dc
from .clean_splits import DATA, TASKS, check, fingerprint, jsonlines, key, read, uid, write
from .zero_leakage_audit import (
    SOURCES, STAGE, digest, index_records, overlaps, physical_check, save_json, verify_lock,
)

SEED = 20261221
PREFIX = "cron_rl_na_"
PER_BUCKET = 40
BY_TYPE = {f"{level}/{op}": PER_BUCKET for level in dc.LEVELS for op in dc.OPS}
COUNT = sum(BY_TYPE.values())
MAX_USES = 3  # An individual occurrence may recur. An event pair may never recur.
PARENTS = sum(dc.LEVELS.values()) * PER_BUCKET * len(dc.OPS)
FILES = ("cron.jsonl", "proofs.jsonl")
INPUTS = ("dev600.jsonl", "derived/cron.sft.jsonl", "derived/cron.proofs.jsonl", "derived/derived_audit.json",
          *(f"strict/{name}.{part}.jsonl" for name in TASKS for part in ("sft", "rl_s1", "rl_s2")))


@dataclass
class Inventory:
    donors: dict
    forbidden_pairs: set
    blocked: set
    texts: dict
    ids: dict
    held_events: set
    reserved_events: set


def _base(root):
    """Portable fingerprints exclude host-specific resolved paths."""
    report = verify_lock(root, root / "strict/cron.rl_s1.jsonl", final=True)
    check(report.get("default_sft") == dc.MIXED, "Expected the independently audited SFT supplement")
    return {"files": {k: report["files"][k] for k in INPUTS},
            "physical": {k: row["sha256"] for k, row in report["physical_files"].items()}}


def _unique_pairs(events):
    # Count every matching CSV row in both directions, even if a date is invalid.
    pairs = {dc.pair(e): [] for e in events}
    with dc.KG.open(encoding="utf-8-sig", newline="") as stream:
        for i, row in enumerate(csv.DictReader(stream), 1):
            e = tuple(row[k] for k in ("subject", "predicate", "object", "start_time", "end_time"))
            bucket = pairs.get(dc.pair(e))
            if bucket is not None:
                bucket.append((e, {"id": row["id"], "row": i, "sha256": digest(row)}))
    return {group[0][0]: group[0][1] for group in pairs.values() if len(group) == 1}


def _inventory(root, base):
    for file, sha in base["files"].items():
        check(fingerprint(root / file) == sha, f"Changed source manifest {file}")
    for file, sha in base["physical"].items():
        check(fingerprint(DATA / file) == sha, f"Changed physical source {file}")
    check(fingerprint(dc.KG) == read(root / "derived/derived_audit.json")["kg_sha256"],
          "CRON KG differs from the SFT audit")
    table = index_records(read(DATA / dc.PHYSICAL), "train")
    texts, ids = ({k: set() for k in ("sft", "grpo", "val", "test", "dev600")} for _ in range(2))
    pairs, held_events, official, held_text = set(), set(), set(), set()
    for name in TASKS:
        for part, file in SOURCES[name].items():
            for row in read(DATA / file):
                if name == "cron":
                    events = [dc.event_parts(v) for v in row["events"]]
                    pairs.update(combinations(sorted(events), 2))
                    official.add(key(row))
                    if row.get("paraphrased_question"):
                        official.add(key({"question": row["paraphrased_question"]}))
                    if part == "val" and row["split"] != "validation":
                        continue
                    held_events.update(events)
                    if row.get("paraphrased_question"):
                        held_text.add(key({"question": row["paraphrased_question"]}))
                texts[part].add(key(row))
                ids[part].add((name, uid(row)))
        for part in ("sft", "rl_s1", "rl_s2"):
            role = "sft" if part == "sft" else "grpo"
            for row in jsonlines(root / "strict" / f"{name}.{part}.jsonl"):
                texts[role].add(key(row))
                ids[role].add((name, row["source"]["id"]))
    for row in jsonlines(root / "dev600.jsonl"):
        texts["dev600"].add(key(row))
        ids["dev600"].add((row["dataset"], row["source"]["id"]))

    # Reserve all 72 original SFT proposals, even ones not in the final export.
    reserved = {dc.event_parts(e) for p in jsonlines(root / "derived/cron.proofs.jsonl")
                for e in p["events"]}
    for row in jsonlines(root / "derived/cron.sft.jsonl"):
        texts["sft"].add(key(row))
        ids["sft"].add(("cron", uid(row)))
        for parent in row["source"]["parents"]:
            texts["sft"].add(key(table[parent["id"]][1]))
            ids["sft"].add(("cron", parent["id"]))
    overlaps(texts)
    overlaps(ids)
    blocked = official.union(*texts.values())
    candidates = defaultdict(list)
    for row in jsonlines(root / "strict/cron.rl_s1.jsonl"):
        norm, (_, ident) = physical_check("cron", row, dc.PHYSICAL, table, "train")
        raw = table[ident][1]
        events = set(map(dc.event_parts, raw["events"]))
        # Keep the scarce answerable interval questions available for training.
        if (not events.isdisjoint(reserved) or raw["answer_type"] == "relation_union_or_intersection"
                or norm in held_text or raw["question_level"] not in dc.LEVELS):
            continue
        for e in sorted(events):
            if dc._valid(e):
                candidates[e].append((row["source"], norm))
    unique = _unique_pairs(candidates)
    donors = {e: [(e, ref, norm, unique[e]) for ref, norm in refs]
              for e, refs in candidates.items() if e in unique}
    return Inventory(donors, pairs, blocked, texts, ids, held_events, reserved)


def _choice(pool, prior, blocked, level, op):
    """For three events make the first two overlap, then add a strict gap."""
    for a in pool:
        for b in pool:
            if not dc._compatible([a, b], prior):
                continue
            starts, ends = zip(dc.span(a), dc.span(b))
            if level == "medium":
                if (max(starts) - min(ends)).days > 1 and key({"question": dc.wording([a, b], op)}) not in blocked:
                    return [a, b]
            elif max(starts) < min(ends):
                for c in pool:
                    start, end = dc.span(c)
                    if max((start - max(ends)).days, (min(starts) - end).days) <= 1:
                        continue
                    group = [a, b, c]
                    if dc._compatible(group, prior) and key({"question": dc.wording(group, op)}) not in blocked:
                        return group
    raise ValueError(f"Insufficient disjoint CRON events for {level}/{op}")


def _row(parents, op):
    row, proof = dc._row(parents, op)
    row.pop("sft_key")
    row["id"] = proof["id"] = PREFIX + digest(row["question"])[:20]
    row["source"]["proof_sha256"] = digest(proof)
    return row, proof


def _select(inv):
    rng = random.Random(SEED)
    donors = {e: list(items) for e, items in inv.donors.items()}
    for items in donors.values():
        rng.shuffle(items)
    usage, used, prior, selected = Counter(), set(), set(inv.forbidden_pairs), []
    for level in ("complex", "medium"):
        for _ in range(PER_BUCKET):
            for op in dc.OPS:
                available = {e: next((p for p in rows if p[1]["id"] not in used), None)
                             for e, rows in donors.items() if usage[e] < MAX_USES}
                pool = sorted(e for e, item in available.items() if item)
                rng.shuffle(pool)
                pool.sort(key=lambda e: usage[e])
                group = _choice(pool, prior, inv.blocked, level, op)
                parents = [available[e] for e in group]
                selected.append(_row(parents, op))
                used.update(p[1]["id"] for p in parents)
                prior.update(combinations(sorted(group), 2))
                usage.update(group)
    rng.shuffle(selected)
    return selected


def _validate(inv, records):
    """Reconstruct each parent and KG witness, then check interval connectivity independently."""
    parent_ids, parent_texts, pair_set, questions = set(), set(), set(), set()
    counts, usage = Counter(), Counter()
    for row, proof in records:
        group = [dc.event_parts(e) for e in proof["events"]]
        op, level = row["temporal_relation"], row["question_level"]
        refs = row["source"]["parents"]
        check(op in dc.OPS and len(group) == len(refs) == dc.LEVELS[level], "Wrong arity or operator")
        check(dc._compatible(group, inv.forbidden_pairs) and dc._compatible(group, pair_set),
              "Repeated event pair or shared endpoint")
        pair_set.update(combinations(sorted(group), 2))
        check(key(row) not in inv.blocked and key(row) not in questions
              and ("cron", uid(row)) not in inv.ids["grpo"], "Duplicate or held-out question")
        questions.add(key(row))
        parents = []
        for e, ref in zip(group, refs, strict=True):
            item = next((p for p in inv.donors.get(e, ()) if p[1] == ref), None)
            check(item is not None, "Missing physical parent or nonunique KG match")
            check(ref["id"] not in parent_ids and item[2] not in parent_texts, "Repeated parent")
            parent_ids.add(ref["id"])
            parent_texts.add(item[2])
            parents.append(item)
        check((row, proof) == _row(parents, op), "Question or proof differs from physical KG evidence")
        intervals = sorted(map(dc.span, group))
        right = intervals[0][1]
        gaps = 0
        for start, end in intervals[1:]:
            gaps += int((start - right).days > 1)
            right = max(right, end)
        check(gaps == 1 and max(a for a, _ in intervals) > min(b for _, b in intervals),
              "No independently established empty intersection and disconnected union")
        counts[f"{level}/{op}"] += 1
        usage.update(group)
        inv.texts["grpo"].add(key(row))
        inv.ids["grpo"].add(("cron", uid(row)))
    check(counts == BY_TYPE and len(parent_ids) == PARENTS and max(usage.values()) <= MAX_USES,
          "Invalid refusal bucket distribution or event reuse")
    check(inv.reserved_events.isdisjoint(usage), "Shared event with the refusal SFT proposals")
    return {"status": "passed", "dataset": "cron", "source_type": "derived_train", "seed": SEED,
            "rows": len(records), "by_type": dict(counts), "physical_parents": len(parent_ids),
            "physical_source": dc.PHYSICAL, "distinct_events": len(usage), "max_event_uses": max(usage.values()),
            "shared_single_events_with_val_or_test": len(inv.held_events.intersection(usage)),
            "unique_event_pairs": len(pair_set), "full_kg_proofs": len(records),
            "derived_sft_event_overlap": len(inv.reserved_events.intersection(usage)),
            "official_event_pair_overlap": len(pair_set.intersection(inv.forbidden_pairs)),
            "normalized_question_overlap": overlaps(inv.texts), "source_id_overlap": overlaps(inv.ids)}


def _hashes(folder):
    return {name: fingerprint(folder / name) for name in FILES}


def verify(root, folder):
    """Check the small supplementary files and the original training lock at consumption."""
    root, folder = Path(root), Path(folder)
    report = read(folder / "audit.json")
    check(report["status"] == "passed" and report["dataset"] == "cron" and report["seed"] == SEED
          and report["rows"] == report["full_kg_proofs"] == COUNT and report["by_type"] == BY_TYPE
          and report["kg_sha256"] == fingerprint(dc.KG)
          and report["official_event_pair_overlap"] == report["derived_sft_event_overlap"] == 0
          and not any(report["normalized_question_overlap"].values())
          and not any(report["source_id_overlap"].values())
          and report["physical_parents"] == PARENTS and report["files"] == _hashes(folder)
          and report["base"] == _base(root), "Unverified or changed CRON RL supplement")
    return report


def audit(root, folder):
    """Replay against the physical train file and KG without writing to the release."""
    root, folder = Path(root), Path(folder)
    report = verify(root, folder)
    inv = _inventory(root, report["base"])
    records = list(zip(*(jsonlines(folder / name) for name in FILES), strict=True))
    expected = _validate(inv, records)
    expected.update(base=report["base"], kg_sha256=fingerprint(dc.KG), files=_hashes(folder))
    check(expected == report and records == _select(inv), "Independent refusal audit changed")
    return report


def build(root, folder):
    """Build a new private supplement atomically, leaving all original manifests untouched."""
    root, folder = Path(root), Path(folder)
    check(not folder.exists(), "Choose an unused RL refusal directory")
    base = _base(root)
    inv = _inventory(root, base)
    records = _select(inv)
    report = _validate(inv, records)
    folder.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent, prefix=".refusal-") as temp:
        stage = Path(temp)
        for file, rows in zip(FILES, zip(*records, strict=True), strict=True):
            write(stage / file, rows)
            (stage / file).chmod(0o600)
        report.update(base=base, kg_sha256=fingerprint(dc.KG), files=_hashes(stage))
        save_json(stage / "audit.json", report)
        (stage / "audit.json").chmod(0o600)
        stage.rename(folder)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=STAGE)
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    result = (build if args.build else audit)(args.root, args.folder or args.root / "rl_refusal")
    print(json.dumps({k: v for k, v in result.items() if k not in ("base", "files")}))


if __name__ == "__main__":
    main()
