"""Fail-closed audit of physical QA records, independent of manifest split flags.

--build derives a new immutable selection. The original tables are never edited.
Without --build every row is read back and checked against the actual official files.
--final additionally verifies the exported student dialogues and their membership.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from collections import Counter
from pathlib import Path

from .bi_layer_env import DEFAULT_MAX_TURNS
from .clean_splits import (DATA, FIELDS, OUT, TASKS, absent, bucket, check, conflicts, fingerprint,
                           jsonlines, key, label, public, read, uid, write)
from .datasets import RUNS

STAGE = Path(os.environ.get("BILAYER_STAGE_DIR", RUNS / "stage1")).expanduser().resolve()
PARTS = ("sft", "rl_s1", "rl_s2")
GRPO_PLAN = "strict/grpo_plan.json"
TRAIN_FILES = {"cron": "TimelineKGQA/unified_kg_cron_questions_train.json",
               "multitq": "MultiTQ/train_MULTITQ.json"}
SOURCES = {"cron": {"val": "TimelineKGQA/unified_kg_cron_questions_all.json",
                    "test": "TimelineKGQA/test_cron_questions.json"},
           "multitq": {"val": "MultiTQ/dev.json", "test": "MultiTQ/test.json"}}


def save_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def digest(record):
    return hashlib.sha256(json.dumps(record, ensure_ascii=False, sort_keys=True,
                                      separators=(",", ":")).encode()).hexdigest()


def source_ref(source, index, record):
    return {"file": source, "row": index, "id": uid(record), "sha256": digest(record)}


def origin(name, part):
    folder = "clean_balanced" if part == "sft" else "strict"
    return OUT / folder / f"{name}.{part}.jsonl"


def index_records(records, expect_split):
    table = {}
    for pos, row in enumerate(records, 1):
        check(row.get("split", expect_split) == expect_split, "Unexpected physical split")
        k = uid(row)
        check(k not in table and k != "None", f"Duplicate/missing physical ID {k}")
        table[k] = pos, row
    return table


def selected(name, part, table, exclusions):
    """Project directly from the dedicated training file. Reject unexpected mismatches."""
    seen = set()
    for candidate in jsonlines(origin(name, part)):
        check(candidate.get("split") == "train" and not candidate.get("resampled"), "Invalid candidate")
        is_sft = part == "sft"
        ids = candidate["source_ids"] if is_sft else [uid(candidate)]
        fields = set(FIELDS[name]) - ({"id"} if is_sft and name == "cron" else set())
        match = next((table[i] for i in ids if i in table and
                      all(table[i][1][k] == candidate[k] for k in fields)), None)
        if match is None:
            check(name == "cron" and absent(candidate) and not any(i in table for i in ids),
                  f"{name}/{part} unknown origin or nonmatching fields {ids}")
            exclusions.append({"dataset": name, "part": part, "id": uid(candidate),
                               "source_ids": ids, "bucket": bucket(candidate),
                               "reason": "not_in_physical_train", "no_answer": True})
            continue
        pos, raw = match
        record = public(name, raw)
        check(label(raw) and key(raw) and key(raw) not in seen, f"Empty/duplicate {name}/{part} row")
        seen.add(key(raw))
        record["source"] = source_ref(TRAIN_FILES[name], pos, raw)
        if is_sft:
            if name == "cron":
                record["id"] = candidate["id"]  # stable cache key, physical ID is in source
            record.update(sft_key=candidate["sft_key"], scorable=True, in_test=False,
                          in_validation=False, source_ids=[uid(raw)], source_file=TRAIN_FILES[name])
        yield record


def build(root):
    dest = root / "strict"
    dest.mkdir(parents=True, exist_ok=True)
    exclusions = []
    for name in TASKS:
        table = index_records(read(DATA / TRAIN_FILES[name]), "train")
        for part in PARTS:
            path = dest / f"{name}.{part}.jsonl"
            write(path, selected(name, part, table, exclusions))
            if part == "sft":
                info = read(origin(name, part).with_name(f"{name}.audit.json"))
                check(info["manifest_sha256"] == fingerprint(origin(name, part)), "Changed source manifest")
                data = list(jsonlines(path))
                check(set(info["dry_run_keys"]) <= {r["sft_key"] for r in data}, "Preview not in train")
                save_json(dest / f"{name}.audit.json", {
                    "dataset": name, "variant": "strict", "manifest_sha256": fingerprint(path),
                    "rows": len(data), "by_type": Counter(map(bucket, data)),
                    "dry_run_keys": info["dry_run_keys"], "physical_source": TRAIN_FILES[name]})
        del table
    write(root / "excluded_nonphysical.jsonl", exclusions)
    dev = list(jsonlines(OUT / "dev600.jsonl"))
    for name in TASKS:
        file = SOURCES[name]["val"]
        val = {uid(r): (pos, r) for pos, r in enumerate(read(DATA / file), 1)
               if name == "multitq" or r["split"] == "validation"}
        for r in dev:
            if r["dataset"] == name:
                pos, raw = val[uid(r)]
                r["source"] = source_ref(file, pos, raw)
        write(root / f"{name}.dev.jsonl", (r for r in dev if r["dataset"] == name))
    write(root / "dev600.jsonl", dev)


def locked_files(root):
    return [root / "strict" / f"{n}.{t}.jsonl" for n in TASKS for t in PARTS] + [
        root / "dev600.jsonl", root / "cron.dev.jsonl", root / "multitq.dev.jsonl",
        root / "excluded_nonphysical.jsonl"]


def reverse_plan(hard, easy):
    from .train_grpo import reverse_capacity, stage_counts
    steps = reverse_capacity(hard, easy)
    first, second, simple = stage_counts(steps)
    return {"unique": hard + easy, "hard": hard, "easy": easy, "steps": steps,
            "stage1_hard": first, "stage2_hard": second, "stage2_easy": simple,
            "group_size": 8, "rollouts": steps * 8, "unused": hard + easy - steps}


def expand_grpo(source, root):
    """Create an independent full-pool release from an audited mixed SFT release."""
    source, root = source.resolve(), root.resolve()
    check(not root.exists(), "Choose a new directory for expanded GRPO")
    prior = verify_lock(source, source / "with_no_answer/sft.standard.jsonl", final=True)
    check(prior["default_sft"] == "with_no_answer" and GRPO_PLAN not in prior["files"],
          "Expected an aligned release with independently audited refusal parents")
    changed = {f"strict/cron.rl_s{n}.jsonl" for n in (1, 2)}
    root.mkdir(parents=True, mode=0o700)
    for name, expected in prior["files"].items():
        check(not Path(name).is_absolute() and ".." not in Path(name).parts, "Invalid source path")
        check(fingerprint(source / name) == expected, f"Changed source {name}")
        if name not in changed:
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / name, root / name)
    for filename, meta in prior["physical_files"].items():
        check(fingerprint(DATA / filename) == meta["sha256"], "Physical corpus changed")

    file = TRAIN_FILES["cron"]
    table = index_records(read(DATA / file), "train")
    ambiguous = conflicts(r for _, r in table.values())
    held_text, held_ids, sft_text, sft_ids = set(), set(), set(), set()
    for dataset in TASKS:
        for part, filename in SOURCES[dataset].items():
            for row in read(DATA / filename):
                if dataset == "cron" and part == "val" and row["split"] != "validation":
                    continue
                held_text.add(key(row))
                if dataset == "cron":
                    held_ids.add(uid(row))
        for row in jsonlines(root / "strict" / f"{dataset}.sft.jsonl"):
            sft_text.add(key(row))
            if dataset == "cron":
                sft_ids.add(row["source"]["id"])
    # Reserve all proposed refusal parents, also those of non-retained candidates.
    parents = set()
    for row in jsonlines(root / "derived/cron.sft.jsonl"):
        sft_text.add(key(row))
        parents.update(p["id"] for p in row["source"]["parents"])
    parent_text = {key(table[i][1]) for i in parents}
    aligned = {uid(r) for name in changed for r in jsonlines(source / name)}
    seen, selected, excluded = set(), {}, Counter()
    # Prefer each previously audited ID when identical questions have several IDs.
    for i in sorted(table, key=lambda i: i not in aligned):
        pos, raw = table[i]
        text = key(raw)
        if not text or not label(raw):
            reason = "empty"
        elif i in held_ids or text in held_text:
            reason = "val_or_test"
        elif text in ambiguous:
            reason = "conflicting_answers"
        elif i in sft_ids or text in sft_text:
            reason = "sft"
        elif i in parents or text in parent_text:
            reason = "refusal_parents"
        elif text in seen:
            reason = "duplicate"
        else:
            check(raw["question_level"] in ("simple", "medium", "complex"), "Unknown CRON level")
            selected[i] = dict(public("cron", raw), source=source_ref(file, pos, raw))
            seen.add(text)
            continue
        excluded[reason] += 1
    check(aligned <= selected.keys(), "An aligned RL question was lost")
    rows = list(selected.values())
    hard = [r for r in rows if r["question_level"] != "simple"]
    write(root / "strict/cron.rl_s1.jsonl", hard)
    write(root / "strict/cron.rl_s2.jsonl", rows)
    mt_hard = prior["counts"]["multitq.rl_s1.jsonl"]["rows"]
    mt_all = prior["counts"]["multitq.rl_s2.jsonl"]["rows"]
    plan = {"curriculum": "reverse", "seed": 42, "max_turns": DEFAULT_MAX_TURNS,
            "datasets": {"multitq": reverse_plan(mt_hard, mt_all - mt_hard),
                         "cron": reverse_plan(len(hard), len(rows) - len(hard))},
            "cron_selection": {"physical_rows": len(table), "excluded_rows": excluded,
                               "reserved_parent_ids": len(parents), "aligned_retained": len(aligned),
                               "added": len(rows) - len(aligned), "by_type": Counter(map(bucket, rows)),
                               "original_sha256": {p: prior["files"][p] for p in sorted(changed)}}}
    save_json(root / GRPO_PLAN, plan)
    print(json.dumps(plan), flush=True)
    # Re-establish the manifest lock before independently rechecking all KG proofs.
    audit(root)
    report = audit(root, final=True, include_derived=True)
    check(all(report["files"][p] == h for p, h in prior["files"].items() if p not in changed),
          "An unrelated file changed during RL expansion")
    return report


def physical_check(name, row, source, table, split, sft=False):
    """Do not accept a matching ID alone. Reconstruct the complete projection and original digest."""
    ref = row["source"]
    pos, raw = table[ref["id"]]
    check(ref == source_ref(source, pos, raw), f"Wrong file, index, ID or SHA256 for {name} {uid(row)}")
    expected = public(name, raw, split)
    if sft and name == "cron":
        expected["id"] = row["sft_key"]
    check(all(row[k] == v for k, v in expected.items()) and not row.get("resampled"),
          f"Invalid official fields {name} {uid(row)}")
    check(label(raw) and key(raw), "Unscorable record")
    if sft:
        check(row["source_ids"] == [uid(raw)] and row["source_file"] == source and
              row["scorable"] and not row["in_test"] and not row["in_validation"], "Inconsistent SFT source")
    return key(raw), (name, uid(raw))


def overlaps(sets):
    names = [("sft", "val"), ("sft", "test"), ("grpo", "val"), ("grpo", "test"),
             ("sft", "grpo"), ("dev600", "test")]
    counts = {f"{a}_intersect_{b}": len(sets[a] & sets[b]) for a, b in names}
    check(not any(counts.values()), f"Leakage found: {counts}")
    return counts


def audit(root=STAGE, final=False, *, persist=True, include_derived=False):
    check(not include_derived or final, "Derived training requires a final official export")
    report = {"status": "pending", "scope": "final" if final else "manifests",
              "strict_only": not include_derived, "strict_official_manifests": True,
              "physical_files": {}, "files": {}, "counts": {}, "cross_stage_shared": {}}
    report_path = root / "zero_leakage_audit.json"
    plan = read(root / GRPO_PLAN) if (root / GRPO_PLAN).is_file() else None
    if plan is not None:
        check(plan["curriculum"] == "reverse" and set(plan["datasets"]) == set(TASKS)
              and plan["seed"] == 42 and plan["max_turns"] in (10, DEFAULT_MAX_TURNS), "Invalid expanded GRPO plan")
    texts, ids = ({s: set() for s in ("sft", "grpo", "val", "test", "dev600")} for _ in range(2))
    manifest = {}
    dev = list(jsonlines(root / "dev600.jsonl"))
    check(len(dev) == 600, "Dev600 cardinality changed")
    for name in TASKS:
        for file in (TRAIN_FILES[name], *SOURCES[name].values()):
            path = DATA / file
            report["physical_files"][file] = {"sha256": fingerprint(path)}
        stage_ids = []
        stage2_hard, stage2_types = set(), Counter()
        table = index_records(read(DATA / TRAIN_FILES[name]), "train")
        report["physical_files"][TRAIN_FILES[name]]["rows"] = len(table)
        for part in PARTS:
            is_sft = part == "sft"
            group = "sft" if is_sft else "grpo"
            path = root / "strict" / f"{name}.{part}.jsonl"
            local, source_ids = set(), set()
            n_absent = 0
            for row in jsonlines(path):
                text, k = physical_check(name, row, TRAIN_FILES[name], table, "train", is_sft)
                check(text not in local and k not in source_ids, f"Duplicate in {path.name}")
                source_ids.add(k)
                local.add(text)
                if plan is not None and part == "rl_s2":
                    if row.get("qlabel", row.get("question_level")).casefold() not in ("single", "simple"):
                        stage2_hard.add(k)
                    if name == "cron":
                        stage2_types[bucket(row)] += 1
                n_absent += absent(row)
                if is_sft:
                    check((name, uid(row)) not in manifest, "Duplicate SFT key")
                    manifest[name, uid(row)] = row
            check(local, "Empty strict file")
            if not is_sft:
                stage_ids.append(source_ids)
            report["counts"][path.name] = {"rows": len(local), "physical_train": len(local),
                                           "duplicates": 0, "no_answer": n_absent}
            texts[group].update(local)
            ids[group].update(source_ids)
        if plan is not None:
            check(stage_ids[0] == stage2_hard, "S1 must contain exactly the S2 hard questions")
            hard, total = len(stage2_hard), len(stage_ids[1])
            check(plan["datasets"][name] == reverse_plan(hard, total - hard),
                  f"Invalid no-replacement budget for {name}")
            if name == "cron":
                stats = plan["cron_selection"]
                check(stats["physical_rows"] == len(table) == total + sum(stats["excluded_rows"].values())
                      and stats["by_type"] == stage2_types
                      and stats["aligned_retained"] + stats["added"] == total, "Invalid CRON census")
        del table, stage2_hard
        report["cross_stage_shared"][name] = len(stage_ids[0] & stage_ids[1])
        del stage_ids
        val_file = SOURCES[name]["val"]
        raw = read(DATA / val_file)
        test = read(DATA / SOURCES[name]["test"])
        if name == "cron":
            check({uid(x): key(x) for x in raw if x["split"] == "test"} ==
                  {uid(x): key(x) for x in test}, "CRON test coverage changed")
        val = {uid(r): (pos, r) for pos, r in enumerate(raw, 1)
               if name == "multitq" or r["split"] == "validation"}
        for role, rows in (("val", [x[1] for x in val.values()]), ("test", test)):
            texts[role].update(map(key, rows))
            ids[role].update((name, uid(r)) for r in rows)
        subset = [r for r in dev if r["dataset"] == name]
        check(len(subset) == 300 and subset == list(jsonlines(root / f"{name}.dev.jsonl")), "Dev mismatch")
        for row in subset:
            check(row["source_split"] == ("validation" if name == "cron" else "dev"), "Invalid dev source")
            text, k = physical_check(name, row, val_file, val, "dev")
            check(text not in texts["dev600"] and k not in ids["dev600"], "Duplicate in dev")
            texts["dev600"].add(text)
            ids["dev600"].add(k)
        del val, raw, test
    report["counts"]["dev600"] = {"rows": 600, "physical_validation": 600, "training": 0}
    report["normalized_question_overlap"] = overlaps(texts)
    report["source_id_overlap"] = overlaps(ids)
    report["grpo_union"] = len(texts["grpo"])
    report["excluded"] = Counter(r["part"] for r in jsonlines(root / "excluded_nonphysical.jsonl"))
    paths = locked_files(root)
    if plan is not None:
        check(report["grpo_union"] == sum(v["unique"] for v in plan["datasets"].values()),
              "Expanded pools contain duplicate questions")
        paths.append(root / GRPO_PLAN)
    if final:
        from .export_sft import audit_export
        for name in TASKS:
            info_path = root / "strict" / f"{name}.audit.json"
            info = read(info_path)
            rows = [r for (dataset, _), r in manifest.items() if dataset == name]
            check(info["dataset"] == name and info["variant"] == "strict" and
                  info["physical_source"] == TRAIN_FILES[name] and info["rows"] == len(rows) and
                  info["manifest_sha256"] == fingerprint(root / "strict" / f"{name}.sft.jsonl") and
                  info["by_type"] == Counter(map(bucket, rows)), "Inconsistent strict manifest audit")
            if "extension" in info:
                ext = info["extension"]
                suffix = rows[ext["prior_rows"]:]
                check(len(suffix) == ext["added"] and ext["by_type"] == Counter(map(bucket, suffix))
                      and [r["source"]["id"] for r in suffix] == ext["source_ids"],
                      "Unexpected incremental SFT questions")
            paths.append(info_path)
        paths.extend(audit_export(root, manifest, report, texts, ids))
        report["final_question_overlap"] = overlaps(texts)
        report["final_source_id_overlap"] = overlaps(ids)
        report["default_sft"] = "strict"
        if include_derived:
            from .derived_cron import audit_supplement, MIXED
            paths.extend(audit_supplement(root, report, texts, ids))
            report["combined_question_overlap"] = overlaps(texts)
            report["combined_source_id_overlap"] = overlaps(ids)
            report["default_sft"] = MIXED
    report["files"] = {str(p.relative_to(root)): fingerprint(p) for p in paths}
    report["status"] = "passed"
    if persist:
        save_json(report_path, report)
    else:
        # Physical mount paths may differ after migration. Everything else must match.
        frozen = read(report_path)
        for key_ in ("status", "scope", "files", "counts", "normalized_question_overlap",
                     "strict_only", "strict_official_manifests", "default_sft", "combined_sft",
                     "combined_question_overlap", "combined_source_id_overlap", "derived_sft",
                     "source_id_overlap", "cross_stage_shared", "final_sft",
                     "final_question_overlap", "final_source_id_overlap", "grpo_union", "excluded"):
            check(frozen.get(key_) == report.get(key_), f"Audit changed at {key_}")
        for name, info in report["physical_files"].items():
            check(frozen["physical_files"][name]["sha256"] == info["sha256"],
                  f"Physical file changed after transfer: {name}")
    return report


def verify_lock(root, path, *, final=False):
    """Check the exact audited file at consumption, including on the target machine."""
    root = Path(root).resolve()
    path = Path(path).resolve()
    relative = str(path.relative_to(root))
    report = read(root / "zero_leakage_audit.json")
    combined = (report.get("strict_official_manifests") is True and
                report.get("default_sft") == "with_no_answer" and report.get("scope") == "final" and
                report.get("combined_sft", {}).get("derived_train", 0) > 0)
    check(report.get("status") == "passed" and (report.get("strict_only") is True or combined),
          "No successful strict audit")
    check(not final or report.get("scope") == "final", "Final audit is required")
    check(relative in report["files"] and fingerprint(path) == report["files"][relative],
          f"File is not in the audited selection or changed: {relative}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=STAGE)
    parser.add_argument("--verify-only", action="store_true", help="Recheck the existing audit without writing")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--expand-grpo-from", type=Path,
                      help="Build independent strict pools from an audited mixed release into a new --root")
    mode.add_argument("--final", action="store_true")
    args = parser.parse_args()
    if (args.build or args.expand_grpo_from) and args.verify_only:
        parser.error("Cannot build a read-only audit")
    root = args.root
    if args.expand_grpo_from:
        report = expand_grpo(args.expand_grpo_from, root)
        print(json.dumps({k: report[k] for k in ("status", "scope", "grpo_union",
                                               "combined_question_overlap", "combined_source_id_overlap")}))
        return
    root.mkdir(exist_ok=True, parents=True)
    path = root / "zero_leakage_audit.json"
    try:
        if args.build:
            if any(p.exists() for p in locked_files(root)):
                raise ValueError("Existing selection is locked. Use audit without --build.")
            build(root)
        final = args.final or (path.exists() and read(path).get("scope") == "final")
        combined = final and path.exists() and read(path).get("default_sft") == "with_no_answer"
        report = audit(root, final, persist=not args.verify_only, include_derived=combined)
    except Exception as exc:
        if not args.verify_only and not (args.build and path.exists()):
            save_json(path, {"status": "failed", "error": str(exc)})
        raise
    print(json.dumps({k: report[k] for k in ("status", "scope", "counts", "normalized_question_overlap",
                                            "source_id_overlap", "cross_stage_shared", "excluded")}))


if __name__ == "__main__":
    main()
