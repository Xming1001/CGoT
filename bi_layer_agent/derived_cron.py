"""CRON refusal supplement derived strictly from answerable physical train rows.

The official question manifests remain separate. Held-out sets are used only
for exclusion. No API call is made by this module.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict
from datetime import date
from itertools import combinations
from pathlib import Path

from .clean_splits import DATA, absent, check, fingerprint, jsonlines, key, read, uid, write
from .datasets import paths
from .zero_leakage_audit import STAGE, SOURCES, TRAIN_FILES, digest, save_json, source_ref, verify_lock

SEED = 20261216
PER_BUCKET = 18
OPS = ("intersection", "union")
LEVELS = {"medium": 2, "complex": 3}
PREFIX = "cron_na_derived_"
DERIVED = "derived"
MIXED = "with_no_answer"
PHYSICAL = TRAIN_FILES["cron"]
KG = paths("cron", "train")[0]


def event_parts(event):
    return tuple(event.split("|"))


def pair(e):
    return tuple(sorted((e[0], e[2])))


def span(e):
    return date.fromisoformat(e[3]), date.fromisoformat(e[4])


def wording(events, op):
    joiner = ", at the same time, " if op == "intersection" else " or "
    return "From when to when, " + joiner.join(" ".join(e[:3]) for e in events) + "?"


def bound_events(graph):
    """Read actual terminal bindings without any access to reference labels."""
    events = []
    for edge in graph.edges.values():
        if edge.status == "PRUNED":
            continue
        if edge.status != "BOUND" or len(edge.bindings) != 1:
            return []
        b = edge.bindings[0]
        if len(b.spans) != 1:
            return []
        s = b.spans[0]
        events.append((b.subj, b.rel, b.obj, s.raw_ts, s.raw_te))
    return events


def matches_visible_events(qa, graph):
    if graph is None:
        return False
    events = bound_events(graph)
    if len(events) != LEVELS[qa.level]:
        return False
    # The teacher can choose any edge order, but must bind the requested facts.
    events.sort(key=lambda e: qa.question.find(" ".join(e[:3])))
    return wording(events, qa.kind) == qa.question


def _valid(e):
    if len(e) != 5 or e[0] == e[2]:
        return False
    for name in e[:3]:
        if not name or name.strip() != name or re.search(r"[,<>?|\n\r]|\sor\s", name) or len(name) > 72:
            return False
    try:
        left, right = span(e)
    except ValueError:
        return False
    return left < right and [left.isoformat(), right.isoformat()] == list(e[-2:])


def _inventory(root):
    """Only the dedicated train file supplies facts. Build independent exclusion sets."""
    train = read(DATA / PHYSICAL)
    full = read(DATA / SOURCES["cron"]["val"])
    official_test = read(DATA / SOURCES["cron"]["test"])
    check(
        len(train) == len({uid(r) for r in train}) == 19680
        and all(r["split"] == "train" and not absent(r) for r in train),
        "Unexpected physical training set",
    )
    check(
        {uid(r): key(r) for r in full if r["split"] == "test"}
        == {uid(r): key(r) for r in official_test},
        "Official test mismatch",
    )
    official_pairs, held_events, excluded_text, parent_exclusion, used_ids = (
        set(),
        set(),
        set(),
        set(),
        set(),
    )
    for r in full:
        events = [event_parts(e) for e in r["events"]]
        official_pairs.update(tuple(sorted(objs)) for objs in combinations(events, 2))
        for text in (r["question"], r.get("paraphrased_question")):
            if text:
                norm = key({"question": text})
                excluded_text.add(norm)
                if r["split"] != "train":
                    parent_exclusion.add(norm)
        if r["split"] != "train":
            held_events.update(events)
            used_ids.add(uid(r))
    for part in ("sft", "rl_s1", "rl_s2"):
        path = root / "strict" / f"cron.{part}.jsonl"
        verify_lock(root, path)
        for r in jsonlines(path):
            parent_exclusion.add(key(r))
            used_ids.add(r["source"]["id"])
    source = {}
    for index, r in enumerate(train, 1):
        if (
            r["question_level"] != "simple"
            or len(r["events"]) != 1
            or uid(r) in used_ids
            or key(r) in parent_exclusion
        ):
            continue
        e = event_parts(r["events"][0])
        if _valid(e):
            source[uid(r)] = (e, source_ref(PHYSICAL, index, r), key(r))
    # Scan the raw KG, including reverse directions and every occurrence.
    pair_facts = {pair(e): [] for e, _, _ in source.values()}
    with KG.open(encoding="utf-8-sig", newline="") as f:
        for rownum, row in enumerate(csv.DictReader(f), 1):
            e = (row["subject"], row["predicate"], row["object"], row["start_time"], row["end_time"])
            p = pair(e)
            if p in pair_facts:
                pair_facts[p].append((e, {"id": row["id"], "row": rownum, "sha256": digest(row)}))
    eligible = {}
    for parent_id, (e, ref, norm) in source.items():
        facts = pair_facts[pair(e)]
        if len(facts) == 1 and facts[0][0] == e:
            eligible[parent_id] = (e, ref, norm, facts[0][1])
    return eligible, excluded_text, official_pairs, held_events


def _compatible(events, prior):
    # Distinct endpoints avoid ambiguous pair probes and any previously asked pair.
    return len({v for e in events for v in (e[0], e[2])}) == 2 * len(events) and not any(
        tuple(sorted(p)) in prior for p in combinations(events, 2)
    )


def _proof(events, op, facts):
    """A strict gap, never a zero-length or adjacent-day boundary, proves refusal."""
    intervals = sorted(span(e) for e in events)
    latest_start = max(x[0] for x in intervals)
    earliest_end = min(x[1] for x in intervals)
    groups = []
    for start, end in intervals:
        if not groups or (start - groups[-1][1]).days > 1:
            groups.append([start, end])
        else:
            groups[-1][1] = max(groups[-1][1], end)
    check(
        op in OPS and len(groups) == 2 and (latest_start - earliest_end).days > 1,
        "No strict separation of bound intervals",
    )
    return {
        "events": ["|".join(e) for e in events],
        "kg_rows": facts,
        "joint_assignments": 1,
        "operation": op,
        "max_start": latest_start.isoformat(),
        "min_end": earliest_end.isoformat(),
        "uncovered_days": (groups[1][0] - groups[0][1]).days - 1,
        "components": [[x.isoformat(), y.isoformat()] for x, y in groups],
        "reason": "empty_intersection" if op == "intersection" else "disconnected_union",
    }


def _row(parents, op):
    events = [x[0] for x in parents]
    question = wording(events, op)
    qid = PREFIX + digest(question)[:20]
    proof = dict(id=qid, **_proof(events, op, [p[3] for p in parents]))
    level = "medium" if len(parents) == 2 else "complex"
    qtype = (
        "timeline_position_retrieval_timeline_position_retrieval"
        if len(parents) == 2
        else "timeline_position_retrieval*3"
    )
    return dict(
        id=qid,
        question=question,
        question_level=level,
        question_type=qtype,
        temporal_relation=op,
        answer_type="relation_union_or_intersection",
        split="train",
        answer="No Answer",
        sft_key=qid,
        scorable=True,
        in_test=False,
        in_validation=False,
        source={
            "type": "derived_train",
            "parents": [x[1] for x in parents],
            "operation": op,
            "proof_sha256": digest(proof),
        },
    ), proof


def _select(eligible, excluded_text, prior):
    rng = random.Random(SEED)
    by_event = defaultdict(list)
    for item in eligible.values():
        by_event[item[0]].append(item)
    pool = [rng.choice(by_event[e]) for e in sorted(by_event)]
    rng.shuffle(pool)
    selected, used_text = [], set()
    # For three events the first two overlap. The third provides the separating
    # gap, so looking at only the first two cannot establish either refusal.
    for level in ("complex", "medium"):
        for _ in range(PER_BUCKET):
            for op in OPS:
                chosen = None
                for first in pool:
                    a, b = span(first[0])
                    head = [first]
                    if level == "complex":
                        second = next(
                            (
                                r
                                for r in pool
                                if r[2] != first[2]
                                and _compatible([first[0], r[0]], prior)
                                and max(a, span(r[0])[0]) < min(b, span(r[0])[1])
                            ),
                            None,
                        )
                        if second is None:
                            continue
                        head.append(second)
                        a, b = min(a, span(second[0])[0]), max(b, span(second[0])[1])
                    for other in pool:
                        start, end = span(other[0])
                        if max((start - b).days, (a - end).days) <= 1:
                            continue
                        group = head + [other]
                        if len({r[2] for r in group}) != len(group):
                            continue
                        events = [p[0] for p in group]
                        if not _compatible(events, prior):
                            continue
                        if key({"question": wording(events, op)}) in excluded_text:
                            continue
                        chosen = group
                        break
                    if chosen:
                        break
                check(chosen is not None, f"No unused candidates for {level}/{op}")
                selected.append(_row(chosen, op))
                used_text.update(x[2] for x in chosen)
                pool = [p for p in pool if p not in chosen and p[2] not in used_text]
    rng.shuffle(selected)
    return selected


def verify_selection(root, *, persist=False):
    """Re-resolve all parent references, physical rows, intervals and exclusion keys."""
    folder = root / DERIVED
    records = list(jsonlines(folder / "cron.sft.jsonl"))
    proofs = list(jsonlines(folder / "cron.proofs.jsonl"))
    meta = read(folder / "cron.audit.json")
    check(
        len(records) == len(proofs) == 72 and meta["rows"] == len(records) and meta["seed"] == SEED,
        "Unexpected supplementary inventory",
    )
    check(
        meta["manifest_sha256"] == fingerprint(folder / "cron.sft.jsonl")
        and meta["proofs_sha256"] == fingerprint(folder / "cron.proofs.jsonl"),
        "Derived records changed",
    )
    eligible, blocked, prior, held = _inventory(root)
    parent_ids, parent_texts, atoms, questions, ids = set(), set(), set(), set(), set()
    sizes = Counter()
    for row, proof in zip(records, proofs, strict=True):
        refs = row["source"]["parents"]
        op = row["temporal_relation"]
        check(op in OPS and len(refs) == LEVELS[row["question_level"]], "Wrong arity")
        parents = [eligible[ref["id"]] for ref in refs]
        events = [p[0] for p in parents]
        check(_compatible(events, prior), "Seen event pair or duplicate endpoint")
        expected, attestation = _row(parents, op)
        check(row == expected and proof == attestation, "Physical record, KG proof or question mismatch")
        times = [span(e) for e in events]
        if op == "intersection":
            check(max(x[0] for x in times) > min(x[1] for x in times), "Nonempty intersection")
        else:
            # Check connectivity independently using the interval overlap graph.
            reached = {0}
            for _ in times:
                reached.update(
                    j
                    for j, (a, b) in enumerate(times)
                    if any(max(a, times[i][0]) <= min(b, times[i][1]) for i in tuple(reached))
                )
            check(len(reached) < len(times), "Connected union")
        check(
            key(row) not in blocked and key(row) not in questions and uid(row) not in ids,
            "Question not novel",
        )
        ids.add(uid(row))
        questions.add(key(row))
        sizes[row["question_level"] + "/" + op] += 1
        for e, ref, norm, _ in parents:
            check(
                ref["id"] not in parent_ids and norm not in parent_texts and e not in atoms,
                "Repeated parent, parent question or event",
            )
            parent_ids.add(ref["id"])
            parent_texts.add(norm)
            atoms.add(e)
    check(
        sizes == Counter({k + "/" + op: PER_BUCKET for k in LEVELS for op in OPS})
        and len(atoms) == len(parent_ids) == 180
        and meta["by_type"] == dict(sizes),
        "Wrong bucket distribution",
    )
    # Cross-corpus text exclusion supplements the CRON-only parent check.
    for p in [
        root / "dev600.jsonl",
        *[
            root / "strict" / f"{n}.{part}.jsonl"
            for n in ("multitq", "cron")
            for part in ("sft", "rl_s1", "rl_s2")
        ],
    ]:
        check(not any(key(r) in questions for r in jsonlines(p)), f"Question already in {p.name}")
    for part in ("val", "test"):
        check(
            not any(key(r) in questions for r in read(DATA / SOURCES["multitq"][part])),
            "Derived question matches held-out MultiTQ",
        )
    info = dict(
        status="passed",
        source_type="derived_train",
        direct_official_questions=0,
        questions=len(records),
        seed=SEED,
        by_type=sizes,
        physical_parents=len(parent_ids),
        parent_file=PHYSICAL,
        physical_sha256=fingerprint(DATA / PHYSICAL),
        kg_sha256=fingerprint(KG),
        distinct_events=len(atoms),
        shared_single_events_with_val_or_test=len(atoms & held),
        matched_official_event_pairs=0,
        duplicate_questions=0,
        used_parent_overlap=0,
        parent_val_or_test_overlap=0,
        held_out_text_overlap=0,
        sft_or_grpo_text_overlap=0,
        full_kg_proofs=len(proofs),
        manifest_sha256=meta["manifest_sha256"],
        proofs_sha256=meta["proofs_sha256"],
    )
    lock = folder / "derived_audit.json"
    if persist:
        save_json(lock, info)
    else:
        check(read(lock) == info, "Prior independent derived audit does not match")
    return records, proofs, info


def build(root):
    folder = root / DERIVED
    folder.mkdir(parents=True, exist_ok=True)
    check(
        not any(
            (folder / file).exists()
            for file in (
                "cron.sft.jsonl",
                "cron.proofs.jsonl",
                "derived_audit.json",
                "primary/cron.requests.jsonl",
            )
        ),
        "Existing selection is protected",
    )
    selected = _select(*_inventory(root)[:3])
    write(folder / "cron.sft.jsonl", (x[0] for x in selected))
    write(folder / "cron.proofs.jsonl", (x[1] for x in selected))
    save_json(
        folder / "cron.audit.json",
        dict(
            dataset="cron",
            variant="derived_train",
            seed=SEED,
            rows=len(selected),
            by_type=Counter(x[0]["question_level"] + "/" + x[0]["temporal_relation"] for x in selected),
            manifest_sha256=fingerprint(folder / "cron.sft.jsonl"),
            proofs_sha256=fingerprint(folder / "cron.proofs.jsonl"),
        ),
    )
    print(json.dumps(verify_selection(root, persist=True)[2]), flush=True)


def _audit_retained(root, *, persist=False):
    """Recheck the student examples without needing a teacher ledger on the target."""
    from .export_sft import CALIBRATION, STUDENT_PROMPTS, audit_dialogue
    from .prompts import PROTOCOL, parse_action

    folder = root / DERIVED
    records, proofs, origin = verify_selection(root)
    source = {uid(r): r for r in records}
    evidence = {p["id"]: p for p in proofs}
    files = [
        folder / file
        for file in (
            "cron.sft.jsonl",
            "cron.proofs.jsonl",
            "cron.audit.json",
            "derived_audit.json",
            "replay_receipts.jsonl",
        )
    ]
    receipts = list(jsonlines(folder / "replay_receipts.jsonl"))
    selected = {r["id"] for r in receipts}
    check(
        len(receipts) == len(selected) > 0 and selected <= set(source),
        "Missing or duplicate derived receipts",
    )
    parents = set()
    counts = Counter()
    for r in receipts:
        src = source[r["id"]]
        p = evidence[r["id"]]
        check(
            r["dataset"] == "cron"
            and r["phase"] == "derived"
            and r["id"] == r["sft_key"]
            and r["bound_events_sha256"] == digest(sorted(p["events"]))
            and r["source"] == src["source"]
            and r["source"]["proof_sha256"] == digest(p),
            "Supplement replay does not match the full KG proof",
        )
        counts[src["question_level"] + "/" + p["operation"]] += 1
        parents.update(ref["id"] for ref in src["source"]["parents"])
    inputs = read(CALIBRATION)
    for variant in STUDENT_PROMPTS:
        path = folder / f"sft.{variant}.jsonl"
        files.append(path)
        for sample, receipt in zip(jsonlines(path), receipts, strict=True):
            src = source[receipt["id"]]
            pred = audit_dialogue(sample, receipt, src, variant, inputs)
            if receipt.get("protocol") == PROTOCOL:
                _, spec = parse_action(sample["messages"][-1]["content"])
                proof = evidence[receipt["id"]]
                check(isinstance(spec, dict) and spec["op"] == proof["operation"]
                      and len(set(spec.get("edges", []))) == len(proof["events"]),
                      "Symbolic refusal does not match its audited operation and event count")
            check(
                len(pred) == 1 and pred[0].strip().casefold() == "no answer", "Unexpected refusal label"
            )
    info = dict(
        status="passed",
        source_type="derived_train",
        direct_official_questions=0,
        candidate_questions=origin["questions"],
        rows=len(receipts),
        no_answer=len(receipts),
        replay_passed=len(receipts),
        full_kg_proofs=len(receipts),
        physical_parents=len(parents),
        by_type={k: dict(candidates=v, kept=counts[k]) for k, v in sorted(origin["by_type"].items())},
        corrected=sum(r["corrected"] for r in receipts),
        quota_dropped=0,
        per_message_masks=True,
        variants=list(STUDENT_PROMPTS),
        files={p.name: fingerprint(p) for p in files},
    )
    lock = folder / "final_audit.json"
    if persist:
        save_json(lock, info)
    else:
        check(read(lock) == info, "Supplement changed since independent replay and export")
    return info, [source[r["id"]] for r in receipts], files + [lock]


def export_supplement(root):
    """Only independently replayed, grounded refusals with all summaries are eligible."""
    from .export_sft import STUDENT_PROMPTS, export_row, source_fingerprints

    folder = root / DERIVED
    state = read(folder / "review/cron.primary.json")
    path = folder / "review/cron.primary.jsonl"
    check(
        state["dataset"] == "cron"
        and state["phase"] == "primary"
        and state["inputs"] == source_fingerprints(folder, "cron", "primary")
        and state["accepted_sha256"] == fingerprint(path)
        and state["questions"] == state["reviewed_questions"] == 72
        and not state["frozen_questions"],
        "Wrong or incomplete review of derived questions",
    )
    records = list(jsonlines(path))
    ids = {r["id"] for r in records}
    check(
        len(records) == len(ids) == state["accepted"] > 0
        and not state["old_success_replay_rejections"]
        and len(ids) + len(state["failed_ids"]) == state["questions"],
        "Review coverage or replay mismatch",
    )
    candidates = {
        (r["id"], r["sample"]): r
        for r in jsonlines(folder / "primary/cron.attempts.jsonl")
        if "api_call_limit" not in r["reject_reasons"]
    }
    receipts = []
    for r in records:
        candidate = candidates[r["id"], r["sample"]]
        check(
            r["candidate_sha256"] == digest(candidate) and r["messages"] == candidate["messages"],
            "Reviewed candidate changed",
        )
        receipt = {k: v for k, v in r.items() if k != "messages"}
        receipt["messages_sha256"] = digest(r["messages"])
        receipts.append(receipt)
    write(folder / "replay_receipts.jsonl", receipts)
    for variant in STUDENT_PROMPTS:
        write(folder / f"sft.{variant}.jsonl", (export_row(r, variant) for r in records))
    info, _, _ = _audit_retained(root, persist=True)
    print(json.dumps(info), flush=True)


def _combined_info(pure, extra):
    by_dataset = dict(pure["by_dataset"])
    by_dataset["cron"] += extra["rows"]
    total = pure["rows"] + extra["rows"]
    return dict(
        rows=total,
        direct_official=pure["rows"],
        derived_train=extra["rows"],
        derived_physical_parents=extra["physical_parents"],
        by_dataset=by_dataset,
        no_answer=pure["no_answer"] + extra["no_answer"],
        replay_passed=total,
        corrected=pure["corrected"] + extra["corrected"],
        qualified_kept=total,
        quota_dropped=0,
        per_message_masks=True,
        variants=pure["variants"],
    )


def audit_supplement(root, report, texts, ids):
    """Extend the six overlap checks to the actual mix and its physical parent IDs."""
    extra, rows, files = _audit_retained(root)
    merged = _combined_info(report["final_sft"], extra)
    census = read(root / "retention.json")
    check(census["derived"] == extra and census["combined"] == merged, "Inconsistent combined retention")
    for variant in extra["variants"]:
        name = f"sft.{variant}.jsonl"
        path = root / MIXED / name
        check(
            path.read_bytes()
            == (root / "strict" / name).read_bytes() + (root / DERIVED / name).read_bytes(),
            "Mixed SFT must contain exactly the untouched pure export and the entire supplement",
        )
        files.append(path)
    for r in rows:
        check(
            key(r) not in texts["sft"] and ("cron", uid(r)) not in ids["sft"],
            "Duplicate derived SFT key",
        )
        texts["sft"].add(key(r))
        ids["sft"].add(("cron", uid(r)))
        for ref in r["source"]["parents"]:
            check(("cron", ref["id"]) not in ids["sft"], "Physical parent already used for SFT")
            ids["sft"].add(("cron", ref["id"]))
    check(
        len(texts["sft"]) == merged["rows"]
        and len(ids["sft"]) == merged["rows"] + extra["physical_parents"],
        "Wrong mixed SFT cardinality",
    )
    report["derived_sft"] = extra
    report["combined_sft"] = merged
    return files


def merge(root):
    """Publish a complete second training list while keeping strict/ byte-identical."""
    from .zero_leakage_audit import audit

    official = read(root / "zero_leakage_audit.official.json")
    check(
        official["scope"] == "final" and official["status"] == "passed" and official["strict_only"],
        "Build and verify the standalone official release first",
    )
    pure = official["final_sft"]
    extra = read(root / DERIVED / "final_audit.json")
    check(extra["status"] == "passed" and extra["variants"] == pure["variants"], "Invalid supplement")
    dest = root / MIXED
    dest.mkdir(exist_ok=True)
    for variant in pure["variants"]:
        name = f"sft.{variant}.jsonl"
        base = root / "strict" / name
        suffix = root / DERIVED / name
        check(
            fingerprint(base) == official["files"]["strict/" + name]
            and fingerprint(suffix) == extra["files"][name],
            "Student data changed before merge",
        )
        tmp = dest / (name + ".tmp")
        tmp.write_bytes(base.read_bytes() + suffix.read_bytes())
        tmp.replace(dest / name)
    combined = _combined_info(pure, extra)
    for name in ("retention.json", "RETENTION.md"):
        file = Path(name)
        archived = root / (file.stem + ".official" + file.suffix)
        check(fingerprint(archived) == official["files"][name], "Official retention report was modified")
    census = read(root / "retention.official.json")
    census.update(derived=extra, combined=combined)
    save_json(root / "retention.json", census)
    text = (root / "RETENTION.official.md").read_text(encoding="utf-8")
    summary = (
        f"正式版共 {combined['rows']:,} 条，含 {pure['rows']:,} 条纯官方训练轨迹与 "
        f"{extra['rows']} 条 CRON 派生拒答。拒答占总数 {combined['no_answer'] / combined['rows']:.2%}，"
        f"占 CRON {combined['no_answer'] / combined['by_dataset']['cron']:.2%}。"
    )
    text = text.replace(
        "# Stage 1 留存统计", "# Stage 1 留存统计\n\n" + summary + "\n\n## 纯官方训练题", 1
    )
    lines = [
        "",
        "## CRON 派生拒答",
        "",
        "派生题与原生题分开计数。每条均有物理 train 父记录、全图区间证明与独立重放回执。",
        "官方题表中的来源隔离行没有恢复使用。单个 KG 事件可与评估题共享，事件组合和规范化题干均未复用。",
        "",
        "| 难度与运算 | 独立候选 | 合格保留 | 留存率 |",
        "|---|---:|---:|---:|",
    ]
    for k, v in extra["by_type"].items():
        lines.append(f"| {k} | {v['candidates']} | {v['kept']} | {v['kept'] / v['candidates']:.1%} |")
    lines.append(
        f"| 合计 | {extra['candidate_questions']} | {extra['rows']} | "
        f"{extra['rows'] / extra['candidate_questions']:.1%} |"
    )
    (root / "RETENTION.md").write_text(text + "\n".join(lines) + "\n", encoding="utf-8")
    report = audit(root, final=True, include_derived=True)
    print(json.dumps(report["combined_sft"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=STAGE)
    cmd = parser.add_mutually_exclusive_group(required=True)
    cmd.add_argument("--build", action="store_true")
    cmd.add_argument("--verify-only", action="store_true")
    cmd.add_argument(
        "--export", action="store_true", help="Only publish independently replayed refusals"
    )
    cmd.add_argument(
        "--merge", action="store_true", help="Add the audited supplement to the pure export"
    )
    args = parser.parse_args()
    if args.build:
        build(args.root)
    elif args.export:
        export_supplement(args.root)
    elif args.merge:
        merge(args.root)
    else:
        print(json.dumps(verify_selection(args.root)[2]))


if __name__ == "__main__":
    main()
