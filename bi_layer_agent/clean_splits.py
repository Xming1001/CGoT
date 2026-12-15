"""Build Temp-R1 clean and clean_balanced splits without reading any historical dialogue.

Run from the workspace with python -B -m bi_layer_agent.clean_splits.
Reusable SFT manifests live under clean/ and clean_balanced/. The two variants
share validation and RL files. strict/ contains RL pools with unique question
text, and the root RL files preserve the original number of sampling positions.
"""

from __future__ import annotations

import hashlib
import json
import random
import unicodedata
from collections import Counter, defaultdict
from .datasets import DATA, RUNS

ALIGNED = RUNS / "tempr1_alignment"
OUT = RUNS / "tempr1_clean"
SEED = 20261215
TASKS = ("multitq", "cron")
FIELDS = {
    "multitq": ("quid", "question", "answers", "answer_type", "time_level", "qtype", "qlabel"),
    "cron": (
        "id",
        "question",
        "answer",
        "answer_type",
        "question_level",
        "question_type",
        "temporal_relation",
    ),
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return json.load(f)


def jsonlines(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            print(json.dumps(r, ensure_ascii=False, separators=(",", ":")), file=f)


def key(row):
    text = unicodedata.normalize("NFKC", row["question"]).casefold().strip().rstrip("?.! ")
    return " ".join(text.split())


def uid(r):
    return str(r.get("quid", r.get("id")))


def label(r):
    x = r.get("answers", r.get("answer"))
    return tuple(
        sorted(
            {
                str(a).strip()
                for a in (x if isinstance(x, list) else [x])
                if a is not None and str(a).strip()
            }
        )
    )


def bucket(r):
    if "qlabel" in r:
        return r["qlabel"] + "/" + r["qtype"]
    return r["question_level"] + "/" + r["answer_type"]


def interval(r):
    return r["answer_type"] == "relation_union_or_intersection"


def absent(r):
    return label(r) == ("No Answer",)


def subtype(r):
    # Preserve the interval operator and the answerability of balanced RL pairs.
    if interval(r):
        return bucket(r) + "/" + r["temporal_relation"] + ("/absent" if absent(r) else "/valid")
    if "qlabel" in r:
        return bucket(r) + "/" + r["answer_type"] + "/" + str(r.get("time_level"))
    return bucket(r)


def rng(purpose):
    return random.Random(f"{SEED}/{purpose}")


def public(name, r, split="train"):
    return {**{k: r[k] for k in FIELDS[name]}, "split": split}


def conflicts(records):
    first, bad = {}, set()
    for r in records:
        k, a = key(r), label(r)
        if a and first.setdefault(k, a) != a:
            bad.add(k)
    return bad


def select_dev(name, source, excluded):
    """Draw equally per MultiTQ qtype or CRON level, then evenly per answer type."""
    bad = conflicts(source)
    items = defaultdict(list)
    seen = set()
    for r in source:
        k = key(r)
        if not k or not label(r) or k in excluded or k in bad or k in seen:
            continue
        items[bucket(r)].append(r)
        seen.add(k)
    levels = defaultdict(list)
    for b in sorted(items):
        levels[b.split("/")[0]].append(b)
    generator = rng(name + "/dev")
    out = []
    for level, groups in levels.items():
        total = 150 if name == "multitq" else 100
        n, remainder = divmod(total, len(groups))
        extra = set(generator.sample(groups, remainder))
        for group in groups:
            for r in generator.sample(items[group], n + (group in extra)):
                row = public(name, r, "dev")
                row.update(dataset=name, source_split="dev" if name == "multitq" else "validation")
                out.append(row)
    generator.shuffle(out)
    check(len(out) == 300, "Incorrect validation allocation")
    return out


def make_sft(name, source, available, forbidden, conflicts_, anchors, old_rl, replacements):
    """Reserve matched RL intervals before assigning unique SFT replacements."""
    seen, removed = set(), {}
    kept = {}
    # The old dry run includes the second instance of one duplicated CRON question.
    for i in sorted(range(len(source)), key=lambda j: source[j]["sft_key"] not in anchors):
        r = source[i]
        k = key(r)
        if k in forbidden:
            reason = "heldout"
        elif not r["scorable"] or k in conflicts_:
            reason = "ambiguous"
        elif k in seen:
            reason = "duplicate"
        elif interval(r) and k in old_rl:
            reason = "reserved_for_rl_interval"
        else:
            kept[i] = r
            seen.add(k)
            continue
        check(r["sft_key"] not in anchors, "An audited dry-run question would be removed")
        removed[i] = reason

    choices = defaultdict(list)
    for r in available:
        k = key(r)
        if k not in seen and k not in old_rl:
            choices[subtype(r)].append(r)
    generator = rng(name + "/sft")
    for pool in choices.values():
        generator.shuffle(pool)

    def pick(group, original=None, reason="balance"):
        pool = choices[group]
        changed_answerability = False
        if not pool and group.endswith("/valid"):
            # An operator may have only one valid answer in the entire corpus.
            pool = choices[group[:-6] + "/absent"]
            changed_answerability = True
        check(pool, f"Insufficient clean candidates for {group}")
        r = pool.pop()
        k = key(r)
        check(k not in seen and k not in old_rl, "Donor is already assigned")
        seen.add(k)
        sft_key = f"{name}_clean:{uid(r)}"
        record = public(name, r)
        if name == "cron":
            record["id"] = sft_key
        record.update(
            source_file="train_MULTITQ.json"
            if name == "multitq"
            else "unified_kg_cron_questions_all.json",
            source_ids=[uid(r)],
            sft_key=sft_key,
            in_validation=False,
            in_test=False,
            scorable=True,
            selection=reason,
        )
        entry = dict(
            dataset=name,
            pool="sft",
            reason=reason,
            group=group,
            new_id=uid(r),
            new_key=sft_key,
            answerable_to_no_answer=changed_answerability,
        )
        if original is not None:
            entry.update(old_key=original["sft_key"], old_ids=original["source_ids"])
            check(bucket(original) == bucket(r), "SFT replacement crossed strata")
        replacements.append(entry)
        return record

    for i, reason in sorted(removed.items()):
        kept[i] = pick(subtype(source[i]), source[i], reason)
    clean = [kept[i] for i in range(len(source))]
    check(Counter(map(bucket, clean)) == Counter(map(bucket, source)), "SFT coverage changed")
    balanced = list(clean)
    if name == "cron":
        counts = Counter(map(bucket, clean))
        for level in ("medium", "complex"):
            for kind in ("subject", "object"):
                b = level + "/" + kind
                balanced.extend(pick(b) for _ in range(45 - counts[b]))
                check(sum(bucket(r) == b for r in balanced) == 45, "Invalid CRON balancing")
    for variant, group in (("clean", clean), ("clean_balanced", balanced)):
        folder = OUT / variant
        path = folder / f"{name}.sft.jsonl"
        write(path, group)
        check(len(set(map(key, group))) == len(group), "Duplicate SFT question")
        check(len({r["sft_key"] for r in group}) == len(group), "Duplicate SFT key")
        check(
            {k: r for r in source if (k := r["sft_key"]) in anchors}
            == {k: r for r in group if (k := r["sft_key"]) in anchors},
            "Dry-run identity changed",
        )
        save(
            folder / f"{name}.audit.json",
            dict(
                dataset=name,
                variant=variant,
                seed=SEED,
                dry_run_keys=anchors,
                manifest_sha256=fingerprint(path),
                rows=len(group),
                by_type=Counter(map(bucket, group)),
                interval_breakdown=Counter(subtype(r) for r in group if interval(r)),
            ),
        )
    return balanced, Counter(removed.values())


def unique_records(records, blocked, ambiguous):
    """First unambiguous training ID for each normalized question."""
    good = {}
    for r in records:
        k = key(r)
        if k and k not in blocked and k not in ambiguous and label(r):
            good.setdefault(k, r)
    return good


def fixed_cron(stages, clean, banned, forbidden, replacements):
    """Repair a union once, then project onto both phases in the original order."""
    old = {}
    for rows in stages.values():
        for r in rows:
            old[uid(r)] = r
    keys = set(map(key, old.values()))
    choices = defaultdict(list)
    for k, r in clean.items():
        if k not in keys and k not in banned:
            choices[subtype(r)].append(r)
    generator = rng("cron/fixed")
    for pool in choices.values():
        generator.shuffle(pool)
    mapping, seen = {}, set()
    for i, r in old.items():
        k = key(r)
        if k in forbidden:
            reason = "heldout"
        elif k in banned:
            reason = "sft"
        elif k not in clean:
            reason = "ambiguous"
        elif k in seen:
            reason = "duplicate"
        else:
            seen.add(k)
            mapping[i] = r
            continue
        new = choices[subtype(r)].pop()
        replacements.append(
            dict(
                dataset="cron",
                pool="rl_union",
                group=subtype(r),
                old_id=i,
                new_id=uid(new),
                reason=reason,
            )
        )
        mapping[i] = new
        seen.add(key(new))
    result = {s: [mapping[uid(r)] for r in rows] for s, rows in stages.items()}
    for stage, rows in stages.items():
        check(
            Counter(map(subtype, rows)) == Counter(map(subtype, result[stage])),
            "CRON RL strata or interval balance changed",
        )
    result["rl_union"] = list(mapping.values())
    check(len(result["rl_union"]) == len(seen) == 1153, "CRON union overlap changed")
    return result


def variable_pool(name, train, eligible, forbidden, sft_keys, replacements):
    """Keep one canonical copy per text and compensate removed sampling slots.

    Full candidate pools already exhaust train. Same-stratum replacements for
    them are repeated draws. No new ID is minted for a repeated draw.
    """
    donors = defaultdict(list)
    for r in eligible.values():
        donors[subtype(r)].append(r)
    generator = rng(name + "/candidate")
    for pool in donors.values():
        generator.shuffle(pool)
    used = Counter()
    repaired = []
    for row in train:
        k = key(row)
        current = eligible.get(k)
        if current is not None and uid(row) == uid(current):
            repaired.append(row)
            continue
        reason = (
            "heldout"
            if k in forbidden
            else "sft"
            if k in sft_keys
            else "duplicate"
            if current
            else "ambiguous"
        )
        group = subtype(row)
        pool = donors[group]
        check(pool, f"No legal candidate for {group}")
        donor = pool[used[group] % len(pool)]
        used[group] += 1
        repaired.append(dict(donor, resampled=True))
        replacements.append(
            dict(
                dataset=name,
                pool="rl_full",
                reason=reason,
                group=group,
                old_id=uid(row),
                new_id=uid(donor),
                resampled=True,
            )
        )
    check(Counter(map(subtype, train)) == Counter(map(subtype, repaired)), "RL candidate strata changed")
    return repaired


def save_rl(name, stage, rows):
    def exported(items):
        for r in items:
            data = public(name, r)
            if r.get("resampled"):
                data["resampled"] = True
            yield data

    path = OUT / (name + "." + stage + ".jsonl")
    write(path, exported(rows))
    keep = [r for r in rows if not r.get("resampled")]
    check(len(set(map(key, keep))) == len(keep), "Duplicate in strict RL table")
    write(OUT / "strict" / path.name, exported(keep))
    return dict(
        rows=len(rows),
        unique=len(keep),
        resampled=len(rows) - len(keep),
        by_type=Counter(map(bucket, rows)),
        strict_by_type=Counter(map(bucket, keep)),
    )


def build(name, train, val, test, forbidden, forbidden_ids, dev_block, replacements):
    folder = ALIGNED
    audit = read(folder / f"{name}.audit.json")
    original = folder / f"{name}.sft.jsonl"
    check(fingerprint(original) == audit["manifest_sha256"], "Original SFT manifest changed")
    source = list(jsonlines(original))
    train = [r for r in train if label(r)]
    conflict = conflicts(train)
    available = unique_records(train, forbidden, conflict)
    dev = select_dev(name, val, dev_block)
    write(OUT / f"{name}.dev.jsonl", dev)
    stages = {}
    if name == "cron":
        for phase in ("rl_s1", "rl_s2"):
            stages[phase] = list(jsonlines(folder / f"cron.{phase}.jsonl"))
    reserved = {key(r) for rows in stages.values() for r in rows}
    sft, removed = make_sft(
        name,
        source,
        available.values(),
        forbidden,
        conflict,
        audit["dry_run_keys"],
        reserved,
        replacements,
    )
    sft_keys = set(map(key, sft))
    eligible = {k: r for k, r in available.items() if k not in sft_keys}
    if name == "cron":
        stages = fixed_cron(stages, available, sft_keys, forbidden, replacements)
        # Keep the actual stage ID when several raw IDs have the same question and answer.
        for r in stages["rl_union"]:
            eligible[key(r)] = r
    full = variable_pool(name, train, eligible, forbidden, sft_keys, replacements)
    if name == "multitq":
        stages = {"rl_s1": [r for r in full if r["qlabel"] == "Multiple"], "rl_s2": full}
    else:
        stages["rl_candidate"] = full
    info = dict(
        raw_train_rows=len(train),
        ambiguous_questions=len(conflict),
        sft_replacements=removed,
        dev_by_type=Counter(map(bucket, dev)),
        original_sft=len(source),
        balanced_sft=len(sft),
        sft_no_answer_before=sum(absent(r) for r in source),
        sft_no_answer_after=sum(absent(r) for r in sft),
        answerable_to_no_answer=sum(
            e.get("answerable_to_no_answer", False) for e in replacements if e["dataset"] == name
        ),
        dev_excluded_test_rows=sum(key(r) in dev_block for r in val),
        rl={},
    )
    for phase, rr in stages.items():
        info["rl"][phase] = save_rl(name, phase, rr)
    sft_ids = {s for r in sft for s in r["source_ids"]}
    rid = set(map(uid, full))
    check(not forbidden_ids & (rid | sft_ids), "ID held-out overlap")
    check(not sft_ids & rid, "SFT and GRPO overlap by source ID")
    info["id_overlap"] = dict(sft_grpo=0, train_val_or_test=0)
    info["rows_replaced_full_by_reason"] = Counter(
        e["reason"] for e in replacements if e["dataset"] == name and e["pool"] == "rl_full"
    )
    print(
        name,
        "SFT removed",
        removed,
        "RL",
        {k: (v["rows"], v["unique"]) for k, v in info["rl"].items()},
        "changed to No Answer",
        info["answerable_to_no_answer"],
        flush=True,
    )
    return info, dev


def verify(summary, heldout, challenge):
    """Read the exported tables back and check every split against both official corpora."""
    sft, rl, dev = set(), set(), set()
    for name in TASKS:
        for version in ("clean", "clean_balanced"):
            rows = list(jsonlines(OUT / version / (name + ".sft.jsonl")))
            check(
                all(r["split"] == "train" and r["scorable"] and label(r) for r in rows),
                "Invalid SFT row",
            )
            sft.update(map(key, rows))
        dev.update(map(key, jsonlines(OUT / (name + ".dev.jsonl"))))
        for phase, meta in summary[name]["rl"].items():
            path = OUT / (name + "." + phase + ".jsonl")
            table = set()
            for row in jsonlines(path):
                check(row["split"] == "train" and label(row), "Invalid RL row")
                table.add(key(row))
            check(len(table) == meta["unique"], "Unique sampling count mismatch")
            strict = set(map(key, jsonlines(OUT / "strict" / path.name)))
            check(table == strict, "Strict and count-matched RL coverage differ")
            rl.update(table)
    check(
        dev == set(map(key, jsonlines(OUT / "dev600.jsonl"))) and len(dev) == 600, "Dev IDs do not match"
    )
    summary["overlap"] = dict(
        sft_grpo=len(sft & rl),
        sft_official_val_test=len(sft & heldout),
        grpo_official_val_test=len(rl & heldout),
        dev600_official_test=len(dev & challenge),
    )
    check(not any(summary["overlap"].values()), "Unexpected question text leakage")


def main():
    official = read(DATA / "TimelineKGQA/unified_kg_cron_questions_all.json")
    cron = {s: [r for r in official if r["split"] == s] for s in ("train", "validation", "test")}
    multi = {s: read(DATA / f"MultiTQ/{s}.json") for s in ("dev", "test")}
    check(
        set(map(uid, cron["test"]))
        == set(map(uid, read(DATA / "TimelineKGQA/test_cron_questions.json"))),
        "CRON test source mismatch",
    )
    challenge = {key(r) for r in cron["test"] + multi["test"]}
    heldout = challenge | {key(r) for r in cron["validation"] + multi["dev"]}
    summary = dict(seed=SEED)
    replacements = []
    dev_all = []
    for name, train, val, test in (
        ("cron", cron["train"], cron["validation"], cron["test"]),
        ("multitq", read(DATA / "MultiTQ/train_MULTITQ.json"), multi["dev"], multi["test"]),
    ):
        info, dev = build(
            name,
            train,
            val,
            test,
            heldout,
            set(map(uid, val + test)),
            challenge | set(map(key, dev_all)),
            replacements,
        )
        summary[name] = info
        dev_all.extend(dev)
    rng("dev-mix").shuffle(dev_all)
    write(OUT / "dev600.jsonl", dev_all)
    write(OUT / "replacements.jsonl", replacements)
    verify(summary, heldout, challenge)
    save(OUT / "summary.json", summary)
    print("Verified", summary["overlap"], flush=True)


if __name__ == "__main__":
    main()
