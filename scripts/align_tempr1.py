"""Rebuild audit artifacts from read-only Temp-R1 inputs. Run with python -B and pyarrow.

Match the archived Top-20 input, LLaMA Factory per-file cap and role order.
Only the human question and provenance metadata cross into the QA manifests.
The training step never consumes legacy assistant text or observations.
"""

from pathlib import Path
import json
import os
import sys
import unicodedata
from collections import defaultdict, Counter
import pyarrow.parquet as pq

from bi_layer_agent.datasets import BASE as R, DATA as P, RUNS

TOP = Path(os.environ.get("BILAYER_TOP20", R / "outputs/sft-top20")).expanduser()
SEARCH = Path(os.environ.get("BILAYER_SEARCH", P)).expanduser()
M = SEARCH / "multitq_search2"
C = SEARCH / "timelinekgqa_cron_search"
MIX = Path(os.environ.get("BILAYER_CRON_MIX", C / "train_complex_medium_1to1.parquet")).expanduser()
FIXED = Path(os.environ.get("BILAYER_CRON_FIXED", P / "cron-fixed-600/temp_r1.parquet")).expanduser()

def read(f):
    with open(f, encoding="utf-8-sig") as s:
        return json.load(s)


def norm(x):
    return " ".join(unicodedata.normalize("NFKC", x).casefold().strip().rstrip("?.! ").split())


def human(r):
    return next(t["value"] for t in r["conversations"] if t["from"] == "human").strip()


def valid(r):
    roles = [t["from"] for t in r["conversations"]][1:]
    return len(roles) % 2 == 0 and all(
        v in (("human", "observation") if i % 2 == 0 else ("gpt", "function_call"))
        for i, v in enumerate(roles)
    )


def raw_id(q):
    return str(q.get("quid", q.get("id")))


def label(q):
    a = q.get("answers", q.get("answer"))
    return tuple(sorted(str(x).strip() for x in (a if isinstance(a, list) else [a]) if x is not None))


def tags(r):
    return r.get("qlabel", r.get("question_level")), r.get("qtype", r.get("answer_type"))


def sheet(rows):
    return dict(
        rows=len(rows),
        unique_text=len({norm(r["question"]) for r in rows}),
        unique_exact=len({r["question"].strip() for r in rows}),
        by_type=Counter(tags(r)[1] for r in rows),
        by_level=Counter(tags(r)[0] for r in rows),
        nonnull=sum(bool(label(r)) for r in rows),
        cross={
            k: Counter(tags(r)[1] for r in rows if tags(r)[0] == k)
            for k in sorted(set(tags(r)[0] for r in rows))
        },
    )


def compare(a, b):
    ids = {raw_id(r) for r in b}
    exact = {r["question"].strip() for r in b}
    keys = {norm(r["question"]) for r in b}
    pairs = {(norm(r["question"]), label(r)) for r in b}
    out = [r for r in a if norm(r["question"]) in keys]
    akeys = {norm(r["question"]) for r in out}
    return dict(
        rows=len(out),
        other_rows=sum(norm(r["question"]) in akeys for r in b),
        unique=len({norm(r["question"]) for r in out}),
        same_answer_rows=sum((norm(r["question"]), label(r)) in pairs for r in out),
        exact_rows=sum(r["question"].strip() in exact for r in a),
        exact_unique=len({r["question"].strip() for r in a} & exact),
        definite_id_rows=sum(
            len(r.get("source_ids", [raw_id(r)])) == 1 and r.get("source_ids", [raw_id(r)])[0] in ids
            for r in a
        ),
        possible_id_rows=sum(any(i in ids for i in r.get("source_ids", [raw_id(r)])) for r in a),
    )


def get_sft(name, raw):
    idx = defaultdict(list)
    for r in raw:
        idx[norm(r["question"])].append(r)
    m = name == "multitq"
    files = [name + "_sft_train"] + ([] if m else ["cron_no_answer_sft_50"])
    sft = []
    skip = []
    bad = []
    for f in files:
        for j, row in enumerate(read(TOP / (f + ".json"))[:1000], 1):
            if not valid(row):
                skip.append((f, j))
                continue
            q = human(row)
            choices = idx[norm(q)]
            key = str(row["id"] if m else row.get("source", {}).get("id", ""))
            if key:
                choices = [r for r in choices if raw_id(r) == key]
            exact = [r for r in choices if q == r["question"].strip()]
            if exact:
                choices = exact
            assert choices, (f, j)
            assert len({tags(r) for r in choices}) == 1
            labels = {label(r) for r in choices}
            if len(labels) > 1 or not label(choices[0]):
                bad.append((f, j, [(r["id"], label(r)) for r in choices]))
            fields = (
                ["question", "answers", "answer_type", "qtype", "qlabel", "time_level"]
                if m
                else [
                    "question",
                    "answer",
                    "answer_type",
                    "temporal_relation",
                    "question_level",
                    "question_type",
                ]
            )
            item = {k: choices[0][k] for k in fields}
            item.update(
                question=q,
                split="train",
                source_file=f + ".json",
                source_row=j,
                source_ids=[raw_id(r) for r in choices],
                sft_key=f + ":" + str(j),
            )
            item["quid" if m else "id"] = (
                choices[0]["quid" if m else "id"] if len(choices) == 1 else f"{f}:{j}"
            )
            if len(labels) > 1:
                item["answer"] = None
            sft.append(item)
    return sft, skip, bad


def sources(name):
    if name == "multitq":
        t = read(P / "MultiTQ/train_MULTITQ.json")
        v = read(P / "MultiTQ/dev.json")
        e = read(P / "MultiTQ/test.json")
        return t, v, e
    allq = read(P / "TimelineKGQA/unified_kg_cron_questions_all.json")
    return tuple([r for r in allq if r["split"] == s] for s in ("train", "validation", "test"))


def pqrows(f, src, check=True):
    result = []
    mismatches = Counter()
    for b in pq.ParquetFile(f).iter_batches(
        batch_size=8192,
        columns=["extra_info"] if f.parent == M else ["extra_info", "prompt", "reward_model"],
    ):
        for r in b.to_pylist():
            info = r["extra_info"]
            if f.parent == M:
                u = src[info["quid"]]
                assert tags(u) == (info["qlabel"], info["qtype"])
                result.append(u)
                continue
            q = (
                r["prompt"][-1]["content"]
                .rsplit("Now, please answer the following question: ", 1)[-1]
                .strip()
            )
            k = info.get("quid", info["index"])
            u = src[k]
            if norm(u["question"]) != norm(q):
                mismatches["question"] += 1
            if label(u) != label({"answer": r["reward_model"]["ground_truth"]["target"]}):
                mismatches["label"] += 1
            if (info["qlabel"], info["qtype"] if "quid" in info else info["answer_type"]) != tags(u):
                mismatches["types"] += 1
            result.append(u)
    if mismatches:
        print(f.name, "mismatch", mismatches)
    if check:
        assert not mismatches
    return result


def audit(name):
    tr, va, te = sources(name)
    sft, skipped, unresolved = get_sft(name, tr)
    print(
        name,
        "sft",
        sheet(sft),
        "drop",
        skipped,
        "unresolved",
        unresolved[:5],
        "matches",
        Counter(len(q["source_ids"]) for q in sft),
        flush=True,
    )
    if name == "cron":
        src = [r for r in read(P / "TimelineKGQA/unified_kg_cron_questions_all.json") if label(r)]
        files = [MIX, C / "train_all.parquet", C / "test_all.parquet", FIXED]
    else:
        src = {r["quid"]: r for r in tr + te}
        files = [M / "train_multiple.parquet", M / "train_all.parquet", M / "test_all.parquet"]
    pools = {"sft": sft, "dev": va, "rawtest": te}
    for key, f in zip(["s1", "s2", "test", "fixed600"], files):
        pools[key] = pqrows(f, src)
        print(name, key, len(pools[key]), flush=True)
    if name == "cron":
        import numpy as np

        sys.path.insert(0, str(R))
        from search_r1.cron import sample_interval_balanced_cron

        idx = sample_interval_balanced_cron(
            pq.read_table(C / "train_all.parquet").to_pylist(), 800, np.random.default_rng(42)
        )
        pools["candidate"] = pools["s2"]
        pools["s2"] = [pools["candidate"][i] for i in idx]
        assert len(set(idx)) == 800
        assert Counter(r["question_level"] for r in pools["s2"]) == {
            "simple": 254,
            "medium": 263,
            "complex": 283,
        }
    pools["union"] = list({raw_id(r): r for r in pools["s1"] + pools["s2"]}.values())
    result = {
        "counts": {k: sheet(v) for k, v in pools.items()},
        "skipped": skipped,
        "unresolved": unresolved,
        "sft_id_candidates": Counter(len(q["source_ids"]) for q in sft),
        "overlap": {},
        "sources": {k: str(f) for k, f in zip(["s1", "s2", "test", "fixed600"], files)},
    }
    for a in ["sft", "s1", "s2", "union", "dev"] + (["candidate"] if name == "cron" else []):
        for b in ["s1", "s2", "dev", "test", "rawtest", "fixed600", "union", "candidate"]:
            if b in ("union", "candidate") and a != "sft":
                continue
            if a in ("candidate", "union") and b in ("s1", "s2"):
                continue
            if name == "multitq" and (a == "union" or b == "rawtest" or b == "union"):
                continue
            if (
                b not in pools
                or a == b
                or (a == "s2" and b == "s1")
                or (a == "dev" and b in ("s1", "s2"))
            ):
                continue
            result["overlap"][a + "_" + b] = compare(pools[a], pools[b])
    print(
        name,
        "s2",
        result["counts"]["s2"]["cross"],
        "overlap",
        {
            k: (
                v["rows"],
                v["unique"],
                v["same_answer_rows"],
                v["definite_id_rows"],
                v["possible_id_rows"],
            )
            for k, v in result["overlap"].items()
        },
        flush=True,
    )
    if name == "cron":
        for key in ["dev", "test", "rawtest", "fixed600"]:
            result["overlap"]["combined_" + key] = compare(sft + pools["union"], pools[key])
    return result, pools


def dump(f, obj):
    f.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def lines(f, rs):
    with f.open("w", encoding="utf-8") as out:
        for row in rs:
            print(json.dumps(row, ensure_ascii=False), file=out)


def export(name, folder):
    import random, hashlib

    report, pools = audit(name)
    folder.mkdir(exist_ok=True, parents=True)
    sft = pools["sft"]
    va = {norm(r["question"]) for r in pools["dev"]}
    te = {norm(r["question"]) for r in pools["rawtest"]}
    for r in sft:
        r["in_validation"] = norm(r["question"]) in va
        r["in_test"] = norm(r["question"]) in te
        r["scorable"] = bool(label(r))
        # Retain repeated training records and their provenance, even with no unique gold.
        if name == "cron":
            r["id"] = r["sft_key"]
    sf = folder / (name + ".sft.jsonl")
    lines(sf, sft)
    report["manifest_sha256"] = hashlib.sha256(sf.read_bytes()).hexdigest()
    report["source_dir"] = str(TOP)
    report["rl_files"] = {}
    if name == "cron":
        report["sources"]["candidate"] = report["sources"].pop("s2")
    for phase in ["s1", "s2", "union"] if name == "cron" else ["s1"]:
        f = folder / (name + ".rl_" + phase + ".jsonl")
        keys = (
            (
                "id",
                "question",
                "answer",
                "answer_type",
                "question_level",
                "question_type",
                "temporal_relation",
                "split",
            )
            if name == "cron"
            else ("quid", "question", "answers", "answer_type", "time_level", "qtype", "qlabel")
        )
        lines(f, ({k: r[k] for k in keys} for r in pools[phase]))
        report["rl_files"][phase] = f.name
    if name == "multitq":
        assert all(
            u["quid"] == v["quid"] for u, v in zip(pools["s2"], read(P / "MultiTQ/train_MULTITQ.json"))
        )
        report["rl_files"]["s2"] = str(P / "MultiTQ/train_MULTITQ.json")
    gaps = []
    for level, types in report["counts"]["s2" if name == "multitq" else "candidate"]["cross"].items():
        for tp in types:
            count = report["counts"]["sft"]["cross"].get(level, {}).get(tp, 0)
            if count < 15:
                gaps.append([level, tp, count])
    report["gaps_below_15"] = gaps
    specs = (
        [("Single", "equal"), ("Multiple", "after_first")]
        if name == "multitq"
        else [("simple", "timestamp_start"), ("medium", "subject"), ("complex", "relation_ranking")]
    )
    rng = random.Random(20261215)
    sample = []
    for level, tp in specs:
        eligible = [
            r
            for r in sft
            if tags(r) == (level, tp) and not r["in_validation"] and not r["in_test"] and r["scorable"]
        ]
        if name == "multitq" and level == "Single":
            eligible = [r for r in eligible if r["answer_type"] == "time"]
        sample.append(rng.choice(eligible)["sft_key"])
    report["dry_run_keys"] = sample
    report["dry_run_seed"] = 20261215
    for key in ("dev", "test"):
        ref = {norm(r["question"]) for r in pools[key]}
        report[key + "_overlap_examples"] = [
            {"source_id": raw_id(r), "question": r["question"]}
            for r in pools["s2"]
            if norm(r["question"]) in ref
        ][:4]
    dump(folder / (name + ".audit.json"), report)
    print("exported", name, sample, gaps, flush=True)


if __name__ == "__main__":
    destination = RUNS / "tempr1_alignment"
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("cron", "multitq"):
        export(name, destination)
