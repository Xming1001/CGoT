"""In-domain and out-of-domain evaluation of the same multi-turn policy."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict
from itertools import islice
from pathlib import Path
from statistics import mean

from .datasets import RUNS, official_test_ids, paths, rows
from .reward import metrics, parse_answer, score
from .prompts import STUDENT_PROMPTS
from .rollout import LocalPolicy, common_args, inputs, load_model, rollout, prompt_variant
from .zero_leakage_audit import STAGE, verify_lock

ABLATIONS = ("full", "sft-only", "no-timeline", "no-evolution", "no-reverse")
TEST_MASKS = Path(os.environ.get("BILAYER_TEST_MASKS", RUNS / "tempr1_clean/test")).expanduser().resolve()
# All rows, explicit nulls, historical matches, distinct matching questions.
TEST_SIZES = {"cron": (8344, 198, 165, 149), "multitq": (54584, 0, 1, 1)}


def _question_key(text):
    # Same normalization as Temp-R1's prepare_cron_fixed_validation.question_key.
    return " ".join(unicodedata.normalize("NFKC", text).casefold().strip().rstrip("?.! ").split())


def _id_digest(ids):
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def _test_counts(ids, null_ids):
    return {"raw": len(ids), "scored": len(ids), "unlabeled": 0,
            "null_answers": len(null_ids), "scored_ids_sha256": _id_digest(ids),
            "null_ids_sha256": _id_digest(null_ids)}


def historical_manifest(dataset):
    """Reproduce the original overlap before cleaning any training pool."""
    base = RUNS / "tempr1_alignment"
    official = paths(dataset, "test")[1]
    sources = {"sft": base / f"{dataset}.sft.jsonl"}
    if dataset == "cron":
        sources["rl_union"] = base / "cron.rl_union.jsonl"
    else:
        # The old shuffled MultiTQ run did not retain a full list of sampled IDs.
        sources["rl_candidate"] = paths(dataset, "train")[1]
    seen = {name: {_question_key(r["question"]) for r in rows(path, "train")}
            for name, path in sources.items()}
    test_ids, null_ids = official_test_ids(official)
    excluded, shared = {}, set()
    levels, reasons = Counter(), Counter()
    for row in rows(official, "test"):
        qid = str(row.get("quid", row.get("id")))
        key = _question_key(row["question"])
        hits = [name for name, keys in seen.items() if key in keys]
        if hits:
            excluded[qid] = hits
            shared.add(key)
            levels[row.get("question_level", row.get("qlabel"))] += 1
            reasons["+".join(hits)] += 1
    sizes = len(test_ids), len(null_ids), len(excluded), len(shared)
    if sizes != TEST_SIZES[dataset]:
        raise ValueError(f"Historical test cohort changed: {sizes}")
    return {
        "dataset": dataset, "official_sha256": hashlib.sha256(official.read_bytes()).hexdigest(),
        "source_files": {name: path.name for name, path in sources.items()},
        **_test_counts(test_ids, null_ids),
        "clean_raw": len(test_ids) - len(excluded), "clean_scored": len(test_ids) - len(excluded),
        "overlap_questions": len(shared), "overlap_rows": len(excluded),
        "overlap_by_level": levels, "overlap_by_source": reasons,
        "excluded_ids_sha256": _id_digest(excluded),
        "excluded_ids": excluded,
    }


def load_test_manifest(dataset):
    manifest = json.loads((TEST_MASKS / f"{dataset}.historical.json").read_text(encoding="utf-8"))
    official = paths(dataset, "test")[1]
    official_hash = hashlib.sha256(official.read_bytes()).hexdigest()
    ids, null_ids = official_test_ids(official)
    excluded = manifest["excluded_ids"]
    sizes = len(ids), len(null_ids), len(excluded), manifest["overlap_questions"]
    if (manifest["dataset"] != dataset or manifest["official_sha256"] != official_hash
            or sizes != TEST_SIZES[dataset] or manifest["raw"] != len(ids)
            or manifest["overlap_rows"] != len(excluded) or not ids.issuperset(excluded)
            or manifest["clean_raw"] != len(ids) - len(excluded)
            or _id_digest(excluded) != manifest["excluded_ids_sha256"]):
        raise ValueError("Official test file or historical exclusion list changed")
    # Original manifests omitted exactly the explicit nulls. Authenticate those
    # IDs before upgrading the scoring denominator in memory, keeping the mask.
    counts = _test_counts(ids, null_ids)
    if "null_answers" not in manifest:
        previous = ids - null_ids
        if (manifest["scored"] != len(previous) or manifest["unlabeled"] != len(null_ids)
                or manifest["scored_ids_sha256"] != _id_digest(previous)
                or manifest["clean_scored"] != len(previous.difference(excluded))):
            raise ValueError("Unexpected legacy test cohort")
        manifest.update(counts, clean_scored=len(ids) - len(excluded))
    if (any(manifest.get(k) != v for k, v in counts.items())
            or manifest["clean_scored"] != manifest["clean_raw"]):
        raise ValueError("Full test scoring cohort changed")
    return manifest


def evaluate_one(engine, policy, qa, *, ablation="full", max_turns=10, variant="standard"):
    episode = rollout(engine, policy, qa.question, hint=qa.hint, max_turns=max_turns,
                      timeline=ablation != "no-timeline", dynamic=ablation != "no-evolution",
                      system_prompt=STUDENT_PROMPTS[variant])
    predictions = [] if episode.error else parse_answer(episode.answer, episode.graph)
    reward = score(episode, qa.answers, kind=qa.kind, level=qa.level)
    return {
        "id": qa.qid, "difficulty": qa.difficulty, "level": qa.level, "kind": qa.kind,
        "null_answer": qa.null_answer, "predictions": predictions, **metrics(predictions, qa.answers),
        "reward": asdict(reward), "initialized": episode.graph is not None,
        "retrieved": bool(episode.stats.requests), "think_flags": episode.stats.think_flags,
        "bound": bool(episode.stats.bindings), "answered": episode.answer is not None,
        "grounded_correct": reward.gate == 1.0 and reward.outcome == 1.0,
        "updates": episode.stats.updates, "self_correction": episode.stats.corrected,
        "context_tokens": sum(episode.stats.context_tokens), "turns": episode.turns,
        "error": episode.error, "truncated": not episode.error and episode.answer is None,
    }, episode


def summarize(records):
    groups = defaultdict(list)
    for row in records:
        for key in ("overall", "difficulty/" + row["difficulty"], "level/" + row["level"],
                    "kind/" + row["kind"]):
            groups[key].append(row)
        if row.get("null_answer"):
            groups["null_answer"].append(row)
    report = {}
    for name, group in groups.items():
        report[name] = {
            "n": len(group), **{key: mean(r[key] for r in group)
                                for key in ("hits_at_1", "exact_set_em", "f1")},
            "mean_updates": mean(r["updates"] for r in group),
            "self_correction_rate": mean(r["self_correction"] for r in group),
            **{flag + "_count": sum(r[flag] for r in group)
               for flag in ("initialized", "retrieved", "bound", "answered", "grounded_correct")},
            "mean_context_tokens_per_turn": sum(r["context_tokens"] for r in group)
                                            / sum(r["turns"] for r in group),
            "protocol_errors": sum(bool(r["error"]) for r in group),
            "truncated": sum(r["truncated"] for r in group),
        }
    return report


def _check_test_coverage(records, manifest):
    seen = {r["id"] for r in records}
    if (len(seen) != len(records) or len(seen) != manifest["scored"]
            or _id_digest(seen) != manifest["scored_ids_sha256"]
            or not seen.issuperset(manifest.get("excluded_ids", {}))):
        raise ValueError("Full evaluation requires every official ID exactly once")
    if "null_ids_sha256" in manifest:
        null_ids = {r["id"] for r in records if r.get("null_answer")}
        if _id_digest(null_ids) != manifest["null_ids_sha256"]:
            raise ValueError("Explicit null test cohort changed")


def dual_test_summary(records, manifest):
    """Both metrics share identical predictions, with exclusions based only on original IDs."""
    _check_test_coverage(records, manifest)
    excluded = manifest["excluded_ids"]
    clean = [r for r in records if r["id"] not in excluded]
    overlap = [r for r in records if r["id"] in excluded]
    return {"official": summarize(records), "clean": summarize(clean),
            "historical_overlap": summarize(overlap)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common_args(parser)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--domain", choices=("in", "ood"), default="in",
                        help="Label the evaluation domain relative to the trained checkpoint")
    parser.add_argument("--paraphrase", action="store_true")
    parser.add_argument("--ablation", choices=ABLATIONS, default="full")
    parser.add_argument("--sft-adapter", help="Unmodified SFT checkpoint for sft-only")
    parser.add_argument("--uniform-adapter", help="GRPO checkpoint trained with --curriculum uniform")
    parser.add_argument("--save-traces", action="store_true")
    parser.add_argument("--data-root", "--data_root", type=Path, default=STAGE)
    views = parser.add_mutually_exclusive_group()
    views.add_argument("--dual-test", "--dual_test", action="store_true",
                       help="Report official and historical-overlap-free metrics from the same predictions")
    views.add_argument("--build-test-manifest", action="store_true",
                       help="Freeze the original Temp-R1 overlap IDs in --output without inference")
    args = parser.parse_args()
    if args.dual_test or args.build_test_manifest:
        if (args.dataset not in TEST_SIZES or args.split != "test" or args.limit is not None
                or args.qa or args.paraphrase):
            parser.error("Dual reporting needs the unmodified full cron or multitq test split")
    if args.split == "dev" and args.dataset in TEST_SIZES:
        validation = args.data_root / f"{args.dataset}.dev.jsonl"
        if args.qa and args.qa.resolve() != validation.resolve():
            parser.error("Use the audited official validation subset of Dev600 for model selection")
        verify_lock(args.data_root, validation)
        args.qa = validation
    # OOD evaluation must work from the test graph and QA alone. No runtime
    # calibration on target training labels or test answers.
    if not args.calibration:
        args.calibration = Path(__file__).with_name("preflight.json")
    if args.build_test_manifest:
        manifest = historical_manifest(args.dataset)
        args.output.mkdir(parents=True, exist_ok=True)
        path = args.output / f"{args.dataset}.historical.json"
        path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in manifest.items() if k != "excluded_ids"}))
        return
    manifest = load_test_manifest(args.dataset) if args.dual_test else None
    full_test = args.split == "test" and args.limit is None and not args.qa
    if full_test and not manifest:
        counts = _test_counts(*official_test_ids(paths(args.dataset, "test")[1]))
    adapter = {"sft-only": args.sft_adapter, "no-reverse": args.uniform_adapter}.get(
        args.ablation, args.adapter)
    variant = prompt_variant(args.model, args.prompt_variant, adapter)
    engine, questions = inputs(args, paraphrase=args.paraphrase)
    model, tokenizer = load_model(args.model, args.device, adapter, precision=args.precision)
    policy = LocalPolicy(model, tokenizer, max_tokens=args.max_tokens, temperature=args.temperature)
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for qa in islice(questions, args.limit):
            row, episode = evaluate_one(engine, policy, qa, ablation=args.ablation,
                                        max_turns=args.max_turns, variant=variant)
            if manifest:
                row["historical_overlap"] = row["id"] in manifest["excluded_ids"]
            results.append(row)
            item = dict(row, messages=episode.messages) if args.save_traces else row
            print(json.dumps(item, ensure_ascii=False), file=stream, flush=True)
    if not results:
        raise ValueError("No questions found for this split")
    encoder = engine.grounder.entities.encoder
    report = {"dataset": args.dataset, "split": args.split, "domain": args.domain,
              "ablation": args.ablation, "model": args.model, "adapter": adapter,
              "precision": str(model.dtype), "prompt_variant": variant,
              "max_turns": args.max_turns, "max_tokens": args.max_tokens,
              "temperature": args.temperature, "query_device": str(encoder.device) if encoder else None,
              "grounding": "lexical" if args.lexical_only else args.e5}
    if manifest:
        report["test_counts"] = {k: v for k, v in manifest.items() if k != "excluded_ids"}
        report["test_views"] = dual_test_summary(results, manifest)
        report["summary"] = report["test_views"]["official"]
    else:
        if full_test:
            _check_test_coverage(results, counts)
            report["test_counts"] = counts
        report["summary"] = summarize(results)
    (args.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    if manifest:
        print(json.dumps({k: v["overall"] for k, v in report["test_views"].items()}))
    else:
        print(json.dumps(report["summary"]["overall"]))


if __name__ == "__main__":
    main()
