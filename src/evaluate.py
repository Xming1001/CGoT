"""Greedy end-to-end CGoT evaluation on every official test question."""
import argparse
import json
from pathlib import Path

from agent import VERIFY
from data_io import EXPECTED, NAMES, test_rows
from metrics import Metrics, score
from runtime import checkpoint, environment, gpu, inputs, merged_model, output_dir, save


def evaluate(env, sampler, rows, dataset, batch_size, folder):
    metrics = Metrics()
    verifier_calls = 0
    temp = folder / "predictions.partial.jsonl"
    with temp.open("x", encoding="utf-8") as f:
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            questions = [r["question"] for r in batch]
            episodes = env.run(questions, lambda requests: sampler.respond(requests, False))
            if [e.question for e in episodes] != questions:
                raise RuntimeError("Lost or reordered predictions")
            for episode, row in zip(episodes, batch):
                item = score(episode.result(), row)
                verifier_calls += item["actions"].count(VERIFY)
                metrics.add(item)
                f.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
            f.flush()
            progress = metrics.report()["overall"]
            if start % (batch_size * 10) == 0:
                print(f'{dataset} {progress["n"]}/{len(rows)} Hits@1 {progress["hits_at_1"]:.4%}', flush=True)
    report = metrics.report()
    report["verifier_calls"] = verifier_calls
    size = (report["overall"]["n"], report.get("null_duration", {}).get("n", 0))
    if size != EXPECTED[dataset]:
        raise RuntimeError(f"Incomplete evaluation: {size}")
    temp.replace(folder / "predictions.jsonl")
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset", choices=NAMES)
    source = cli.add_mutually_exclusive_group()
    source.add_argument("--grpo-job", help="GRPO job ID. ICEWS loads the CRON job.")
    source.add_argument("--ckpt", type=Path, help="Full HF checkpoint, LoRA adapter or completed run")
    cli.add_argument("--out", type=Path)
    cli.add_argument("--generation-batch", type=int, default=32)
    cli.add_argument("--max-new-tokens", type=int, default=256)
    cli.add_argument("--no-verifier", action="store_true", help="Disable the CRON graph verifier at inference")
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if min(args.generation_batch, args.max_new_tokens) < 1:
        cli.error("Batch size and token limit must be positive")
    args.temperature = 1.0  # Argmax on the legal menu, greedy generation for DSL.
    ckpt = checkpoint(args, "grpo")
    use_verifier = args.dataset == "cron" and not args.no_verifier
    rows = test_rows(args.dataset)
    index = inputs(args.dataset, ckpt)
    print(f"{len(rows)} unique test IDs. Null durations: {EXPECTED[args.dataset][1]}", flush=True)
    print(f"CRON verifier enabled: {use_verifier}. Evaluation weights: BF16.", flush=True)
    if args.check:
        return
    from policy import Sampler
    device = gpu()
    folder = output_dir("eval", args)
    folder.mkdir(parents=True, exist_ok=False)
    model, tok = merged_model(ckpt, device, inference=True)
    sampler = Sampler(model, tok, device, args)
    env = environment(args.dataset, index, device, use_verifier=use_verifier)
    report = evaluate(env, sampler, rows, args.dataset, args.generation_batch, folder)
    save(folder / "metrics.json", {"dataset": args.dataset, "checkpoint": ckpt, "verifier_enabled": use_verifier,
                                   "model_dtype": str(model.dtype), **report})
    print(folder, report["overall"])


if __name__ == "__main__":
    main()
