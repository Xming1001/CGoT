"""Full-parameter GRPO over CGoT trajectories on a single node."""
import argparse
import json
import math
import os
from collections import Counter
from datetime import timedelta
from pathlib import Path

from data_io import SEED, schedule
from metrics import Metrics, score
from runtime import (
    checkpoint,
    environment,
    frozen_bf16,
    gpu,
    inputs,
    merged_model,
    model_files,
    output_dir,
    save,
)


def arguments():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    cli.add_argument("dataset", choices=("multitq", "cron"))
    source = cli.add_mutually_exclusive_group()
    source.add_argument("--sft-job", help="SFT job ID for this dataset")
    source.add_argument("--ckpt", type=Path, help="SFT adapter or merged SFT model")
    cli.add_argument("--out", type=Path)
    cli.add_argument("--steps", type=int, default=300)
    cli.add_argument("--save-every", type=int, default=100)
    cli.add_argument("--questions", type=int, default=16, help="Global questions per sampling step")
    cli.add_argument("--rollouts", type=int, default=12, help="Independent trajectories per question")
    cli.add_argument("--generation-batch", type=int, default=32)
    cli.add_argument("--micro-batch", type=int, default=4)
    cli.add_argument("--max-new-tokens", type=int, default=256)
    cli.add_argument("--passes", type=int, default=1)
    cli.add_argument("--temperature", type=float, default=1.0)
    cli.add_argument("--lr", type=float, default=5e-7)
    cli.add_argument("--clip", type=float, default=0.2)
    cli.add_argument("--kl", type=float, default=0.02)
    cli.add_argument("--extra-cost", type=float, default=0.05, help="Penalty per excess step")
    cli.add_argument("--seed", type=int, default=SEED)
    cli.add_argument("--check", action="store_true", help="Read local inputs and validate the entire schedule on CPU")
    args = cli.parse_args()
    if min(args.steps, args.save_every, args.questions, args.generation_batch, args.micro_batch,
           args.max_new_tokens, args.passes) < 1 or args.rollouts < 2:
        cli.error("All counts must be positive. Use at least two rollouts per question.")
    if not (0 < args.temperature <= 2 and 0 < args.lr < 1 and 0 < args.clip < 1
            and 0 <= args.kl < 1 and 0 <= args.extra_cost < 0.25):
        cli.error("Invalid GRPO parameters")
    args.rank = int(os.getenv("RANK", "0"))
    args.world = int(os.getenv("WORLD_SIZE", "1"))
    if args.world < 1 or args.questions % args.world:
        cli.error("GPUs must divide the global question count")
    return args


def collect(env, sampler, rows, count):
    """Only questions enter the environment. Labels are used after all decisions."""
    from policy import advantages
    args = sampler.args
    questions = [r["question"] for r in rows for _ in range(count)]
    eps = env.run(questions, lambda requests: sampler.respond(requests, count > 1))
    if [ep.question for ep in eps] != questions:
        raise RuntimeError("Lost or reordered trajectory")
    samples, trainable = [], []
    for i, row in enumerate(rows):
        group = eps[i * count:(i + 1) * count]
        results = [score(ep.result(), row, args.extra_cost) for ep in group]
        # Never give a positive advantage to a fast failure in an all-failure group.
        if count > 1 and any(r["success"] for r in results):
            for j, advantage in advantages([r["reward"] for r in results], count):
                trainable.append((group[j], advantage))
        for r in results:
            samples.append({k: v for k, v in r.items() if k not in ("graph", "programs", "actions")})
    return samples, trainable


def aggregate(local, expected):
    import torch.distributed as dist
    rows = local
    if dist.is_initialized():
        parts = [None] * dist.get_world_size()
        dist.all_gather_object(parts, local)
        rows = [r for part in parts for r in part]
    if Counter(r["id"] for r in rows) != expected:
        raise RuntimeError("Missing, repeated or misplaced rollout group")
    metrics = Metrics()
    for row in rows:
        metrics.add(row)
    return metrics.report()


def validate(env, sampler, dev):
    args = sampler.args
    local = dev[args.rank::args.world]
    scores = []
    for i in range(0, len(local), args.generation_batch):
        rows, _ = collect(env, sampler, local[i:i + args.generation_batch], 1)
        scores.extend(rows)
    return aggregate(scores, Counter(r["id"] for r in dev))


def full_policy(model):
    import torch
    model.float().requires_grad_(True)
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.
    model.eval()
    params = list(model.parameters())
    if not params or any(not p.requires_grad or p.dtype != torch.float32 for p in params):
        raise RuntimeError("The entire policy must train with FP32 master parameters")
    reference = frozen_bf16(model)
    if any(p.requires_grad or p.dtype != torch.bfloat16 for p in reference.parameters()):
        raise RuntimeError("The KL reference must be frozen in BF16")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return params, reference


def matches_reference(params, reference):
    """Compare actual inference weights. An FP32/BF16 rounding gap is not an update."""
    import torch
    ref = list(reference.parameters())
    return len(params) == len(ref) and all(torch.equal(p.detach().bfloat16(), r) for p, r in zip(params, ref))


def preflight(env, sampler, params, reference, train):
    """Verify both generation heads, SFT anchor equivalence and finite gradients before updating."""
    import torch

    from policy import amp, batches, logps, snapshot
    if not matches_reference(params, reference):
        raise RuntimeError("KL reference differs from the initial SFT policy cast to BF16")
    questions = [r["question"] for r in train[:3]]
    episodes = env.run(questions, lambda req: sampler.respond(req, False))
    probe = batches([(e, 1.) for e in episodes], sampler.pad, sampler.args.micro_batch, sampler.device)
    snapshot(sampler.model, reference, probe, sampler.args.temperature)
    sampler.model.train()
    norms = Counter()
    max_logp_delta = 0.
    for rec in probe:
        b = rec.batch
        # The FP32 master policy uses autocast. Its residual stream can differ
        # from a native BF16 forward even with identical rounded weights.
        delta = (b.old - b.reference)[b.response_mask.bool()]
        if not torch.isfinite(delta).all():
            raise FloatingPointError("Non-finite initial policy or reference log probability")
        max_logp_delta = max(max_logp_delta, float(delta.abs().max()))
        sampler.model.zero_grad(set_to_none=True)
        with amp(sampler.device):
            values = logps(sampler.model, rec, sampler.args.temperature)
            loss = -(values * b.response_mask).sum() / b.response_mask.sum()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        norms["action" if rec.turns[0].allowed else "dsl"] += float(norm)
    sampler.model.zero_grad(set_to_none=True)
    sampler.model.eval()
    if not (norms["dsl"] > 0 and norms["action"] > 0):
        raise RuntimeError("No gradient for DSL or action tokens")
    return {"grad_norm_sums": norms, "trainable_parameters": sum(p.numel() for p in params),
            "reference_dtype": str(next(reference.parameters()).dtype), "max_initial_logp_delta": max_logp_delta,
            "reference_trainable_parameters": sum(p.numel() for p in reference.parameters() if p.requires_grad)}


def train_loop(args, env, sampler, params, reference, train, dev, folder):
    import torch
    import torch.distributed as dist

    from policy import update

    initial = validate(env, sampler, dev)
    if args.rank == 0:
        save(folder / "dev-0.json", initial)
        print("SFT baseline", initial["overall"], flush=True)
    optimizer = torch.optim.AdamW(params, lr=args.lr, betas=(.9, .95), weight_decay=0., foreach=False)
    updates, signal_steps, history = 0, 0, []
    for step in range(1, args.steps + 1):
        panel = train[(step - 1) * args.questions:step * args.questions]
        local = panel[args.rank::args.world]
        records, examples = collect(env, sampler, local, args.rollouts)
        metrics = aggregate(records, Counter({r["id"]: args.rollouts for r in panel}))
        lr = args.lr * min((signal_steps + 1) / 8, 1.) * (.55 + .45 * math.cos(math.pi * (step - 1) / args.steps))
        for group in optimizer.param_groups:
            group["lr"] = lr
        learning = update(sampler.model, reference, params, optimizer, examples, sampler)
        updates += learning["updates"]
        signal_steps += int(learning["updates"] > 0)
        del examples
        if args.rank == 0:
            report = {"step": step, "lr": lr, "updates_so_far": updates, "train": metrics["overall"],
                      "peak_gib": torch.cuda.max_memory_allocated(sampler.device) / 2**30, **learning}
            with (folder / "training.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps(report, allow_nan=False) + "\n")
            print(f'{step}/{args.steps}: {learning["active_trajectories"] // args.rollouts} informative groups, '
                  f'{updates} updates, {report["peak_gib"]:.1f} GiB peak', flush=True)
        if step % args.save_every and step != args.steps:
            continue
        if not updates:
            if step == args.steps:
                raise RuntimeError("No informative trajectory groups. No GRPO checkpoint produced.")
            continue
        scores = validate(env, sampler, dev)
        if args.rank == 0:
            path = folder / f"checkpoint-{step}"
            sampler.model.save_pretrained(path, safe_serialization=True, max_shard_size="4GB")
            sampler.tokenizer.save_pretrained(path)
            model_files(path)
            save(folder / f"dev-{step}.json", scores)
            history.append({"checkpoint": path.name, "step": step, **scores["overall"]})
            print("Dev", scores["overall"], flush=True)
        if dist.is_initialized():
            dist.barrier()
    if args.rank == 0:
        if matches_reference(params, reference):
            raise RuntimeError("Policy did not change at BF16 inference precision after optimization")
        best = max(history, key=lambda r: (r["hits"], r["exact"]))
        save(folder / "best.json", {"dataset": args.dataset, **best, "updates": updates,
                                    "sft_hits": initial["overall"]["hits"],
                                    "beats_sft": best["hits"] > initial["overall"]["hits"]})
        print("Best GRPO checkpoint", folder / best["checkpoint"], flush=True)


def main():
    args = arguments()
    ckpt = checkpoint(args, "sft")
    train, dev = schedule(args.dataset, args.steps, args.questions, args.seed)
    index = inputs(args.dataset, ckpt)
    print(f"{len(train)} train questions, {len(train) * args.rollouts} trajectories, {len(dev)} dev. "
          f"Train counts: {dict(Counter(r['level'] for r in train))}", flush=True)
    if args.check:
        return

    import torch
    import torch.distributed as dist

    from policy import Sampler

    device = gpu()
    if args.world > 1:
        dist.init_process_group("nccl", timeout=timedelta(minutes=90))
    try:
        folder = output_dir("grpo", args)
        if args.rank == 0:
            folder.mkdir(parents=True, exist_ok=False)
            save(folder / "config.json", {**vars(args), "sft": ckpt, "tuning": "full"})
        if dist.is_initialized():
            dist.barrier()
        torch.manual_seed(args.seed)
        model, tok = merged_model(ckpt, device)
        params, reference = full_policy(model)
        sampler = Sampler(model, tok, device, args)
        env = environment(args.dataset, index, device)
        checks = preflight(env, sampler, params, reference, train)
        if args.rank == 0:
            print("Full-parameter preflight", checks, flush=True)
            save(folder / "preflight.json", checks)
        torch.manual_seed(args.seed + args.rank)
        train_loop(args, env, sampler, params, reference, train, dev, folder)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
