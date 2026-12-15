"""Online multi-turn GRPO using verl with a full BF16 policy or a LoRA adapter."""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from tempfile import TemporaryDirectory
from statistics import mean
from pathlib import Path
from collections import Counter

from .clean_splits import key
from .datasets import BASE, load_questions, load_facts, paths
from .hybrid_engine import HybridEngine
from .prompts import STUDENT_PROMPTS
from .train_sft import build_optimizer
from .zero_leakage_audit import GRPO_PLAN, STAGE, verify_lock
from .reward import score
from .rollout import LocalPolicy, check_checkpoint_dataset, common_args, load_model, rollout, prompt_variant


def _verl():
    if (BASE / "verl").is_dir() and str(BASE) not in sys.path:
        sys.path.insert(0, str(BASE))
    from verl.trainer.ppo import core_algos
    return core_algos


def hard_probability(step, steps, curriculum="reverse"):
    if not 1 <= step <= steps:
        raise ValueError("Step outside schedule")
    if curriculum == "uniform":
        return 0.5
    if curriculum != "reverse":
        raise ValueError("Unknown curriculum")
    return 1.0 if step <= steps * 0.40 else 0.70


def group_advantages(rewards):
    import torch
    if len(rewards) < 2:
        raise ValueError("A GRPO group requires at least two trajectories")
    if max(rewards) == min(rewards):
        return [0.] * len(rewards)
    scores = torch.tensor(rewards, dtype=torch.float32).view(-1, 1)
    # Python group IDs are important for the dictionary used in this verl version.
    advantages, _ = _verl().compute_grpo_outcome_advantage(
        scores, torch.ones_like(scores), index=[0] * len(rewards))
    return advantages[:, 0].tolist()


def _log_probs(model, turn, temperature):
    import torch
    import torch.nn.functional as F
    n = len(turn.completion)
    if not n:
        raise ValueError("Missing sampled action tokens")
    ids = torch.tensor([turn.prompt + turn.completion], device=model.device)
    # Only the sampled action is a policy decision. All previous context is masked.
    logits = model(input_ids=ids[:, :-1], use_cache=False, logits_to_keep=n).logits[:, -n:]
    targets = ids[0, -n:].to(logits.device)
    return -F.cross_entropy(logits[0].float() / temperature, targets, reduction="none")[None]


def update_batch(model, optimizer, groups, *, temperature=1., clip=0.2, beta=0.02,
                 passes=1, reference=None):
    """Accumulate equal-weight per-question losses before one optimizer step."""
    import torch
    active = []
    for episodes, rewards in groups:
        if len(episodes) != len(rewards):
            raise ValueError("Each trajectory requires one reward")
        advantages = group_advantages(rewards)
        if any(advantages):
            active.append((episodes, advantages))
    if not active:
        return {"loss": 0.0, "updated": False, "active_questions": 0}
    if beta and reference is None and not hasattr(model, "set_adapter"):
        raise ValueError("Full GRPO needs a frozen reference when KL is enabled")
    algo = _verl()
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    for episodes, advantages in active:
        for episode, advantage in zip(episodes, advantages, strict=True):
            if not episode.samples:
                raise ValueError("Empty rollout in active GRPO group")
            denominator = len(active) * len(episodes) * len(episode.samples) * passes
            for turn in episode.samples:
                # Policy weights stay fixed throughout this batch. Recompute the
                # old log probabilities just in time to keep only one turn on GPU.
                model.eval()
                with torch.no_grad():
                    old = _log_probs(model, turn, temperature)
                    ref = None
                    if beta and reference is not None:
                        ref = _log_probs(reference, turn, temperature)
                    elif beta:
                        model.set_adapter("reference")
                        try:
                            ref = _log_probs(model, turn, temperature)
                        finally:
                            model.set_adapter("default")
                model.train()
                for _ in range(passes):
                    logp = _log_probs(model, turn, temperature)
                    pg, _, _ = algo.compute_policy_loss(old, logp, torch.full_like(logp, advantage),
                                                        torch.ones_like(logp), clip)
                    if ref is not None:
                        pg = pg + beta * algo.kl_penalty(logp, ref, "low_var_kl").mean()
                    loss = pg / denominator
                    loss.backward()
                    total = total + loss.detach()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return {"loss": total.item(), "updated": True, "active_questions": len(active)}


def update_group(model, optimizer, episodes, rewards, **kwargs):
    """Compatibility entry point for a single question."""
    return update_batch(model, optimizer, [(episodes, rewards)], **kwargs)


def stage_counts(steps, curriculum="reverse", stage="both", batch_size=1):
    """Question counts. Split whole steps first so batches never straddle stages."""
    first_steps = (steps * 2 // 5) if stage == "both" else (steps if stage == "1" else 0)
    warmed = first_steps * batch_size
    mixed = (steps - first_steps) * batch_size
    hard = round(mixed * (0.5 if curriculum == "uniform" else 0.7))
    return warmed, hard, mixed - hard


def reverse_capacity(hard, easy):
    """Largest no-replacement budget when S1 is exactly the hard subset of S2."""
    lo, hi = 0, hard + easy
    while lo < hi:
        mid = (lo + hi + 1) // 2
        first, second, simple = stage_counts(mid)
        if first + second <= hard and simple <= easy:
            lo = mid
        else:
            hi = mid - 1
    return lo


def default_steps(root, dataset, curriculum, stage, *, batch_size=16, full_pool=False):
    steps = 500
    if full_pool:
        if curriculum != "reverse":
            raise ValueError("The audited full-pool plan requires the reverse curriculum")
        verify_lock(root, root / GRPO_PLAN, final=True)
        # The frozen plan predates batching. Its 'steps' field counts questions.
        capacity = json.loads((root / GRPO_PLAN).read_text())["datasets"][dataset]["steps"]
        steps = capacity // batch_size
    first, _, _ = stage_counts(steps)
    return {"1": first, "2": steps - first, "both": steps}[stage]


def schedule(root, dataset, steps, seed, curriculum="reverse", stage="both", hints=None, exclude=(),
             *, batch_size=16):
    """Read only the audited S1 and S2 manifests, sampling without replacement across stages."""
    if dataset not in ("cron", "multitq") or steps < 1 or batch_size < 1:
        raise ValueError("Strict GRPO requires MultiTQ or CRON and at least one step")
    if stage not in ("both", "1", "2"):
        raise ValueError("Invalid curriculum stage")
    rng = random.Random(seed)
    used = set(exclude)
    warmed, mixed_hard, mixed_easy = stage_counts(steps, curriculum, stage, batch_size)
    result = []
    for phase, count, hard in ((1, warmed, warmed), (2, mixed_hard + mixed_easy, mixed_hard)):
        if count == 0:
            continue
        path = root / "strict" / f"{dataset}.rl_s{phase}.jsonl"
        verify_lock(root, path, final=True)
        choices = {"hard": [], "easy": []}
        for qa in load_questions(path, split="train", hints=hints):
            if qa.qid not in used:
                choices[qa.difficulty].append(qa)
        if phase == 1 and choices["easy"]:
            raise ValueError("Untrusted stage 1 has an easy question")
        for pool in choices.values():
            rng.shuffle(pool)
        requested = ["hard"] * hard + ["easy"] * (count - hard)
        rng.shuffle(requested)
        for kind in requested:
            if not choices[kind]:
                raise ValueError(f"Insufficient distinct stage {phase} {kind} prompts. Reduce steps or batch size.")
            qa = choices[kind].pop()
            if qa.qid in used:
                raise ValueError("Duplicate question during curriculum")
            used.add(qa.qid)
            result.append((phase, qa))
    return result


def stage1_ids(checkpoint, dataset):
    """Recover every previous question, including groups with no update."""
    path = Path(checkpoint)
    trace = path / "training.jsonl"
    info = check_checkpoint_dataset(path, dataset)
    if not trace.is_file():
        if info.get("stage") in ("1", "both"):
            raise ValueError("Missing stage 1 training.jsonl for continuation")
        return set()
    if info.get("dataset") != dataset or info.get("stage") not in ("1", "both"):
        raise ValueError("Expected a matching stage 1 checkpoint for continuation")
    used = set()
    batches = 0
    with trace.open(encoding="utf-8") as stream:
        for batches, line in enumerate(stream, 1):
            row = json.loads(line)
            raw = row["question_ids"] if "question_ids" in row else [row["question_id"]]
            if not isinstance(raw, list) or not raw or any(qid is None for qid in raw):
                raise ValueError("Missing stage 1 question IDs")
            ids = [str(qid) for qid in raw]
            if (int(row.get("stage", 1)) != 1 or row.get("step", batches) != batches
                    or len(ids) != info.get("batch_size", len(ids))
                    or len(set(ids)) != len(ids) or not used.isdisjoint(ids)):
                raise ValueError("Invalid or duplicate stage 1 training IDs")
            used.update(ids)
    if not used or batches != info.get("steps", batches):
        raise ValueError("Incomplete stage 1 training log")
    return used


def schedule_summary(args, curriculum):
    questions = args.steps * args.batch_size
    rollouts = questions * args.group_size
    unique_ids = len({q.qid for _, q in curriculum})
    unique_questions = len({key({"question": q.question}) for _, q in curriculum})
    if not len(curriculum) == unique_ids == unique_questions == questions:
        raise ValueError("Wrong count or repeated ID or normalized question in GRPO schedule")
    stages = Counter(f"{stage}/{q.difficulty}" for stage, q in curriculum)
    expected = stage_counts(args.steps, args.curriculum, args.stage, args.batch_size)
    if tuple(stages[k] for k in ("1/hard", "2/hard", "2/easy")) != expected:
        raise ValueError("GRPO curriculum counts differ from the requested schedule")
    return {"dataset": args.dataset, "steps": args.steps, "batch_size": args.batch_size,
            "group_size": args.group_size, "total_questions": questions, "total_rollouts": rollouts,
            "unique_ids": unique_ids, "unique_questions": unique_questions, "stages": dict(stages),
            "questions": questions, "rollouts": rollouts, "max_turns": args.max_turns,
            "save_every": args.save_every, "full_pool": args.full_pool}


def save_checkpoint(model, tokenizer, output, metadata, *, intermediate=False):
    """Publish a step directory only after weights, tokenizer, log and metadata are complete."""
    def save(path):
        cached = model.config.use_cache
        try:
            model.config.use_cache = True
            if metadata["training"] == "full":
                model.save_pretrained(path, safe_serialization=True)
            else:
                model.save_pretrained(path, selected_adapters=["default"])
            tokenizer.save_pretrained(path)
            (path / "bilayer.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        finally:
            model.config.use_cache = cached

    if intermediate:
        target = output / f"step-{metadata['steps']}"
        with TemporaryDirectory(prefix=".saving-", dir=output) as temp:
            path = Path(temp)
            save(path)
            shutil.copyfile(output / "training.jsonl", path / "training.jsonl")
            path.rename(target)
    else:
        save(output)


def previous_batches(checkpoint, metadata, curriculum):
    """Validate a weight checkpoint against the exact prefix of the current schedule."""
    info = check_checkpoint_dataset(checkpoint, metadata["dataset"])
    for field in ("dataset", "training", "prompt_variant", "stage", "curriculum", "seed",
                  "planned_steps", "batch_size", "group_size", "max_turns"):
        if info.get(field) != metadata[field]:
            raise ValueError(f"Checkpoint does not match this run: {field}")
    with (checkpoint / "training.jsonl").open(encoding="utf-8") as stream:
        history = [json.loads(line) for line in stream]
    if not 0 < len(history) == info["steps"] < metadata["planned_steps"]:
        raise ValueError("Expected a completed intermediate checkpoint with a matching log")
    size = metadata["batch_size"]
    for i, row in enumerate(history):
        batch = curriculum[i * size:(i + 1) * size]
        if (row["step"] != i + 1 or row["stage"] != batch[0][0]
                or row["question_ids"] != [qa.qid for _, qa in batch]):
            raise ValueError("Checkpoint question IDs differ from the scheduled prefix")
    return history


def train_batches(args, curriculum, model, tokenizer, optimizer, engine, policy, reference, metadata, history):
    args.output.mkdir(parents=True, exist_ok=True)
    updates = sum(row["updated"] for row in history)
    with (args.output / "training.jsonl").open("x", encoding="utf-8") as trace:
        for row in history:
            print(json.dumps(row), file=trace)
        for step in range(len(history) + 1, args.steps + 1):
            offset = (step - 1) * args.batch_size
            batch = curriculum[offset:offset + args.batch_size]
            stage = batch[0][0]
            if len(batch) != args.batch_size or any(phase != stage for phase, _ in batch):
                raise ValueError("Incomplete or mixed-stage GRPO batch")
            groups = []
            for _, qa in batch:
                episodes = [rollout(engine, policy, qa.question, hint=qa.hint, max_turns=args.max_turns,
                                    system_prompt=STUDENT_PROMPTS[metadata["prompt_variant"]])
                            for _ in range(args.group_size)]
                rewards = [score(ep, qa.answers, kind=qa.kind, level=qa.level).total for ep in episodes]
                groups.append((episodes, rewards))
            update = update_batch(model, optimizer, groups, temperature=args.temperature, clip=args.clip,
                                  beta=args.kl, passes=args.passes, reference=reference)
            updates += int(update["updated"])
            row = {"step": step, "stage": stage, "curriculum": args.curriculum,
                   "batch_size": args.batch_size, "group_size": args.group_size,
                   "question_ids": [qa.qid for _, qa in batch],
                   "difficulties": [qa.difficulty for _, qa in batch],
                   "rewards": [rewards for _, rewards in groups],
                   "mean_reward": mean(r for _, rewards in groups for r in rewards), **update}
            print(json.dumps(row), file=trace, flush=True)
            print(json.dumps(row), flush=True)
            metadata.update(steps=step, current_stage=stage, updated_steps=updates,
                            total_questions=step * args.batch_size,
                            total_rollouts=step * args.batch_size * args.group_size)
            if args.save_every and step % args.save_every == 0:
                save_checkpoint(model, tokenizer, args.output, metadata, intermediate=True)
    save_checkpoint(model, tokenizer, args.output, metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common_args(parser, training=True)
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--steps", type=int, help="Number of batches (default 500, or 200/300 by stage)")
    budget.add_argument("--full-pool", action="store_true", help="Use complete batches up to the audited cap")
    parser.add_argument("--batch-size", "--batch_size", type=int, default=16, help="Questions per step")
    parser.add_argument("--group-size", "--group_size", type=int, choices=(6, 7, 8), default=8)
    parser.add_argument("--save-every", "--save_every", type=int, default=100,
                        help="Save weights and training log every N batches, 0 disables intermediate saves")
    parser.add_argument("--resume-from", type=Path,
                        help="Continue full weights from step-N with a fresh optimizer and the original SFT reference")
    parser.add_argument("--stage", choices=("both", "1", "2"), default="both")
    parser.add_argument("--curriculum", choices=("reverse", "uniform"), default="reverse")
    parser.add_argument("--data-root", "--data_root", type=Path, default=STAGE)
    parser.add_argument("--finetune", choices=("full", "lora"), default="full")
    parser.add_argument("--full-params", "--full_params", dest="finetune", action="store_const", const="full")
    parser.add_argument("--reference-model", type=str, help="Frozen SFT checkpoint for the KL term")
    parser.add_argument("--lr", type=float, default=2e-6)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--kl", type=float, default=0.02)
    parser.add_argument("--passes", type=int, default=1, help="Average N loss passes within a single update")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--check-data", action="store_true", help="Validate the strict schedule without training")
    args = parser.parse_args()
    full = args.finetune == "full"
    if args.qa or args.dataset not in ("cron", "multitq"):
        parser.error("GRPO only accepts the audited strict stage manifests through --data-root")
    if args.batch_size < 1 or args.save_every < 0:
        parser.error("Require --batch-size > 0 and --save-every >= 0")
    origin = {} if args.check_data else check_checkpoint_dataset(args.adapter or args.model, args.dataset)
    if args.steps is None:
        args.steps = default_steps(args.data_root, args.dataset, args.curriculum, args.stage,
                                   batch_size=args.batch_size, full_pool=args.full_pool)
    if full and args.adapter:
        parser.error("Use --model for a full SFT checkpoint")
    if args.resume_from and not full:
        parser.error("--resume-from requires a full checkpoint")
    if not full and not args.adapter:
        parser.error("LoRA GRPO needs a cold-start --adapter")
    if min(args.temperature, args.lr, args.steps, args.passes, args.max_turns, args.max_tokens) <= 0:
        parser.error("Training requires sampling and positive step counts")
    if args.kl < 0 or not 0 < args.clip < 1:
        parser.error("Invalid GRPO hyperparameters")
    calibration = args.calibration or Path(__file__).with_name("preflight.json")
    hints = json.loads(calibration.read_text())[args.dataset]["hints"]
    used = stage1_ids(args.adapter or args.model, args.dataset) if args.stage == "2" else set()
    curriculum = schedule(args.data_root, args.dataset, args.steps, args.seed, args.curriculum,
                          args.stage, hints, exclude=used, batch_size=args.batch_size)
    summary = schedule_summary(args, curriculum)
    variant = prompt_variant(args.model, args.prompt_variant, args.adapter)
    metadata = {"training": args.finetune, "prompt_variant": variant,
                "dataset": args.dataset, "sft_dataset": origin.get("sft_dataset"),
                "stage": args.stage, "planned_steps": args.steps, "curriculum": args.curriculum,
                "seed": args.seed, "batch_size": args.batch_size, "group_size": args.group_size,
                "max_turns": args.max_turns, "save_every": args.save_every}
    history = previous_batches(args.resume_from, metadata, curriculum) if args.resume_from else []
    if args.resume_from:
        summary["completed_steps"] = len(history)
        metadata["resumed_after_steps"] = len(history)
        metadata["optimizer_reinitialized"] = True
    print(json.dumps(summary), flush=True)
    if args.check_data:
        return
    if (args.output / "training.jsonl").exists():
        parser.error("Choose a new GRPO --output directory to preserve the existing training log")

    import torch
    torch.manual_seed(args.seed + len(history))
    _verl()  # Check the loss backend before allocating any model weights.
    engine = HybridEngine(load_facts(args.kg or paths(args.dataset, "train")[0]),
                          model_name=None if args.lexical_only else args.e5,
                          device=args.retriever_device)
    model, tokenizer = load_model(args.resume_from or args.model, args.device, args.adapter, train=True,
                                  full=full, precision=args.precision)
    reference = None
    if args.kl and full:
        reference, reference_tokens = load_model(args.reference_model or args.model, args.device,
                                                precision=args.precision)
        if reference_tokens.get_vocab() != tokenizer.get_vocab():
            raise ValueError("Reference and policy use different token vocabularies")
        reference.requires_grad_(False).eval()
    elif args.kl:
        model.load_adapter(args.adapter, adapter_name="reference", is_trainable=False)
        model.set_adapter("default")
    optimizer = build_optimizer(model, args.lr)
    policy = LocalPolicy(model, tokenizer, max_tokens=args.max_tokens, temperature=args.temperature)
    metadata["precision"] = str(model.dtype)
    train_batches(args, curriculum, model, tokenizer, optimizer, engine, policy, reference, metadata, history)


if __name__ == "__main__":
    main()
