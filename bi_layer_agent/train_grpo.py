"""Online multi-turn GRPO using verl with a full BF16 policy or a LoRA adapter."""
from __future__ import annotations

import argparse
import json
import random
import sys
from statistics import mean
from pathlib import Path
from collections import Counter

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


def update_group(model, optimizer, episodes, rewards, *, temperature=1., clip=0.2, beta=0.02,
                 passes=1, reference=None):
    import torch
    algo = _verl()
    advantages = group_advantages(rewards)
    if not any(advantages):
        return {"loss": 0.0, "updated": False}
    samples = []
    model.eval()
    with torch.no_grad():
        for episode, advantage in zip(episodes, advantages):
            for turn in episode.samples:
                old = _log_probs(model, turn, temperature)
                samples.append((turn, advantage, len(episode.samples), old.detach()))
        if beta and reference is not None:
            refs = [_log_probs(reference, turn, temperature).detach() for turn, *_ in samples]
        elif beta:
            if not hasattr(model, "set_adapter"):
                raise ValueError("Full GRPO needs a frozen reference when KL is enabled")
            model.set_adapter("reference")
            try:
                refs = [_log_probs(model, turn, temperature).detach() for turn, *_ in samples]
            finally:
                model.set_adapter("default")
        else:
            refs = [None] * len(samples)
    losses = []
    for _ in range(passes):
        optimizer.zero_grad(set_to_none=True)
        model.train()
        total = 0.0
        for (turn, advantage, length, old), ref in zip(samples, refs):
            logp = _log_probs(model, turn, temperature)
            pg, _, _ = algo.compute_policy_loss(old, logp, torch.full_like(logp, advantage),
                                                torch.ones_like(logp), clip)
            if ref is not None:
                pg = pg + beta * algo.kl_penalty(logp, ref, "low_var_kl").mean()
            # Each trajectory has equal weight irrespective of its number of decisions.
            loss = pg / (len(episodes) * length)
            loss.backward()
            total += loss.detach().item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        losses.append(total)
    return {"loss": mean(losses), "updated": True}


def stage_counts(steps, curriculum="reverse", stage="both"):
    """Return first-stage hard, second-stage hard and second-stage easy counts."""
    warmed = (steps * 2 // 5) if stage == "both" else (steps if stage == "1" else 0)
    mixed = steps - warmed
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


def default_steps(root, dataset, curriculum, stage):
    # The original fixed Temp-R1 manifests keep their original 300-step schedule.
    report = json.loads((root / "zero_leakage_audit.json").read_text())
    if GRPO_PLAN not in report["files"] or curriculum != "reverse":
        return 300
    verify_lock(root, root / GRPO_PLAN, final=True)
    steps = json.loads((root / GRPO_PLAN).read_text())["datasets"][dataset]["steps"]
    first, _, _ = stage_counts(steps)
    return {"1": first, "2": steps - first, "both": steps}[stage]


def schedule(root, dataset, steps, seed, curriculum="reverse", stage="both", hints=None, exclude=()):
    """Read only the audited S1 and S2 manifests, sampling without replacement across stages."""
    if dataset not in ("cron", "multitq") or steps < 1:
        raise ValueError("Strict GRPO requires MultiTQ or CRON and at least one step")
    if stage not in ("both", "1", "2"):
        raise ValueError("Invalid curriculum stage")
    rng = random.Random(seed)
    used = set(exclude)
    warmed, mixed_hard, mixed_easy = stage_counts(steps, curriculum, stage)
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
                raise ValueError(f"Insufficient distinct strict stage {phase} {kind} prompts. Reduce --steps.")
            qa = choices[kind].pop()
            if qa.qid in used:
                raise ValueError("Duplicate question during curriculum")
            used.add(qa.qid)
            result.append((phase, qa))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common_args(parser, training=True)
    parser.add_argument("--steps", type=int, help="Override the audited plan (legacy default: 300)")
    parser.add_argument("--group-size", "--group_size", type=int, choices=(6, 7, 8), default=8)
    parser.add_argument("--stage", choices=("both", "1", "2"), default="both")
    parser.add_argument("--curriculum", choices=("reverse", "uniform"), default="reverse")
    parser.add_argument("--data-root", "--data_root", type=Path, default=STAGE)
    parser.add_argument("--finetune", choices=("full", "lora"), default="full")
    parser.add_argument("--full-params", "--full_params", dest="finetune", action="store_const", const="full")
    parser.add_argument("--reference-model", type=str, help="Frozen SFT checkpoint for the KL term")
    parser.add_argument("--lr", type=float, default=2e-6)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--kl", type=float, default=0.02)
    parser.add_argument("--passes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--check-data", action="store_true", help="Validate the strict schedule without training")
    args = parser.parse_args()
    full = args.finetune == "full"
    if args.qa or args.dataset not in ("cron", "multitq"):
        parser.error("GRPO only accepts the audited strict stage manifests through --data-root")
    origin = {} if args.check_data else check_checkpoint_dataset(args.adapter or args.model, args.dataset)
    if args.steps is None:
        args.steps = default_steps(args.data_root, args.dataset, args.curriculum, args.stage)
    if full and args.adapter:
        parser.error("Use --model for a full SFT checkpoint")
    if not full and not args.adapter:
        parser.error("LoRA GRPO needs a cold-start --adapter")
    if min(args.temperature, args.lr, args.steps, args.passes, args.max_turns, args.max_tokens) <= 0:
        parser.error("Training requires sampling and positive step counts")
    if args.kl < 0 or not 0 < args.clip < 1:
        parser.error("Invalid GRPO hyperparameters")
    calibration = args.calibration or Path(__file__).with_name("preflight.json")
    hints = json.loads(calibration.read_text())[args.dataset]["hints"]
    used = set()
    if args.stage == "2":
        warm = Path(args.adapter or args.model)
        if (warm / "training.jsonl").exists():
            previous = json.loads((warm / "bilayer.json").read_text())
            if previous.get("dataset") != args.dataset or previous.get("stage") != "1":
                parser.error("Expected a matching stage 1 checkpoint for continuation")
            with (warm / "training.jsonl").open() as stream:
                used = {json.loads(line)["question_id"] for line in stream}
    curriculum = schedule(args.data_root, args.dataset, args.steps, args.seed, args.curriculum,
                          args.stage, hints, exclude=used)
    summary = {"dataset": args.dataset, "questions": len(curriculum), "stages": dict(Counter(
        f"{stage}/{q.difficulty}" for stage, q in curriculum)), "group_size": args.group_size,
        "rollouts": len(curriculum) * args.group_size, "max_turns": args.max_turns}
    if args.check_data:
        from .clean_splits import key
        summary["unique_ids"] = len({q.qid for _, q in curriculum})
        summary["unique_questions"] = len({key({"question": q.question}) for _, q in curriculum})
        if not summary["unique_ids"] == summary["unique_questions"] == args.steps:
            raise ValueError("Repeated ID or normalized question in GRPO schedule")
    print(json.dumps(summary), flush=True)
    if args.check_data:
        return

    import torch
    torch.manual_seed(args.seed)
    _verl()  # Check the loss backend before allocating any model weights.
    variant = prompt_variant(args.model, args.prompt_variant, args.adapter)
    engine = HybridEngine(load_facts(args.kg or paths(args.dataset, "train")[0]),
                          model_name=None if args.lexical_only else args.e5,
                          device=args.retriever_device)
    model, tokenizer = load_model(args.model, args.device, args.adapter, train=True,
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
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "training.jsonl").open("w", encoding="utf-8") as trace:
        for step, (stage, qa) in enumerate(curriculum, 1):
            group = [rollout(engine, policy, qa.question, hint=qa.hint, max_turns=args.max_turns,
                             system_prompt=STUDENT_PROMPTS[variant]) for _ in range(args.group_size)]
            rewards = [score(ep, qa.answers, kind=qa.kind, level=qa.level).total for ep in group]
            update = update_group(model, optimizer, group, rewards, temperature=args.temperature,
                                  clip=args.clip, beta=args.kl, passes=args.passes, reference=reference)
            row = {"step": step, "stage": stage, "curriculum": args.curriculum, "difficulty": qa.difficulty,
                   "question_id": qa.qid, "rewards": rewards, **update}
            print(json.dumps(row), file=trace, flush=True)
            print(json.dumps(row), flush=True)
    model.config.use_cache = True
    if full:
        model.save_pretrained(args.output, safe_serialization=True)
    else:
        model.save_pretrained(args.output, selected_adapters=["default"])
    tokenizer.save_pretrained(args.output)
    (args.output / "bilayer.json").write_text(json.dumps({
        "training": args.finetune, "precision": str(model.dtype), "prompt_variant": variant,
        "dataset": args.dataset, "sft_dataset": origin.get("sft_dataset"),
        "stage": args.stage, "steps": args.steps,
        "group_size": args.group_size, "max_turns": args.max_turns}, indent=2) + "\n")


if __name__ == "__main__":
    main()
