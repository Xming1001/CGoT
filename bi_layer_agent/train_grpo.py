"""Online multi-turn GRPO using verl with a full BF16 policy or a LoRA adapter."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import dataclass, replace
import json
import random
import shutil
import sys
from time import perf_counter
from tempfile import TemporaryDirectory
from statistics import mean, stdev
from pathlib import Path
from collections import Counter

from .clean_splits import fingerprint, jsonlines, key
from .datasets import BASE, load_questions, load_facts, paths
from .hybrid_engine import HybridEngine
from .prompts import PROTOCOL, STUDENT_PROMPTS
from .train_sft import build_optimizer
from .zero_leakage_audit import GRPO_PLAN, STAGE, digest, verify_lock
from .reward import REWARD_PROFILES, is_refusal, parse_answer, score
from .rollout import LocalPolicy, check_checkpoint_dataset, common_args, load_model, rollout_batch, prompt_variant
from .vllm_policy import VllmPolicy, select_backend, vllm_api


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
    """Center one question's rewards without amplifying tiny process-score gaps."""
    if len(rewards) < 2:
        raise ValueError("A GRPO group requires at least two trajectories")
    if max(rewards) == min(rewards):
        return [0.] * len(rewards)
    center = mean(rewards)
    scale = max(stdev(rewards), 0.25)
    return [(reward - center) / scale for reward in rewards]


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


@dataclass
class ActionSequence:
    ids: list[int]
    # Half-open target token ranges, excluding all prompts and observations.
    actions: list[tuple[int, int]]
    advantage: float
    turn_weight: float


def _sequences(groups, passes):
    active = []
    for episodes, rewards in groups:
        if len(episodes) != len(rewards):
            raise ValueError("Each trajectory requires one reward")
        advantages = group_advantages(rewards)
        if not any(advantages):
            continue
        trajectories = []
        for episode, advantage in zip(episodes, advantages, strict=True):
            if not episode.samples:
                raise ValueError("Empty rollout in active GRPO group")
            # Repair attempts remain in later prompts, but have neither policy
            # nor KL targets. Count only turns with loss in the per-turn mean.
            turns = [t for t in episode.samples if not getattr(t, "soft_error", False)
                     and (t.completion or not getattr(episode, "error", None))]
            if turns:
                trajectories.append((turns, advantage))
        if trajectories:
            active.append(trajectories)
    sequences = []
    for trajectories in active:
        for turns, advantage in trajectories:
            weight = 1.0 / (len(active) * len(trajectories) * len(turns) * passes)
            seq = None
            for turn in turns:
                if not turn.prompt or not turn.completion:
                    raise ValueError("Missing sampled prompt or action tokens")
                # Only combine exact prefixes. A non-additive chat template or a
                # legacy trace may change earlier IDs, requiring a new sequence.
                if seq is None or turn.prompt[:len(seq.ids)] != seq.ids:
                    seq = ActionSequence([], [], advantage, weight)
                    sequences.append(seq)
                seq.ids = turn.prompt + turn.completion
                seq.actions.append((len(turn.prompt), len(seq.ids)))
    sequences.sort(key=lambda s: len(s.ids))
    return sequences, len(active)


def _action_tensors(batch, device):
    """Right padding never precedes a supervised token. Gather causal positions t-1."""
    import torch
    width = max(len(s.ids) for s in batch) - 1
    inputs, valid, row, pos, targets, adv, weights = [], [], [], [], [], [], []
    for i, seq in enumerate(batch):
        n = len(seq.ids) - 1
        inputs.append(seq.ids[:-1] + [0] * (width - n))
        valid.append([1] * n + [0] * (width - n))
        for start, end in seq.actions:
            size = end - start
            row.extend([i] * size)
            pos.extend(range(start - 1, end - 1))
            targets.extend(seq.ids[start:end])
            adv.extend([seq.advantage] * size)
            weights.extend([seq.turn_weight / size] * size)
    x, mask = torch.tensor([inputs, valid], dtype=torch.long, device=device).unbind()
    row, pos, targets = torch.tensor([row, pos, targets], dtype=torch.long, device=device).unbind()
    adv, weights = torch.tensor([adv, weights], dtype=torch.float32, device=device).unbind()
    return x, mask, row, pos, targets, adv, weights


def _action_log_probs(model, tensors, temperature):
    """Run the decoder once per microbatch. Project only the chosen action positions."""
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    x, mask, rows, positions, targets, _, _ = tensors
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    family = getattr(getattr(base, "config", None), "model_type", "")
    if family in ("llama", "qwen2", "qwen3"):
        # These CausalLM classes apply an unmodified linear head after the decoder.
        states = base.model(input_ids=x, attention_mask=mask, use_cache=False,
                            return_dict=True).last_hidden_state[rows, positions]

        def project(h, y):
            return -F.cross_entropy(base.lm_head(h).float() / temperature, y, reduction="none")

        # Checkpoint large vocabulary projections to bound retained activations.
        chunk = 512
        if len(targets) <= chunk:
            return project(states, targets)
        return torch.cat([
            checkpoint(project, h, y, use_reentrant=False) if torch.is_grad_enabled() else project(h, y)
            for h, y in zip(states.split(chunk), targets.split(chunk), strict=True)
        ])
    # Generic causal-LM fallback. Padding is on the right, after every action.
    logits = model(input_ids=x, use_cache=False, logits_to_keep=x.shape[1]).logits
    return -F.cross_entropy(logits[rows, positions].float() / temperature, targets, reduction="none")


def _frozen_log_probs(model, sequences, batch_size, temperature):
    import torch
    model.eval()
    with torch.no_grad():
        return torch.cat([_action_log_probs(model, _action_tensors(sequences[i:i+batch_size], model.device),
                                             temperature)
                          for i in range(0, len(sequences), batch_size)])


def _stochastic_training(model):
    import torch
    return (bool(getattr(getattr(model, "config", None), "attention_dropout", 0))
            or any(isinstance(m, torch.nn.Dropout) and m.p > 0 for m in model.modules()))


def update_batch(model, optimizer, groups, *, temperature=1., clip=0.2, beta=0.02,
                 passes=1, reference=None, micro_batch_size=4, ref_batch_size=8):
    """One clipped optimizer update, preserving per-group, trajectory and turn weights."""
    import torch
    if min(passes, micro_batch_size, ref_batch_size, temperature) <= 0:
        raise ValueError("Positive passes, microbatch sizes and temperature are required")
    sequences, active = _sequences(groups, passes)
    if not sequences:
        return {"loss": 0.0, "updated": False, "active_questions": 0}
    algo = _verl()
    optimizer.zero_grad(set_to_none=True)
    refs = None
    if beta:
        if reference is not None:
            refs = _frozen_log_probs(reference, sequences, ref_batch_size, temperature)
        elif hasattr(model, "set_adapter"):
            model.set_adapter("reference")
            try:
                refs = _frozen_log_probs(model, sequences, ref_batch_size, temperature)
            finally:
                model.set_adapter("default")
        else:
            raise ValueError("Full GRPO needs a frozen reference when KL is enabled")
    # With dropout enabled the eval-policy logits differ from training logits.
    olds = (_frozen_log_probs(model, sequences, micro_batch_size, temperature)
            if passes != 1 or _stochastic_training(model) else None)
    model.train()
    total = 0.0
    offset = 0
    for i in range(0, len(sequences), micro_batch_size):
        batch = sequences[i:i+micro_batch_size]
        tensors = _action_tensors(batch, model.device)
        advantages, weights = tensors[-2:]
        span = slice(offset, offset + len(weights))
        offset = span.stop
        for _ in range(passes):
            logp = _action_log_probs(model, tensors, temperature)
            old = logp.detach() if olds is None else olds[span]
            # verl's masked_mean divides by sum(mask). Restore the weight of this
            # microbatch so a short final batch cannot overweight its trajectories.
            pg, _, _ = algo.compute_policy_loss(old, logp, advantages, weights, clip)
            loss = pg * weights.sum()
            if refs is not None:
                loss = loss + beta * (algo.kl_penalty(logp, refs[span], "low_var_kl") * weights).sum()
            loss.backward()
            total = total + loss.detach()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return {"loss": total.item(), "updated": True, "active_questions": active}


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


def _refusal_pool(root, folder, seed, hints):
    """Keep the supplement and its parents separate from all direct train draws."""
    from .rl_refusal import verify
    verify(root, folder)
    records = list(jsonlines(folder / "cron.jsonl"))
    parents = {r["id"]: {str(p["id"]) for p in r["source"]["parents"]} for r in records}
    proofs = {row["id"]: tuple(sorted(row["events"])) for row in jsonlines(folder / "proofs.jsonl")}
    grouped = {(level, op): [] for level in ("medium", "complex") for op in ("intersection", "union")}
    for qa in load_questions(folder / "cron.jsonl", split="train", hints=hints):
        if qa.answers != ["No Answer"] or qa.difficulty != "hard":
            raise ValueError("Invalid refusal manifest")
        grouped[qa.level, qa.kind].append(replace(qa, required_events=proofs[qa.qid]))
    if any(len(items) != 40 for items in grouped.values()) or len(proofs) != 160:
        raise ValueError("Expected 40 verified refusals in each of four buckets")
    rng = random.Random(seed)
    for items in grouped.values():
        rng.shuffle(items)
    return grouped, parents


def _refusal_targets(first, second):
    """Take 0.5% of the total, rounding down once, then apportion by stage size."""
    total = first + second
    quota = total // 200
    warm = round(quota * first / total)
    return warm, quota - warm


def _draw_refusals(grouped, parents, prior, used, count, rng):
    """Prefer disjoint KG witnesses and keep earlier-stage events out of continuation."""
    previous_events = {e for pool in grouped.values() for q in pool
                       if q.qid in prior for e in q.required_events}
    pools = [[q for q in pool if q.qid not in prior and parents[q.qid].isdisjoint(prior)
              and previous_events.isdisjoint(q.required_events)] for pool in grouped.values()]
    size = sum(map(len, pools))
    if size < count:
        raise ValueError(f"0.5% requires {count} independent refusals, only {size} remain after "
                         "excluding prior questions, events and parents. Reduce the budget "
                         "or select --rl-source official.")
    conflicts = {q.qid: len(parents[q.qid] & used) for pool in pools for q in pool}
    # Seeded restarts avoid committing to an early choice that forces a later
    # event collision. Round-robin draws balance the four audited buckets.
    best, best_cost = [], None
    for _ in range(32):
        working = [pool.copy() for pool in pools]
        selected, seen = [], set()
        while len(selected) < count:
            cycle = [pool for pool in working if pool]
            rng.shuffle(cycle)
            for pool in cycle[:count - len(selected)]:
                q = min(pool, key=lambda x: (sum(e in seen for e in x.required_events),
                                             conflicts[x.qid], rng.random()))
                pool.remove(q)
                selected.append(q)
                seen.update(q.required_events)
        cost = (sum(len(q.required_events) for q in selected) - len(seen),
                sum(conflicts[q.qid] for q in selected))
        if best_cost is None or cost < best_cost:
            best, best_cost = selected, cost
        if cost == (0, 0):
            break
    return best


def _balance_intervals(plan, targets, spares, used, blocked, rng):
    """Top up positive interval examples from official hard spares, never trim positives."""
    positive = Counter(phase for phase, q in plan
                       if q.kind in ("intersection", "union") and not is_refusal(q.answers))
    need = sum(targets) - sum(positive.values())
    for phase in sorted(spares, key=lambda p: positive[p] - targets[p - 1]):
        if need <= 0:
            break
        slots = [i for i, (p, q) in enumerate(plan)
                 if phase == p and q.difficulty == "hard" and q.kind not in ("intersection", "union")]
        rng.shuffle(slots)
        candidates = [q for q in spares[phase] if q.kind in ("intersection", "union")
                      and not is_refusal(q.answers) and q.qid not in used and q.qid not in blocked]
        counts = Counter(q.kind for p, q in plan if p == phase and not is_refusal(q.answers))
        for index in slots[:min(need, len(candidates))]:
            replacement = min(candidates, key=lambda q: counts[q.kind])
            candidates.remove(replacement)
            counts[replacement.kind] += 1
            plan[index] = (phase, replacement)
            used.add(replacement.qid)
            need -= 1


def _mix_refusals(plan, grouped, parents, prior, spares, seed, batch_size):
    """Distribute independently audited hard refusals over the two stages."""
    rng = random.Random(seed)
    first = sum(p == 1 for p, _ in plan)
    targets = _refusal_targets(first, len(plan) - first)
    previous = prior.intersection(parents)
    if any(not parents[qid].isdisjoint(prior) for qid in previous):
        raise ValueError("A previous stage used a refusal and its physical parent")
    used = prior.union(q.qid for _, q in plan)
    available = _draw_refusals(grouped, parents, prior, used, sum(targets), rng)

    # A standalone stage 1 must keep the other candidates available for stage 2.
    reserve = set(parents) if first == len(plan) else previous.union(q.qid for q in available)
    blocked = {p for qid in reserve for p in parents[qid]}
    cursor = 0
    for phase, target in enumerate(targets, 1):
        start, end = (0, first) if phase == 1 else (first, len(plan))
        if start == end:
            continue
        hard = [i for i in range(start, end) if plan[i][1].difficulty == "hard"]
        slots = [i for i in hard if plan[i][1].kind not in ("intersection", "union")]
        if len(slots) < target:
            raise ValueError(f"Not enough non-interval hard questions for stage {phase} refusals")
        rng.shuffle(slots)
        batches = {}
        for i in slots:
            batches.setdefault((i - start) // batch_size, []).append(i)
        # Prefer removing a donor directly. Retain the official ordering elsewhere.
        for indices in batches.values():
            indices.sort(key=lambda i: plan[i][1].qid in blocked)
        visits = Counter()
        steps = (end - start) // batch_size
        for j in range(target):
            ideal = (2 * j + 1) * steps // (2 * target)
            batch = min(batches, key=lambda k: (visits[k], abs(k - ideal)))
            visits[batch] += 1
            index = batches[batch].pop()
            if not batches[batch]:
                del batches[batch]
            plan[index] = (phase, available[cursor])
            cursor += 1

        # Replace any remaining parents using same-stage hard spares. Reserving
        # before the shuffle would change unrelated official draws in both stages.
        replacements = iter(sorted((q for q in spares[phase] if q.qid not in blocked and q.qid not in used),
                                   key=lambda q: q.kind in ("intersection", "union")))
        for i in hard:
            if plan[i][1].qid in blocked:
                replacement = next(replacements, None)
                if replacement is None:
                    raise ValueError(f"Not enough independent stage {phase} hard questions after parent exclusion")
                plan[i] = (phase, replacement)
                used.add(replacement.qid)
    if any(q.qid in blocked for _, q in plan):
        raise ValueError("Physical donor present in refusal schedule")
    _balance_intervals(plan, targets, spares, used, blocked, rng)


def schedule(root, dataset, steps, seed, curriculum="reverse", stage="both", hints=None, exclude=(),
             *, batch_size=16, refusal_dir=None):
    """Draw from the strict manifests and optionally the separate audited CRON supplement."""
    if dataset not in ("cron", "multitq") or steps < 1 or batch_size < 1:
        raise ValueError("Strict GRPO requires MultiTQ or CRON and at least one step")
    if stage not in ("both", "1", "2"):
        raise ValueError("Invalid curriculum stage")
    rng = random.Random(seed)
    prior = set(exclude)
    used = prior.copy()
    spares = {}
    if refusal_dir is not None:
        if dataset != "cron":
            raise ValueError("MultiTQ must use official training questions only")
        grouped, parents = _refusal_pool(root, refusal_dir, seed, hints)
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
        if refusal_dir is not None:
            spares[phase] = choices["hard"]
    if refusal_dir is not None:
        _mix_refusals(result, grouped, parents, prior, spares, seed, batch_size)
    return result


def _check_reward(record, expected):
    """Unversioned training runs cannot be safely assigned to either arm."""
    actual = record.get("reward_profile")
    if actual != expected:
        raise ValueError(f"GRPO reward_profile mismatch: expected {expected}, got {actual}")


def stage1_ids(checkpoint, dataset, reward_profile=None):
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
    if reward_profile is None:
        reward_profile = info.get("reward_profile")
    _check_reward(info, reward_profile)
    used = set()
    batches = 0
    with trace.open(encoding="utf-8") as stream:
        for batches, line in enumerate(stream, 1):
            row = json.loads(line)
            _check_reward(row, reward_profile)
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
    refusals = Counter(str(stage) for stage, q in curriculum if q.required_events)
    event_uses = Counter(e for _, q in curriculum for e in q.required_events)
    batches = Counter(i // args.batch_size for i, (_, q) in enumerate(curriculum) if q.required_events)
    steps = sorted(batches)
    gaps = Counter(str(b - a) for a, b in zip(steps, steps[1:]))
    buckets = Counter(f"{stage}/{q.level}/{q.kind}" for stage, q in curriculum if q.required_events)
    positives = Counter(f"{stage}/{q.level}/{q.kind}" for stage, q in curriculum
                        if q.kind in ("intersection", "union") and not is_refusal(q.answers))
    expected = stage_counts(args.steps, args.curriculum, args.stage, args.batch_size)
    if tuple(stages[k] for k in ("1/hard", "2/hard", "2/easy")) != expected:
        raise ValueError("GRPO curriculum counts differ from the requested schedule")
    if getattr(args, "rl_source", "official") == "with_no_answer":
        if (refusals["1"], refusals["2"]) != _refusal_targets(expected[0], sum(expected[1:])):
            raise ValueError("Refusal count does not match the 0.5% schedule")
    elif refusals:
        raise ValueError("Unexpected supplement in official-only schedule")
    return {"dataset": args.dataset, "steps": args.steps, "batch_size": args.batch_size,
            "schedule_sha256": digest([[phase, qa.qid, qa.question] for phase, qa in curriculum]),
            "refusals": sum(refusals.values()), "refusals_by_stage": dict(refusals),
            "refusal_distinct_events": len(event_uses), "refusal_event_uses": sum(event_uses.values()),
            "max_refusal_event_uses": max(event_uses.values(), default=0),
            "refusal_batches": len(batches), "max_refusals_per_batch": max(batches.values(), default=0),
            "refusal_batch_gaps": dict(gaps),
            "refusal_buckets": dict(buckets), "positive_interval_buckets": dict(positives),
            "official_questions": questions - sum(refusals.values()),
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
    _check_reward(info, metadata["reward_profile"])
    if (info.get("rl_source", "official") != metadata.get("rl_source", "official")
            or info.get("refusal_hash") != metadata.get("refusal_hash")):
        raise ValueError("The GRPO refusal selection changed across the checkpoint")
    for field in ("dataset", "training", "prompt_variant", "stage", "curriculum", "seed",
                  "schedule_sha256", "sft_sha256",
                  "planned_steps", "batch_size", "group_size", "max_turns"):
        if info.get(field) != metadata[field]:
            raise ValueError(f"Checkpoint does not match this run: {field}")
    with (checkpoint / "training.jsonl").open(encoding="utf-8") as stream:
        history = [json.loads(line) for line in stream]
    if not 0 < len(history) == info["steps"] < metadata["planned_steps"]:
        raise ValueError("Expected a completed intermediate checkpoint with a matching log")
    size = metadata["batch_size"]
    for i, row in enumerate(history):
        _check_reward(row, metadata["reward_profile"])
        batch = curriculum[i * size:(i + 1) * size]
        if (row["step"] != i + 1 or row["stage"] != batch[0][0]
                or row["question_ids"] != [qa.qid for _, qa in batch]):
            raise ValueError("Checkpoint question IDs differ from the scheduled prefix")
    return history


def train_batches(args, curriculum, model, tokenizer, optimizer, engine, policy, reference, metadata, history):
    import torch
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
            repeated = [qa for _, qa in batch for _ in range(args.group_size)]
            started = perf_counter()
            with policy.sampling(model) if hasattr(policy, "sampling") else nullcontext():
                trajectories = rollout_batch(
                    engine, policy, [qa.question for qa in repeated], hints=[qa.hint for qa in repeated],
                    max_turns=args.max_turns, system_prompt=STUDENT_PROMPTS[metadata["prompt_variant"]])
            if len(trajectories) != len(repeated):
                raise ValueError("Incomplete rollout batch")
            groups = []
            false_refusals = grounded_refusals = 0
            for j, (_, qa) in enumerate(batch):
                episodes = trajectories[j * args.group_size:(j + 1) * args.group_size]
                rewards = []
                for ep in episodes:
                    outcome = score(ep, qa.answers, kind=qa.kind, level=qa.level,
                                    required_events=qa.required_events, reward_profile=metadata["reward_profile"])
                    rewards.append(outcome.total)
                    if is_refusal(parse_answer(getattr(ep, "answer", None), getattr(ep, "graph", None))):
                        if is_refusal(qa.answers):
                            grounded_refusals += int(outcome.gate == 1)
                        else:
                            false_refusals += 1
                groups.append((episodes, rewards))
            sampled = perf_counter()
            update = update_batch(model, optimizer, groups, temperature=args.temperature, clip=args.clip,
                                  beta=args.kl, passes=args.passes, reference=reference,
                                  micro_batch_size=args.micro_batch_size, ref_batch_size=args.ref_batch_size)
            if model.device.type == "cuda":
                torch.cuda.synchronize(model.device)
            updated = perf_counter()
            updates += int(update["updated"])
            row = {"step": step, "stage": stage, "curriculum": args.curriculum,
                   "dataset": args.dataset, "reward_profile": metadata["reward_profile"],
                   "batch_size": args.batch_size, "group_size": args.group_size,
                   "rollout_backend": args.rollout_backend,
                   "rollout_seconds": sampled - started, "update_seconds": updated - sampled,
                   "generated_tokens": sum(len(t.completion) for ep in trajectories for t in ep.samples),
                   "action_turns": sum(len(ep.samples) for ep in trajectories),
                   "protocol_errors": sum(bool(getattr(ep, "error", None)) for ep in trajectories),
                   "soft_errors": sum(getattr(getattr(ep, "stats", None), "soft_errors", 0)
                                      for ep in trajectories),
                   "recovered_episodes": sum(bool(getattr(getattr(ep, "stats", None), "recovered", 0))
                                              for ep in trajectories),
                   "symbolic_answers": sum(bool(getattr(ep, "readout_spec", None)) for ep in trajectories),
                   "question_ids": [qa.qid for _, qa in batch],
                   "refusal_questions": sum(bool(qa.required_events) for _, qa in batch),
                   "false_refusals": false_refusals, "grounded_refusals": grounded_refusals,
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
    parser.add_argument("--rollout-backend", choices=("auto", "hf", "vllm"), default="auto")
    parser.add_argument("--hf-batch-size", type=int, default=8, help="Concurrent HF generation sequences")
    parser.add_argument("--micro-batch-size", type=int, default=4, help="Trajectories per actor forward")
    parser.add_argument("--ref-batch-size", type=int, default=8, help="Trajectories per reference forward")
    parser.add_argument("--vllm-memory-fraction", type=float, default=0.25)
    parser.add_argument("--vllm-max-model-len", type=int, default=16384)
    parser.add_argument("--save-every", "--save_every", type=int, default=100,
                        help="Save weights and training log every N batches, 0 disables intermediate saves")
    parser.add_argument("--resume-from", type=Path,
                        help="Continue full weights from step-N with a fresh optimizer and the original SFT reference")
    parser.add_argument("--stage", choices=("both", "1", "2"), default="both")
    parser.add_argument("--reward-profile", choices=REWARD_PROFILES, default="v5",
                        help="GRPO reward only: v4 (a150aec) or v5 (7df5c46, default)")
    parser.add_argument("--curriculum", choices=("reverse", "uniform"), default="reverse")
    parser.add_argument("--data-root", "--data_root", type=Path, default=STAGE)
    parser.add_argument("--rl-source", choices=("auto", "official", "with_no_answer"), default="auto",
                        help="Select the independently audited CRON refusals. MultiTQ remains official.")
    parser.add_argument("--refusal-dir", type=Path, help="Separate RL refusal audit directory")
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
    if min(args.hf_batch_size, args.micro_batch_size, args.ref_batch_size, args.vllm_max_model_len) < 1:
        parser.error("All microbatch and context sizes must be positive")
    if not 0 < args.vllm_memory_fraction < 1:
        parser.error("vLLM must leave memory for PyTorch training")
    args.rollout_backend = select_backend(args.rollout_backend, args.device, full)
    if args.rollout_backend == "vllm":
        vllm_api()
    if args.retriever_device == "auto" and args.device != "balanced":
        args.retriever_device = args.device
    origin = check_checkpoint_dataset(args.adapter or args.model, args.dataset)
    if "stage" in origin or "reward_profile" in origin:
        _check_reward(origin, args.reward_profile)
    if args.reference_model and full and args.kl:
        reference_info = check_checkpoint_dataset(args.reference_model, args.dataset)
        if "stage" in reference_info or "reward_profile" in reference_info:
            _check_reward(reference_info, args.reward_profile)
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
    used = (stage1_ids(args.adapter or args.model, args.dataset, args.reward_profile)
            if args.stage == "2" else set())
    folder = args.refusal_dir or args.data_root / "rl_refusal"
    if args.dataset != "cron":
        args.rl_source = "official"
    elif args.rl_source == "auto":
        args.rl_source = ("with_no_answer" if not args.full_pool and
                          (folder.exists() or args.refusal_dir is not None) else "official")
    if args.rl_source == "with_no_answer" and args.full_pool:
        parser.error("Full-pool limits apply only to the official pool. Use --rl-source official.")
    enabled = args.rl_source == "with_no_answer"
    curriculum = schedule(args.data_root, args.dataset, args.steps, args.seed, args.curriculum,
                          args.stage, hints, exclude=used, batch_size=args.batch_size,
                          refusal_dir=folder if enabled else None)
    summary = schedule_summary(args, curriculum)
    runtime = {k: getattr(args, k) for k in ("reward_profile", "rollout_backend", "hf_batch_size", "micro_batch_size",
               "ref_batch_size", "vllm_memory_fraction", "vllm_max_model_len", "retriever_device")}
    runtime.update(rl_source=args.rl_source, refusal_hash=fingerprint(folder / "audit.json") if enabled else None)
    summary.update(runtime)
    variant = prompt_variant(args.model, args.prompt_variant, args.adapter)
    metadata = {**runtime, "training": args.finetune, "prompt_variant": variant, "protocol": PROTOCOL,
                "dataset": args.dataset, "sft_dataset": origin.get("sft_dataset"),
                "sft_sha256": origin.get("sft_sha256"), "schedule_sha256": summary["schedule_sha256"],
                "stage": args.stage, "planned_steps": args.steps, "curriculum": args.curriculum,
                "planned_refusals": summary["refusals"], "refusals_by_stage": summary["refusals_by_stage"],
                "refusal_distinct_events": summary["refusal_distinct_events"],
                "refusal_event_uses": summary["refusal_event_uses"],
                "max_refusal_event_uses": summary["max_refusal_event_uses"],
                "refusal_buckets": summary["refusal_buckets"],
                "positive_interval_buckets": summary["positive_interval_buckets"],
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
    if args.rollout_backend == "vllm":
        policy = VllmPolicy(model, tokenizer, args.resume_from or args.model,
                            temperature=args.temperature, max_tokens=args.max_tokens,
                            memory_fraction=args.vllm_memory_fraction, max_model_len=args.vllm_max_model_len,
                            max_sequences=args.batch_size * args.group_size, seed=args.seed + len(history))
    else:
        policy = LocalPolicy(model, tokenizer, max_tokens=args.max_tokens, temperature=args.temperature,
                             batch_size=args.hf_batch_size)
    metadata["precision"] = str(model.dtype)
    train_batches(args, curriculum, model, tokenizer, optimizer, engine, policy, reference, metadata, history)


if __name__ == "__main__":
    main()
