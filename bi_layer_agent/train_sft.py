"""Audited multi-turn SFT for full-parameter BF16 or optional LoRA."""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from .bi_layer_env import DEFAULT_MAX_TURNS
from .datasets import rows
from .prompts import LEGACY_PROMPTS, READOUT_V1_PROMPTS, MODES, PROTOCOL, STUDENT_PROMPTS, parse_action, has_think
from .rollout import QWEN, chat_ids, encode_action, load_model, turn_end

SFT_DATASETS = ("all", "multitq", "cron")


class BF16MasterAdamW:
    """Full BF16 policy, FP32 master weights and moments, one cast gradient bucket at a time.

    Updating 1e-6 directly in BF16 can lose an entire step. Keeping master gradients
    only for the current bucket avoids another full FP32 gradient copy on the B200.
    """
    def __init__(self, parameters, lr, bucket_elements=64 * 1024 * 1024):
        import torch
        self.groups = []
        chunk, size = [], 0

        def add_bucket(params):
            masters = [p.detach().float().clone() if p.dtype == torch.float32 else
                       p.detach().float() for p in params]
            # Optimizer buffers and all gradient arithmetic stay in FP32.
            opt = torch.optim.AdamW(masters, lr=lr, fused=params[0].is_cuda, foreach=False)
            self.groups.append((params, masters, opt))

        for p in parameters:
            if not p.requires_grad:
                continue
            if size and size + p.numel() > bucket_elements:
                add_bucket(chunk)
                chunk, size = [], 0
            chunk.append(p)
            size += p.numel()
        if chunk:
            add_bucket(chunk)
        if not self.groups:
            raise ValueError("No trainable parameters")

    def zero_grad(self, set_to_none=True):
        for params, _, opt in self.groups:
            for p in params:
                if set_to_none:
                    p.grad = None
                elif p.grad is not None:
                    p.grad.zero_()
            opt.zero_grad(set_to_none=set_to_none)

    def step(self):
        import torch
        with torch.no_grad():
            for params, masters, opt in self.groups:
                for p, master in zip(params, masters):
                    master.grad = None if p.grad is None else p.grad.float()
                    p.grad = None
                opt.step()
                for p, master in zip(params, masters):
                    if master.grad is not None:
                        p.copy_(master)
                opt.zero_grad(set_to_none=True)


def build_optimizer(model, learning_rate):
    import torch
    params = [p for p in model.parameters() if p.requires_grad]
    if any(p.dtype == torch.bfloat16 for p in params):
        return BF16MasterAdamW(params, learning_rate)
    return torch.optim.AdamW(params, lr=learning_rate, foreach=False)


def require_sft_file(path):
    from .export_sft import prompt_file_family
    from .zero_leakage_audit import verify_lock
    path = Path(path).resolve()
    mixed = path.parent.name == "with_no_answer"
    if (path.parent.name not in ("strict", "with_no_answer") or
            path.name not in ("sft.standard.jsonl", "sft.compact.jsonl")):
        raise ValueError("SFT accepts only audited official or combined student exports")
    root = path.parent.parent
    report = verify_lock(root, path, final=True)
    if mixed and (report.get("default_sft") != "with_no_answer" or
                  not report.get("combined_sft") or not report.get("derived_sft")):
        raise ValueError("A separately audited supplement is required for mixed SFT")
    summary = report["combined_sft" if mixed else "final_sft"]
    expected = path.name.split(".")[1]
    prompt = root / f"student.{expected}.txt"
    verify_lock(root, prompt, final=True)
    system = prompt_file_family(prompt, expected)[expected]
    seen = set()
    counts = Counter()
    derived_count = 0
    for sample in rows(path):
        identity = (sample["dataset"], sample["id"])
        derived = sample["source"].get("type") == "derived_train"
        if derived != (mixed and len(seen) >= report["final_sft"]["rows"]):
            raise ValueError("Expected an intact official export followed by the approved supplement")
        if derived and (sample["dataset"] != "cron" or sample["phase"] != "derived"
                        or not sample["source"].get("parents") or not sample["source"].get("proof_sha256")):
            raise ValueError("Missing or invalid derived CRON provenance")
        derived_count += derived
        if (sample["dataset"] not in SFT_DATASETS[1:] or identity in seen
                or sample["split"] != "train" or sample["prompt_variant"] != expected
                or sample["messages"][0]["content"] != system):
            raise ValueError("Duplicate, nontraining or inconsistent SFT record")
        seen.add(identity)
        counts[sample["dataset"]] += 1
    if (not seen or len(seen) != summary["rows"] or derived_count != summary.get("derived_train", 0)
            or ("by_dataset" in summary and counts != summary["by_dataset"])):
        raise ValueError("SFT selection size mismatch")
    return expected


def upgrade_protocol(sample):
    """Adapt an already verified row in memory, preserving the original loss targets."""
    variant = sample["prompt_variant"]
    system = sample["messages"][0]["content"]
    if system == STUDENT_PROMPTS[variant]:
        return sample
    if system not in (LEGACY_PROMPTS[variant], READOUT_V1_PROMPTS[variant]):
        raise ValueError("Unexpected student prompt")
    messages = [dict(m) for m in sample["messages"]]
    messages[0]["content"] = STUDENT_PROMPTS[variant]
    for m in messages[2:]:
        text = m["content"]
        if m["role"] == "assistant" and "<retrieve>" in text:
            # Keep even the original spacing and key order wherever possible.
            _, action = parse_action(text)
            prefix, _, rest = text.partition("<retrieve>")
            body, _, suffix = rest.partition("</retrieve>")
            updated = re.sub(r'("mode"\s*:\s*")[^"]+"', rf'\g<1>{action["mode"]}"', body, count=1)
            if json.loads(updated) != action:  # Escaped key or nested string.
                updated = json.dumps(action, ensure_ascii=False, separators=(",", ":"))
            m["content"] = prefix + "<retrieve>" + updated + "</retrieve>" + suffix
        elif m["role"] == "user" and text.startswith("<evidence "):
            m["content"] = re.sub(r'^(<evidence [^>]*\bmode=")([^"]+)"',
                                  lambda x: x[1] + MODES[x[2]] + '"', text, count=1)
    return dict(sample, messages=messages)


def select_sft(path, dataset="all", max_turns=DEFAULT_MAX_TURNS):
    """Verify the complete export before selecting in memory. Never create a partial lock."""
    variant = require_sft_file(path)
    if dataset not in SFT_DATASETS:
        raise ValueError(f"Unknown SFT dataset: {dataset}")
    samples = [upgrade_protocol(r) for r in rows(path) if dataset == "all" or r["dataset"] == dataset]
    if not samples:
        raise ValueError(f"No SFT examples for {dataset}")
    actions = 0
    for sample in samples:
        n = sum(m["role"] == "assistant" for m in sample["messages"])
        if not 0 < n <= max_turns:
            raise ValueError("SFT trajectory outside the configured turn budget")
        actions += n
    return samples, {"prompt_variant": variant, "sft_dataset": dataset, "protocol": PROTOCOL,
                     "sft_rows": len(samples), "sft_actions": actions}


def masked_turns(sample, tokenizer, *, spell_tags=True):
    """One prefix per action avoids ambiguous substring masks and token-boundary drift."""
    messages = sample["messages"]
    if len(messages) < 3 or messages[0]["role"] != "system" or messages[0]["content"] not in STUDENT_PROMPTS.values():
        raise ValueError("Teacher/system prompt mismatch")
    expected = [int(m["role"] == "assistant") for m in messages]
    if sample.get("loss_mask", expected) != expected or any(
            m.get("loss_mask", mask) != mask for m, mask in zip(messages, expected)):
        raise ValueError("Untrusted loss mask")
    structured = "prompt_variant" in sample
    if structured and (messages[-1]["role"] != "assistant" or any(
            m["role"] != ("assistant" if i % 2 == 0 else "user") or "loss_mask" not in m
            for i, m in enumerate(messages[1:], start=1))):
        raise ValueError("Student dialogue must alternate question or evidence with actions")
    for i, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        parse_action(message["content"])
        if structured and not has_think(message["content"]):
            raise ValueError("Missing SFT action summary")
        prefix = chat_ids(tokenizer, messages[:i], spell_tags=spell_tags)
        response = encode_action(message["content"], tokenizer, spell_tags=spell_tags)
        if structured and tokenizer.decode(response, skip_special_tokens=False,
                                          clean_up_tokenization_spaces=False) != message["content"]:
            raise ValueError("Tokenizer changed a supervised SFT action")
        # The student export masks template tokens. Legacy pilots trained the
        # turn delimiter too. Rollout always stops on the base's turn delimiter.
        eos = turn_end(tokenizer)
        if not structured and eos is not None and response[-1] != eos:
            response.append(eos)
        yield {"input_ids": prefix + response, "labels": [-100]*len(prefix) + response}


def train(model, tokenizer, path, *, dataset="all", max_turns=DEFAULT_MAX_TURNS, **kwargs):
    """Keep the file-based training API and its optimizer-step return value."""
    samples, _ = select_sft(path, dataset, max_turns)
    return _train_samples(model, tokenizer, samples, max_turns=max_turns, **kwargs)["updates"]


def _train_samples(model, tokenizer, samples, *, epochs=1, learning_rate=2e-5, seed=42,
                   start_weight=1.0, spell_tags=True, accumulation=1, max_turns=DEFAULT_MAX_TURNS):
    import torch
    import torch.nn.functional as F
    if min(epochs, accumulation, max_turns) < 1 or learning_rate <= 0 or start_weight <= 0:
        raise ValueError("Invalid SFT parameters")
    rng = random.Random(seed)
    optimizer = build_optimizer(model, learning_rate)
    model.train()
    model.config.use_cache = False
    steps = trained_rows = trained_actions = 0
    def update(count):
        if count < accumulation:
            for p in model.parameters():
                if p.grad is not None:
                    p.grad.mul_(accumulation / count)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    for epoch in range(epochs):
        rng.shuffle(samples)
        optimizer.zero_grad(set_to_none=True)
        pending = 0
        total_ce, tokens, first_hits, actions = 0., 0, 0, 0
        for sample in samples:
            turns = list(masked_turns(sample, tokenizer, spell_tags=spell_tags))
            if not 0 < len(turns) <= max_turns:
                raise ValueError("SFT trajectory outside the configured turn budget")
            rng.shuffle(turns)
            for item in turns:
                ids = torch.tensor([item["input_ids"]], device=model.device)
                n = len(item["labels"]) - item["labels"].count(-100)
                # The final n logits of the shifted input predict exactly the n
                # unmasked targets. Avoid allocating prefix_length x vocabulary.
                logits = model(input_ids=ids[:, :-1], logits_to_keep=n, use_cache=False).logits[0]
                targets = ids[0, -n:].to(logits.device)
                ce = F.cross_entropy(logits[-n:].float(), targets, reduction="none")
                loss = (ce.sum() + (start_weight - 1.) * ce[0]) / (n + start_weight - 1.)
                total_ce += ce.detach().sum().item()
                tokens += n
                first_hits += int(logits[-n].detach().argmax() == targets[0])
                (loss / accumulation).backward()
                actions += 1
                pending += 1
                if pending == accumulation:
                    update(pending)
                    pending = 0
                    steps += 1
                del logits, ce, loss
            trained_rows += 1
        trained_actions += actions
        if pending:
            update(pending)
            steps += 1
        if tokens:
            print(json.dumps({"epoch": epoch + 1, "actions": actions, "targets": tokens,
                              "mean_token_ce": total_ce / tokens,
                              "train_first_token_accuracy": first_hits / actions}), flush=True)
    if not steps:
        raise ValueError("No supervised actions")
    return {"updates": steps, "epochs": epochs, "trained_rows": trained_rows,
            "trained_actions": trained_actions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--dataset", choices=SFT_DATASETS, default="all",
                        help="Filter only after verifying the complete audited student file")
    parser.add_argument("--model", "--model-path", "--model_path", default=str(QWEN))
    parser.add_argument("--finetune", choices=("full", "lora"), default="full")
    parser.add_argument("--full-params", "--full_params", dest="finetune", action="store_const", const="full")
    parser.add_argument("--precision", choices=("auto", "bf16", "fp32"), default="auto")
    parser.add_argument("--bf16", dest="precision", action="store_const", const="bf16")
    parser.add_argument("--max-turns", "--max_turns", type=int, default=DEFAULT_MAX_TURNS)
    parser.add_argument("--gradient-accumulation-steps", "--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--check-data", action="store_true", help="Validate audited data without loading model weights")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--start-weight", type=float, default=1.0,
                        help="Relative CE weight of the first token of each response")
    # Accept the original pilot command. Rollout history and SFT now share this default.
    parser.add_argument("--spell-think-tags", action="store_true", default=True, help=argparse.SUPPRESS)
    args = parser.parse_args()
    samples, selection = select_sft(args.data, args.dataset, args.max_turns)
    if args.check_data:
        print(json.dumps({"verified": str(args.data), "prompt": selection["prompt_variant"], **selection}))
        return
    from .clean_splits import fingerprint
    file_hash = fingerprint(args.data)
    import torch
    torch.manual_seed(args.seed)
    model, tok = load_model(args.model, args.device, train=True, rank=args.rank,
                            full=args.finetune == "full", precision=args.precision)
    stats = _train_samples(model, tok, samples, epochs=args.epochs, learning_rate=args.lr,
                           seed=args.seed, start_weight=args.start_weight, spell_tags=args.spell_think_tags,
                           accumulation=args.gradient_accumulation_steps, max_turns=args.max_turns)
    model.config.use_cache = True
    model.save_pretrained(args.output, safe_serialization=True)
    tok.save_pretrained(args.output)
    metadata = {**selection, **stats, "training": args.finetune, "precision": str(model.dtype),
                "sft_source": args.data.resolve().parent.name, "sft_sha256": file_hash,
                "max_turns": args.max_turns}
    (args.output / "bilayer.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata))


if __name__ == "__main__":
    main()
