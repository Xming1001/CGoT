"""Independent LoRA SFT with prompt masking and best-epoch export."""
import argparse
import math
from pathlib import Path

from data_io import SEED, sft_rows
from runtime import QWEN, gpu, model_files, output_dir, save, tokenizer


def encode(tok, row, cutoff):
    messages = row["messages"]
    prompt = tok.apply_chat_template(messages[:-1], tokenize=True, add_generation_prompt=True,
                                     enable_thinking=False)
    full = tok.apply_chat_template(messages, tokenize=True, enable_thinking=False)
    if full[:len(prompt)] != prompt or tok.eos_token_id not in full[len(prompt):]:
        raise ValueError(f"Chat template changed the assistant boundary for {row['id']}")
    end = full.index(tok.eos_token_id, len(prompt))
    target = full[len(prompt):end]
    if not target or tok.decode(target, clean_up_tokenization_spaces=False) != messages[-1]["content"]:
        raise ValueError(f"Invalid assistant target for {row['id']}")
    ids = full[:end + 1]
    if len(ids) > cutoff:
        raise ValueError(f"Example {row['id']} requires {len(ids)} tokens. Increase --cutoff.")
    return {"input_ids": ids, "labels": [-100] * len(prompt) + ids[len(prompt):]}


def prepare(name, tok, cutoff):
    data, used = {}, set()
    for split in ("train", "validation"):
        rows = list(sft_rows(name, split))
        ids = {r["id"] for r in rows}
        if not ids or ids & used:
            raise ValueError("Empty split or question ID shared across SFT splits")
        used.update(ids)
        data[split] = [encode(tok, r, cutoff) for r in rows]
        longest = max(len(r["input_ids"]) for r in data[split])
        print(f"{name}/{split}: {len(rows)} decisions, {len(ids)} questions, max length {longest}", flush=True)
    return data


def collate(batch, pad):
    import torch
    width = max(len(r["input_ids"]) for r in batch)
    x, mask, labels = [], [], []
    for row in batch:
        n = len(row["input_ids"])
        x.append(row["input_ids"] + [pad] * (width - n))
        mask.append([1] * n + [0] * (width - n))
        labels.append(row["labels"] + [-100] * (width - n))
    return {"input_ids": torch.tensor(x), "attention_mask": torch.tensor(mask), "labels": torch.tensor(labels)}


def train(args, data, tok, folder, device):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, Trainer, TrainingArguments, set_seed

    set_seed(args.seed)
    model = AutoModelForCausalLM.from_pretrained(QWEN, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                local_files_only=True).to(device)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", target_modules="all-linear",
                                            r=args.rank, lora_alpha=args.alpha, lora_dropout=0.05))
    trainable = [k for k, p in model.named_parameters() if p.requires_grad]
    if not trainable or any("lora_" not in k for k in trainable):
        raise RuntimeError("Expected only LoRA parameters to be trainable in SFT")
    model.print_trainable_parameters()
    config = TrainingArguments(
        output_dir=str(folder / "epochs"), num_train_epochs=args.epochs,
        per_device_train_batch_size=args.micro_batch, per_device_eval_batch_size=args.micro_batch,
        gradient_accumulation_steps=args.batch_size // args.micro_batch,
        learning_rate=args.lr, lr_scheduler_type="cosine", warmup_ratio=0.05,
        optim="adamw_torch", bf16=True, tf32=False,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        save_strategy="epoch", eval_strategy="epoch", save_total_limit=2, save_only_model=True,
        load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        prediction_loss_only=True, logging_steps=5, report_to="none", seed=args.seed,
        use_cpu=device.type == "cpu",
    )
    trainer = Trainer(model=model, args=config, train_dataset=data["train"], eval_dataset=data["validation"],
                      data_collator=lambda batch: collate(batch, tok.pad_token_id))
    trainer.train()
    best = trainer.state.best_metric
    if best is None or not math.isfinite(best) or not trainer.state.best_model_checkpoint:
        raise RuntimeError("No valid SFT validation loss")
    path = folder / "adapter"
    model.save_pretrained(path, safe_serialization=True)
    tok.save_pretrained(path)
    model_files(path, adapter=True)
    save(folder / "best.json", {"dataset": args.dataset, "checkpoint": "adapter", "eval_loss": best,
                                "epoch_checkpoint": Path(trainer.state.best_model_checkpoint).name})
    print("Exported", path, "validation loss", best)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset", choices=("multitq", "cron"))
    cli.add_argument("--out", type=Path)
    cli.add_argument("--rank", type=int, default=32)
    cli.add_argument("--alpha", type=int, default=64)
    cli.add_argument("--lr", type=float, default=1e-4)
    cli.add_argument("--epochs", type=int, default=3)
    cli.add_argument("--batch-size", type=int, default=32)
    cli.add_argument("--micro-batch", type=int, default=4)
    cli.add_argument("--cutoff", type=int, default=3072)
    cli.add_argument("--seed", type=int, default=SEED)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if min(args.rank, args.alpha, args.epochs, args.batch_size, args.micro_batch, args.cutoff) < 1 or not 0 < args.lr < 1:
        cli.error("Use positive SFT settings")
    if args.batch_size % args.micro_batch:
        cli.error("--micro-batch must divide --batch-size")
    model_files(QWEN)
    tok = tokenizer()
    data = prepare(args.dataset, tok, args.cutoff)
    if args.check:
        return
    device = gpu()
    folder = output_dir("sft", args)
    folder.mkdir(parents=True, exist_ok=False)
    save(folder / "config.json", vars(args))
    train(args, data, tok, folder, device)


if __name__ == "__main__":
    main()
