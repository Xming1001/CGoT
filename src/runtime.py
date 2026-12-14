"""Shared local model paths, CGoT graph environment and run directories."""
import json
import os
from copy import deepcopy
from pathlib import Path

from agent import Environment
from compiler_dsl import DSLCompilerV2, EntitySpans
from cron_refine import CronRefiner
from data_io import KG, NAMES, ROOT, data_path, load_json
from graph_agent import Tools
from grounding import Grounder
from solver import Index

QWEN = Path(os.getenv("QWEN_MODEL", ROOT / "models/Qwen3-4B-Instruct-2507")).expanduser()
E5 = Path(os.getenv("E5_MODEL", ROOT / "models/e5-base-v2")).expanduser()
OUTPUT = Path(os.getenv("OUTPUT_ROOT", ROOT / "outputs")).expanduser()


def save(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str, allow_nan=False) + "\n",
                    encoding="utf-8")
    temp.replace(path)


def output_dir(stage, args):
    if args.out is not None:
        return args.out
    job = os.environ.get("SLURM_JOB_ID")
    if not job:
        raise ValueError("Set --out for a run outside Slurm")
    return OUTPUT / stage / args.dataset / job


def gpu():
    import torch
    local = int(os.getenv("LOCAL_RANK", "0"))
    if not torch.cuda.is_available() or local >= torch.cuda.device_count():
        raise RuntimeError("No allocated GPU. Use sbatch or pass --check for CPU validation.")
    torch.cuda.set_device(local)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("This run requires BF16 support")
    return torch.device("cuda", local)


def model_files(path, *, adapter=False):
    index = path / "model.safetensors.index.json"
    if adapter:
        names = ["adapter_config.json", "adapter_model.safetensors"]
    else:
        shards = set(load_json(index)["weight_map"].values()) if index.is_file() else {"model.safetensors"}
        names = ["config.json", "tokenizer.json", *shards]
    for name in names:
        file = path / name
        if not file.is_file() or not file.stat().st_size:
            raise FileNotFoundError(file)


def checkpoint(args, stage):
    """Resolve a Slurm job or an explicit HF, adapter, or completed run directory."""
    dataset = "cron" if args.dataset == "icews" else args.dataset
    job = args.sft_job if stage == "sft" else args.grpo_job
    path = args.ckpt
    if job:
        if not job.isdigit():
            raise ValueError("Expected a numeric Slurm job ID")
        path = OUTPUT / stage / dataset / job
    if path is None:
        if args.check:
            return None
        raise ValueError(f"Pass --{stage}-job ID or --ckpt PATH")
    path = path.expanduser()
    if (path / "best.json").is_file():
        info = load_json(path / "best.json")
        if info["dataset"] != dataset and not args.ckpt:
            raise ValueError("Checkpoint dataset mismatch")
        path = path / info["checkpoint"]
    adapter = (path / "adapter_config.json").is_file()
    model_files(path, adapter=adapter)
    if adapter:
        model_files(QWEN)
    return path


def environment(name, index, device, *, use_verifier=True):
    tools = Tools(index, Grounder(index, E5, device=device), NAMES[name])
    compiler = DSLCompilerV2(EntitySpans(index.entity_names))
    verifier = CronRefiner(index) if name == "cron" and use_verifier else None
    return Environment(compiler, tools, verifier)


def inputs(name, ckpt):
    model_files(E5)
    index = Index(data_path(KG[name]).resolve(strict=True))
    if not index.fact_count:
        raise ValueError("Empty graph")
    print(f"{name}: {index.fact_count} indexed facts, {index.invalid_dates} bad dates. "
          f"Checkpoint: {ckpt or 'not supplied (data check only)'}", flush=True)
    return index


def tokenizer(path=QWEN):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if tok.pad_token_id is None or tok.eos_token_id is None:
        raise ValueError("A padding token and an EOS token are required")
    return tok


def frozen_bf16(model):
    """Cast weights once, preserving tied parameters and FP32 rotary-frequency buffers."""
    import torch
    frozen = {id(p): torch.nn.Parameter(p.detach().to(dtype=torch.bfloat16, copy=True), requires_grad=False)
              for p in model.parameters()}
    return deepcopy(model, frozen).eval()


def merged_model(ckpt, device, *, inference=False):
    """Merge adapters on CPU in FP32. Only the trainable policy needs FP32 on GPU."""
    import torch
    from transformers import AutoModelForCausalLM
    adapter = (ckpt / "adapter_config.json").is_file()
    base = QWEN if adapter else ckpt
    dtype = torch.bfloat16 if inference else torch.float32
    model = AutoModelForCausalLM.from_pretrained(base, local_files_only=True, dtype=torch.float32 if adapter else dtype,
                                                attn_implementation="sdpa")
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, ckpt, local_files_only=True).merge_and_unload(safe_merge=True)
    if any("lora_" in name for name, _ in model.named_parameters()):
        raise RuntimeError("Unmerged adapter")
    if inference:
        if adapter:
            model = frozen_bf16(model)
        model.requires_grad_(False)
    return model.to(device).eval(), tokenizer(ckpt if (ckpt / "tokenizer.json").exists() else base)
