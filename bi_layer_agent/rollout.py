"""Shared conversation loop. Neither gold answers nor event annotations enter the policy."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from .bi_layer_env import BiLayerEnv
from .datasets import DATASETS, load_facts, load_questions, paths
from .hybrid_engine import HybridEngine
from .preflight import calibrate
from .prompts import STUDENT_PROMPTS, SYSTEM_PROMPT

MODELS = Path(__file__).resolve().parent.parent / "models"
E5 = Path(os.environ.get("BILAYER_E5", MODELS / "e5-base-v2")).expanduser()
QWEN = Path(os.environ.get("BILAYER_MODEL", MODELS / "Qwen3-4B-Instruct-2507")).expanduser()

# The Qwen base template also handles tools, tool_calls and tool messages.
# BiLayer only needs plain role/content turns, including the full assistant history.
CHATML = r"""{%- for message in messages %}
{{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>\n' }}
{%- endfor %}
{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n' }}{%- endif %}"""


LLAMA3 = r"""{{- bos_token }}{%- for message in messages %}
{{- '<|start_header_id|>' + message.role + '<|end_header_id|>\n\n' + message.content + '<|eot_id|>' }}
{%- endfor %}
{%- if add_generation_prompt %}{{- '<|start_header_id|>assistant<|end_header_id|>\n\n' }}{%- endif %}"""


def configure_tokenizer(tokenizer):
    """Keep one deterministic, tool-free format per tokenizer across all three stages."""
    if getattr(tokenizer, "_bilayer_configured", False):
        return tokenizer
    special = set(getattr(tokenizer, "all_special_tokens", ()))
    if hasattr(tokenizer, "get_added_vocab"):
        special.update(tokenizer.get_added_vocab())
    if {"<|im_start|>", "<|im_end|>"} <= special:
        tokenizer.chat_template = CHATML
    elif {"<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"} <= special:
        tokenizer.chat_template = LLAMA3
    tokenizer._bilayer_configured = True
    return tokenizer


def turn_end(tokenizer):
    template = getattr(configure_tokenizer(tokenizer), "chat_template", None)
    if template == LLAMA3:
        return tokenizer.convert_tokens_to_ids("<|eot_id|>")
    if template == CHATML:
        return tokenizer.convert_tokens_to_ids("<|im_end|>")
    return getattr(tokenizer, "eos_token_id", None)


def check_checkpoint_dataset(model_path, expected):
    """Reject a known cross-dataset checkpoint while allowing old and joint SFTs."""
    path = Path(model_path) / "bilayer.json"
    metadata = json.loads(path.read_text()) if path.is_file() else {}
    for field in ("dataset", "sft_dataset"):
        value = metadata.get(field)
        if value is not None and value not in ("all", expected):
            raise ValueError(f"{field}={value} in {path} does not match the {expected} training chain")
    return metadata


def prompt_variant(model_path, requested=None, adapter=None):
    if requested:
        return requested
    metadata = Path(adapter or model_path) / "bilayer.json"
    if metadata.is_file():
        return json.loads(metadata.read_text())["prompt_variant"]
    return "standard"


def encode_action(text, tokenizer, *, spell_tags=True):
    """Spell Qwen's reserved thought tags with ordinary tokens, without changing the text."""
    ids = tokenizer.encode(text, add_special_tokens=False)
    if not spell_tags or "<think>" not in text:
        return ids
    replacements = {}
    for tag in ("<think>", "</think>"):
        native = tokenizer.encode(tag, add_special_tokens=False)
        if len(native) == 1:
            replacements[native[0]] = (tokenizer.encode(tag.split("think")[0], add_special_tokens=False)
                                       + tokenizer.encode("think>", add_special_tokens=False))
    if not replacements:
        return ids
    tokens = [piece for token in ids for piece in replacements.get(token, (token,))]
    if tokenizer.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False) != text:
        raise ValueError("Delimiter encoding changed action text")
    return tokens


@dataclass
class Turn:
    text: str
    prompt: list[int]
    completion: list[int]


def chat_ids(tokenizer, messages, *, spell_tags=True):
    configure_tokenizer(tokenizer)
    clean = []
    for msg in messages:
        if msg["role"] not in ("system", "user", "assistant") or not isinstance(msg["content"], str):
            raise ValueError("BiLayer supports only plain system, user and assistant messages")
        clean.append({"role": msg["role"], "content": msg["content"]})
    if getattr(tokenizer, "chat_template", None) != CHATML:
        return tokenizer.apply_chat_template(clean, tokenize=True, add_generation_prompt=True,
                                             tools=None)
    # Keep instructions and observations in their native encoding. Reproduce the
    # supervised action IDs when that turn becomes history for a later rollout.
    ids = []
    header = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    end = tokenizer.encode("<|im_end|>\n", add_special_tokens=False)
    for msg in clean:
        if msg["role"] == "assistant":
            # A leading newline in the response must not merge with the header.
            ids.extend(header)
            ids.extend(encode_action(msg["content"], tokenizer, spell_tags=spell_tags))
            ids.extend(end)
        else:
            rendered = tokenizer.apply_chat_template([msg], tokenize=False, add_generation_prompt=False)
            ids.extend(tokenizer.encode(rendered, add_special_tokens=False))
    ids.extend(header)
    return ids


def load_model(name, device, adapter=None, *, train=False, rank=16, full=False, precision="auto"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    gpu = str(device).startswith("cuda") or device == "balanced"
    if train and full and (adapter or device == "balanced"):
        raise ValueError("Full updates need one device and a full checkpoint without an adapter")
    if precision == "auto" and train and full and gpu:
        precision = "bf16"
    if precision == "bf16" and gpu and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Native BF16 is required on the selected training GPU")
    dtype = {"bf16": torch.bfloat16, "fp32": torch.float32, "auto": (
        (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if gpu else torch.float32
    )}[precision]
    tok = configure_tokenizer(AutoTokenizer.from_pretrained(name))
    if not tok.chat_template:
        raise ValueError("This tokenizer needs a role-based chat template")
    if device == "balanced":
        model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, device_map="balanced")
    else:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter, is_trainable=train)
    elif train and not full:
        from peft import LoraConfig, get_peft_model
        config = LoraConfig(task_type="CAUSAL_LM", r=rank, lora_alpha=2*rank,
                            lora_dropout=0.0, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
        model = get_peft_model(model, config)
    if train and full:
        model.requires_grad_(True)
    if train:
        model.config.use_cache = False
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model, tok


class LocalPolicy:
    def __init__(self, model, tokenizer, *, max_tokens=512, temperature=0.0):
        self.model, self.tokenizer = model, configure_tokenizer(tokenizer)
        self.max_tokens, self.temperature = max_tokens, temperature

    def __call__(self, messages):
        import torch
        from transformers import GenerationConfig
        ids = chat_ids(self.tokenizer, messages)
        inputs = torch.tensor([ids], device=self.model.device)
        eos = self.model.generation_config.eos_token_id or self.tokenizer.eos_token_id
        ends = list(eos) if isinstance(eos, (list, tuple)) else [eos]
        eos = list(dict.fromkeys(x for x in ends + [turn_end(self.tokenizer)] if x is not None))
        config = GenerationConfig(
            max_new_tokens=self.max_tokens, do_sample=self.temperature > 0,
            temperature=self.temperature or 1.0, top_k=0 if self.temperature else 50,
            top_p=1.0, repetition_penalty=1.0, eos_token_id=eos,
            stop_strings=["</init_gq>", "</retrieve>", "</evolve>", "</answer>"],
            pad_token_id=self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None
            else self.tokenizer.eos_token_id, use_cache=True)
        self.model.eval()
        with torch.no_grad():
            output = self.model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                         generation_config=config, tokenizer=self.tokenizer,
                                         use_model_defaults=False)
        completion = output[0, len(ids):].tolist()
        content = completion[:-1] if completion and completion[-1] in eos else completion
        text = self.tokenizer.decode(content, skip_special_tokens=False,
                                     clean_up_tokenization_spaces=False)
        return Turn(text, ids, completion)


def rollout(engine, policy, question, *, hint="", max_turns=10, timeline=True, dynamic=True,
            system_prompt=SYSTEM_PROMPT):
    env = BiLayerEnv(engine, tokenizer=getattr(policy, "tokenizer", None),
                     max_turns=max_turns, timeline=timeline, dynamic=dynamic)
    env.reset(question, hint, system_prompt=system_prompt)
    env.samples = []
    while not env.done:
        turn = policy([dict(m) for m in env.messages])
        if isinstance(turn, str):
            turn = Turn(turn, [], [])
        env.samples.append(turn)
        if turn.prompt:
            env.stats.context_tokens.append(len(turn.prompt))
        env.step(turn.text)
    return env


def common_args(parser, *, training=False):
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--split", default="train" if training else "test",
                        choices=("train",) if training else ("train", "dev", "test"))
    parser.add_argument("--kg", type=Path)
    parser.add_argument("--qa", type=Path)
    parser.add_argument("--calibration", type=Path, help="JSON saved by bi_layer_agent.preflight")
    parser.add_argument("--model", "--model-path", "--model_path", default=str(QWEN))
    parser.add_argument("--precision", choices=("auto", "bf16", "fp32"), default="auto")
    parser.add_argument("--bf16", dest="precision", action="store_const", const="bf16")
    parser.add_argument("--prompt-variant", choices=tuple(STUDENT_PROMPTS))
    parser.add_argument("--adapter")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--e5", default=str(E5) if E5.exists() else "intfloat/e5-base-v2")
    parser.add_argument("--retriever-device", default="cpu",
                        help="Device for vocabulary index construction only. Online queries use CPU.")
    parser.add_argument("--lexical-only", action="store_true",
                        help="Explicit offline mode without dense grounding")
    parser.add_argument("--max-turns", "--max_turns", type=int, default=10)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=1.0 if training else 0.0)
    parser.add_argument("--output", type=Path, required=True)


def inputs(args, *, paraphrase=False):
    kg, qa = paths(args.dataset, args.split) if not (args.qa and args.kg) else (args.kg, args.qa)
    if args.calibration:
        hints = json.loads(args.calibration.read_text(encoding="utf-8"))[args.dataset]["hints"]
    elif args.qa:
        hints = calibrate(args.qa, "train")["hints"] if args.split == "train" else {}
    else:
        hints = calibrate(paths(args.dataset, "train")[1])["hints"]
    engine = HybridEngine(load_facts(args.kg or kg),
                          model_name=None if args.lexical_only else args.e5,
                          device=args.retriever_device)
    questions = load_questions(args.qa or qa, split=args.split, hints=hints, paraphrase=paraphrase)
    return engine, questions
