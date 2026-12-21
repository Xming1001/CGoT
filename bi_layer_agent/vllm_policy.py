"""In-process vLLM sampling for online GRPO and standalone checkpoint evaluation."""
from __future__ import annotations

import os
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version

from .rollout import ACTION_STOPS, Turn, configure_tokenizer, turn_end


def select_backend(requested, device, full, *, evaluation=False):
    if requested == "hf":
        return requested
    for key in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
        if not evaluation and "expandable_segments:true" in os.environ.get(key, "").lower().replace(" ", ""):
            if requested == "vllm":
                raise ValueError(f"Remove expandable_segments:True from {key} for vLLM sleep mode")
            return "hf"
    eligible = full and str(device) in ("cuda", "cuda:0")
    try:
        installed = version("vllm")
    except PackageNotFoundError:
        installed = ""
    supported = installed.startswith("0.11.")
    if requested == "vllm" and not (eligible and supported):
        flag = "--eval-backend" if evaluation else "--rollout-backend"
        raise ValueError(f"Use vLLM 0.11.x with full weights on cuda:0, or select {flag} hf")
    return "vllm" if eligible and supported else "hf"


def vllm_api():
    """Load the single-process API before the first CUDA allocation in the trainer."""
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_USE_V1"] = "1"
    from vllm import LLM, SamplingParams, envs

    if envs.VLLM_ENABLE_V1_MULTIPROCESSING:
        raise RuntimeError("Set VLLM_ENABLE_V1_MULTIPROCESSING=0 before importing vLLM")
    if not all(hasattr(LLM, name) for name in ("apply_model", "sleep", "wake_up")):
        raise RuntimeError("The installed vLLM lacks weight sync or sleep mode support")
    return LLM, SamplingParams


def _sync_weights(engine, actor):
    import torch
    # Only the in-process uni executor can directly access these GPU tensors.
    weights = actor.state_dict()

    def load(target):
        with torch.inference_mode():
            loaded = target.load_weights(weights.items())
            if loaded is None:
                raise RuntimeError("vLLM did not confirm the loaded policy weights")
            missing = set(dict(target.named_parameters())).difference(loaded)
            if missing:
                raise RuntimeError(f"Incomplete vLLM weight sync: {sorted(missing)[:4]}")
            return len(loaded)

    counts = engine.apply_model(load)
    if len(counts) != 1 or not counts[0]:
        raise RuntimeError("Expected a single synchronized vLLM worker")


class _BatchedVllm:
    def __init__(self, tokenizer, model_path, *, dtype, eos, limit, temperature, max_tokens,
                 memory_fraction, max_sequences, sleep, seed):
        import torch
        LLM, SamplingParams = vllm_api()
        self.tokenizer = tokenizer
        self.limit = limit
        self.dtype = dtype
        if eos is None:
            eos = tokenizer.eos_token_id
        ends = list(eos) if isinstance(eos, (list, tuple)) else [eos]
        self.ends = {t for t in ends + [turn_end(tokenizer)] if t is not None}
        self.params = SamplingParams(n=1, temperature=temperature, max_tokens=max_tokens,
                                     top_k=-1, top_p=1.0, repetition_penalty=1.0,
                                     stop=ACTION_STOPS, include_stop_str_in_output=True,
                                     stop_token_ids=sorted(self.ends), skip_special_tokens=False)
        torch.cuda.empty_cache()
        self.engine = LLM(model=str(model_path), dtype=dtype,
                          tensor_parallel_size=1, distributed_executor_backend="uni",
                          enable_sleep_mode=sleep, enforce_eager=sleep, enable_prefix_caching=True,
                          max_model_len=self.limit, max_num_seqs=max_sequences,
                          gpu_memory_utilization=memory_fraction, generation_config="vllm", seed=seed)
        self.sleeping = False

    def generate_batch(self, prompts):
        if self.sleeping:
            raise RuntimeError("vLLM generation outside the sampling phase")
        # A prompt at the context limit has no action. Only that environment
        # receives an empty (invalid) action, never synthetic training tokens.
        turns = [Turn("", ids, []) for ids in prompts]
        positions = [i for i, ids in enumerate(prompts) if len(ids) < self.limit]
        if not positions:
            return turns
        requests = [{"prompt_token_ids": prompts[i]} for i in positions]
        outputs = self.engine.generate(requests, sampling_params=self.params, use_tqdm=False)
        for i, result in zip(positions, outputs, strict=True):
            if not result.outputs:
                continue
            tokens = list(result.outputs[0].token_ids)
            content = tokens[:-1] if tokens and tokens[-1] in self.ends else tokens
            text = self.tokenizer.decode(content, skip_special_tokens=False,
                                         clean_up_tokenization_spaces=False)
            turns[i] = Turn(text, prompts[i], tokens)
        return turns


class VllmEvalPolicy(_BatchedVllm):
    """Let vLLM load the checkpoint once. There is no separate PyTorch actor."""

    def __init__(self, model_path, *, precision, temperature, max_tokens,
                 memory_fraction, max_model_len, max_sequences):
        import torch
        from transformers import AutoConfig, AutoTokenizer, GenerationConfig
        tokenizer = configure_tokenizer(AutoTokenizer.from_pretrained(model_path))
        if not tokenizer.chat_template:
            raise ValueError("This tokenizer needs a role-based chat template")
        config = AutoConfig.from_pretrained(model_path)
        try:
            eos = GenerationConfig.from_pretrained(model_path).eos_token_id
        except OSError:
            eos = config.eos_token_id
        if precision == "fp32":
            dtype = torch.float32
        elif torch.cuda.is_bf16_supported(including_emulation=False):
            dtype = torch.bfloat16
        elif precision == "bf16":
            raise RuntimeError("Native BF16 is required on the selected evaluation GPU")
        else:
            dtype = torch.float16
        super().__init__(tokenizer, model_path, dtype=dtype, eos=eos,
                         limit=min(max_model_len, config.max_position_embeddings),
                         temperature=temperature, max_tokens=max_tokens, memory_fraction=memory_fraction,
                         max_sequences=max_sequences, sleep=False, seed=42)


class VllmPolicy(_BatchedVllm):
    def __init__(self, actor, tokenizer, model_path, *, temperature, max_tokens, memory_fraction,
                 max_model_len, max_sequences, seed):
        if actor.device.index != 0:
            raise ValueError("Expose the training GPU as cuda:0 for in-process vLLM")
        super().__init__(tokenizer, model_path, dtype=actor.dtype, eos=actor.generation_config.eos_token_id,
                         limit=min(max_model_len, actor.config.max_position_embeddings),
                         temperature=temperature, max_tokens=max_tokens, memory_fraction=memory_fraction,
                         max_sequences=max_sequences, sleep=True, seed=seed)

    @contextmanager
    def sampling(self, actor):
        """Share prefixes only within a single policy version, then discard the KV cache."""
        import torch
        if self.sleeping:
            torch.cuda.empty_cache()
            self.engine.wake_up(tags=["weights"])
        try:
            _sync_weights(self.engine, actor)
            if self.sleeping:
                self.engine.wake_up(tags=["kv_cache"])
                self.sleeping = False
            yield
        finally:
            # LLM.sleep resets the prefix cache. Level 2 discards weights as well.
            self.engine.sleep(level=2)
            self.sleeping = True
