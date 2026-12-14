"""The same masked tool actions and generated DSL tokens are used for sampling and replay."""
from __future__ import annotations

import math
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn.functional as F
from transformers import GenerationConfig

from agent import SYMBOLS, Turn

CONTEXT = 3072


def amp(device):
    return torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()


def left_pad(prompts, pad, device):
    width = max(map(len, prompts))
    if not all(prompts):
        raise ValueError("Missing prompt")
    x = torch.tensor([[pad] * (width-len(p)) + p for p in prompts], dtype=torch.long, device=device)
    mask = torch.tensor([[0] * (width-len(p)) + [1]*len(p) for p in prompts], dtype=torch.long, device=device)
    return x, mask


def advantages(rewards, group_size):
    """Normalize each group locally. A prompt and its entire group always reside on one rank."""
    if group_size < 2 or len(rewards) % group_size:
        raise ValueError("Incomplete GRPO group")
    output = []
    for j in range(0, len(rewards), group_size):
        group = rewards[j:j + group_size]
        mean = math.fsum(group) / group_size
        sd = math.sqrt(math.fsum((r-mean)**2 for r in group) / group_size)
        if sd <= 1e-8:
            continue
        # Avoid amplifying small differences caused only by the step penalty.
        output.extend((j+i, (r-mean) / max(sd, 0.05)) for i, r in enumerate(group))
    return output


@dataclass
class Batch:
    ids: torch.Tensor
    mask: torch.Tensor
    labels: torch.Tensor
    response_mask: torch.Tensor
    adv: torch.Tensor
    old: torch.Tensor = None
    reference: torch.Tensor = None


def collate(records, pad, device):
    prompts, responses, values = zip(*records)
    x, m = left_pad(prompts, pad, device)
    width = max(map(len, responses))
    if not all(responses):
        raise ValueError("No generated tokens")
    y = torch.tensor([s + [pad]*(width-len(s)) for s in responses], device=device)
    valid = torch.tensor([[1]*len(s) + [0]*(width-len(s)) for s in responses], device=device)
    return Batch(torch.cat((x, y), 1), torch.cat((m, valid), 1), y, valid,
                 torch.tensor(values, device=device, dtype=torch.float32).unsqueeze(1))


def token_logps(model, batch, temperature):
    """Compute log probabilities for completion tokens only, including terminal EOS."""
    positions = (batch.mask.cumsum(-1)-1).clamp_min(0)
    out = model(input_ids=batch.ids, attention_mask=batch.mask, position_ids=positions, use_cache=False,
                logits_to_keep=batch.labels.shape[1]+1)
    logits = out.logits[:, :-1, :].float()
    if temperature != 1.0:
        logits = logits / temperature
    return -F.cross_entropy(logits.flatten(0, 1), batch.labels.flatten(), reduction="none").view_as(batch.labels)


def sum_ranks(tensor):
    if dist.is_initialized():
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor


@torch.no_grad()
def sync_grads(params):
    # Each loss is scaled by the global active trajectory count. Sum exactly once.
    # Reduce in place so a second flattened 4B gradient vector is never needed.
    if dist.is_initialized():
        for p in params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            sum_ranks(p.grad)


def symbol_ids(tokenizer):
    ids = [tokenizer.encode(x, add_special_tokens=False) for x in SYMBOLS]
    if any(len(x) != 1 for x in ids) or len({x[0] for x in ids}) != len(SYMBOLS):
        raise ValueError("One distinct token is required per tool slot")
    return tuple(x[0] for x in ids)


def masked_logps(logits, legal, temperature):
    """Restrict *both* sampling and GRPO replay to the same legal actions."""
    ids = torch.tensor([list(row) + [0]*(max(map(len, legal))-len(row)) for row in legal],
                       dtype=torch.long, device=logits.device)
    lengths = torch.tensor([len(row) for row in legal], device=ids.device)
    mask = torch.arange(ids.shape[1], device=ids.device)[None, :] < lengths[:, None]
    x = logits.gather(1, ids).float() / temperature
    return F.log_softmax(x.masked_fill(~mask, -torch.inf), dim=-1)


def menu_logits(model, ids, mask):
    return model(input_ids=ids, attention_mask=mask, position_ids=(mask.cumsum(-1)-1).clamp_min(0),
                 use_cache=False, logits_to_keep=1).logits[:, -1]


class Sampler:
    def __init__(self, model, tokenizer, device, args):
        self.model, self.tokenizer = model, tokenizer
        self.device, self.args = device, args
        self.symbols = symbol_ids(tokenizer)
        eos = model.generation_config.eos_token_id
        end = eos if isinstance(eos, (list, tuple)) else [eos]
        self.eos = list(dict.fromkeys(t for t in [tokenizer.eos_token_id, *end] if t is not None))
        self.pad = tokenizer.pad_token_id
        if self.pad is None or not self.eos:
            raise ValueError("Missing pad token or stop tokens")

    def render(self, request):
        ids = self.tokenizer.apply_chat_template(
            request.messages, tokenize=True, add_generation_prompt=True, enable_thinking=False)
        limit = 1 if request.options else self.args.max_new_tokens
        if request.options and len(ids) + limit > CONTEXT:
            # Long evidence must not take the job down. Keep the question and
            # system instructions, then all action letters and the chat suffix.
            menu = request.messages[-1]["content"].split("\n", 1)[-1]
            suffix = len(self.tokenizer.encode(menu, add_special_tokens=False)) + 24
            marker = self.tokenizer.encode("\n[shortened evidence]\n", add_special_tokens=False)
            head = CONTEXT - limit - len(marker) - max(suffix, CONTEXT // 3)
            if head > 0:
                ids = ids[:head] + marker + ids[-max(suffix, CONTEXT // 3):]
        if not ids or len(ids)+limit > CONTEXT:
            raise ValueError(f"Out of context: {request.kind} prompt length {len(ids)}")
        return tuple(ids)

    @torch.no_grad()
    def respond(self, requests, training):
        with amp(self.device):
            return self._respond(requests, training)

    def _respond(self, requests, training):
        self.model.eval()
        # Preserve independent draws for identical prompts. Only tokenization is cached.
        cache, prompts = {}, []
        for request in requests:
            key = tuple((m["role"], m["content"]) for m in request.messages)
            if key not in cache:
                cache[key] = self.render(request)
            prompts.append(cache[key])
        out = [None] * len(requests)
        for discrete in (False, True):
            ids = [i for i, req in enumerate(requests) if bool(req.options) == discrete]
            ids.sort(key=lambda i: len(prompts[i]))
            size = self.args.generation_batch
            for pos in range(0, len(ids), size):
                batch = ids[pos:pos+size]
                x, mask = left_pad([list(prompts[i]) for i in batch], self.pad, self.device)
                if discrete:
                    allowed = [requests[i].allowed_tokens(self.symbols) for i in batch]
                    logps = masked_logps(menu_logits(self.model, x, mask), allowed, self.args.temperature)
                    picks = (torch.multinomial(logps.exp(), 1).flatten() if training else logps.argmax(-1))
                    for i, choice, legal in zip(batch, picks.tolist(), allowed):
                        out[i] = Turn("action", prompts[i], (legal[choice],), requests[i].options[choice],
                                      allowed=tuple(legal))
                else:
                    options = {"max_new_tokens": self.args.max_new_tokens, "pad_token_id": self.pad,
                               "eos_token_id": self.eos, "use_cache": True, "do_sample": training}
                    if training:
                        options.update(top_p=1., top_k=0, temperature=self.args.temperature, repetition_penalty=1.)
                    generated = self.model.generate(input_ids=x, attention_mask=mask,
                        generation_config=GenerationConfig(**options), use_model_defaults=False, logits_to_keep=1)
                    tokens = generated[:, x.shape[1]:].tolist()
                    for i, response in zip(batch, tokens):
                        end = next((j for j, token in enumerate(response) if token in self.eos), None)
                        seq = response if end is None else response[:end+1]
                        text = self.tokenizer.decode(seq, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                        out[i] = Turn(requests[i].kind, prompts[i], tuple(seq), text, end is not None)
        if any(t is None for t in out):
            raise RuntimeError("Lost a policy response")
        return out


@dataclass
class Replay:
    batch: object
    turns: list
    weights: torch.Tensor


def batches(examples, pad, width, device):
    """Flatten turns for batching. Each rollout contributes unit weight across all its decisions."""
    items = []
    for ep, advantage in examples:
        if not ep.turns:
            raise ValueError("Trajectory without a policy decision")
        for t in ep.turns:
            if bool(t.allowed) != (t.kind == "action"):
                raise ValueError("Tool token mask mismatch")
            if t.allowed and (len(t.tokens) != 1 or t.tokens[0] not in t.allowed):
                raise ValueError("Action absent from its own observation")
            items.append((t, advantage, 1. / len(ep.turns)))
    result = []
    for discrete in (False, True):
        group = [x for x in items if bool(x[0].allowed) == discrete]
        group.sort(key=lambda r: (len(r[0].tokens), len(r[0].prompt)))
        for i in range(0, len(group), width):
            part = group[i:i+width]
            batch = collate([(list(t.prompt), list(t.tokens), a) for t, a, _ in part], pad, device)
            weights = torch.tensor([w for _, _, w in part], dtype=torch.float32, device=device)
            result.append(Replay(batch, [t for t, _, _ in part], weights))
    return result


def logps(model, rec, temperature):
    b = rec.batch
    if not rec.turns[0].allowed:
        return token_logps(model, b, temperature)
    # Remove the completion from the input. The final prompt token predicts the letter.
    scores = menu_logits(model, b.ids[:, :-1], b.mask[:, :-1])
    allowed = [t.allowed for t in rec.turns]
    positions = torch.tensor([t.allowed.index(t.tokens[0]) for t in rec.turns], device=scores.device)
    return masked_logps(scores, allowed, temperature).gather(1, positions[:, None])


@torch.no_grad()
def snapshot(model, reference, replay, temperature):
    model.eval()
    reference.eval()
    if model is reference or any(p.requires_grad for p in reference.parameters()):
        raise ValueError("Expected a separate frozen SFT reference")
    with amp(next(model.parameters()).device):
        for rec in replay:
            rec.batch.old = logps(model, rec, temperature)
            rec.batch.reference = logps(reference, rec, temperature)


def terms(rec, now, clip, beta):
    b = rec.batch
    ratio = (now - b.old).clamp(-16., 16.).exp()
    bounded = ratio.clamp(1.-clip, 1.+clip)
    pg = torch.minimum(ratio * b.adv, bounded * b.adv)
    delta = (b.reference - now).clamp(-16., 16.)
    kl = torch.expm1(delta) - delta

    def reduce(x):
        means = (x * b.response_mask).sum(1) / b.response_mask.sum(1)
        return (means * rec.weights).sum()

    return reduce(beta * kl - pg), reduce(kl.detach()), reduce((ratio.detach() != bounded.detach()).float())


def update(model, reference, params, optimizer, examples, sampler):
    """One on-policy batch. The old policy never changes between accumulation microbatches."""
    count = sum_ranks(torch.tensor(len(examples), device=sampler.device)).item()
    if not count:
        return {"updates": 0, "trained_turns": {}, "active_trajectories": 0}
    args = sampler.args
    replay = batches(examples, sampler.pad, args.micro_batch, sampler.device)
    if replay:
        snapshot(model, reference, replay, args.temperature)
    if not all(p.requires_grad for p in params):
        raise RuntimeError("Full policy must remain trainable")
    model.train()
    stats = []
    for _ in range(args.passes):
        optimizer.zero_grad(set_to_none=True)
        totals = torch.zeros(3, device=sampler.device)
        for rec in replay:
            with amp(sampler.device):
                now = logps(model, rec, args.temperature)
                loss, kl, clipped = terms(rec, now, args.clip, args.kl)
            (loss / count).backward()
            totals += torch.stack([loss.detach(), kl, clipped])
        # Ranks with no informative local groups take part in exactly the same
        # collectives and receive the same gradients as the other ranks.
        sync_grads(params)
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        values = (sum_ranks(totals) / count).tolist()
        if not all(math.isfinite(v) for v in values):
            raise FloatingPointError("Non-finite GRPO objective")
        optimizer.step()
        stats.append({"loss": values[0], "kl": values[1], "clip_fraction": values[2], "grad_norm": float(norm)})
    optimizer.zero_grad(set_to_none=True)
    model.eval()
    counts = Counter(t.kind for ep, _ in examples for t in ep.turns)
    names = ("compile", "retry", "action")
    totals = sum_ranks(torch.tensor([counts[name] for name in names], device=sampler.device))
    return {"updates": len(stats), "trained_turns": dict(zip(names, totals.tolist())),
            "active_trajectories": count, "passes": stats}
