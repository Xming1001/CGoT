"""Blind teacher sampling and rejection sampling for the masked cold start."""
from __future__ import annotations

import argparse
import copy
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import http.client
import re
import time
import hashlib
import json
import random
import os
from functools import lru_cache
from pathlib import Path

from .prompts import count_tokens, has_think
from .bi_layer_env import BiLayerEnv
from .datasets import rows
from .reward import metrics, parse_answer, score
from .rollout import QWEN, LocalPolicy, common_args, inputs, load_model


# Only the HTTP round-trips need concurrency. E5 and the fast tokenizer share CPU state.
_ENGINE_LOCK = threading.RLock()
SUMMARY_MIN, SUMMARY_MAX = 30, 80
TEACHER_INSTRUCTIONS = (
    "For every turn, use <think>...</think> only for a concise public summary of the "
    "visible question constraints or observed evidence and the purpose of the current action. "
    f"Write {SUMMARY_MIN} to {SUMMARY_MAX} Qwen3-4B-Instruct-2507 tokens inside the tags, "
    "aiming for about 50. Use natural, specific language without padding. Never include "
    "private reasoning or a step-by-step deliberation. Immediately follow the summary with "
    "exactly one protocol action. Do not emit markdown, tool calls or environment messages. "
    "Use plain prose inside the summary, with no embedded tags. Use probe_pair only for "
    "two named endpoints, probe_entity when one endpoint is unknown. For slice_timeline, "
    "use a returned group ID from a probe on the same edge, or an already canonical relation. "
    "Bind only the pending edge, once. If revising that edge, revise it before binding."
    " Use offset_days or offset_years only with BEFORE/AFTER when the question explicitly states "
    "an exact positive integer offset in that unit. Bind the reference first. In BEFORE, target end is that far before "
    "reference start. In AFTER, target start is that far after reference end. "
    "Use strict JSON, with no other undeclared fields. Start with init_gq even for simple facts. "
    "For every subsequent message, emit only the next single action. Avoid commentary or interim messages. "
    "When an entity probe has no canonical group yet, do not jump straight to slice_timeline. "
    "For interval or ranking questions, bind every required edge before answering. "
    "The examples below use fictional facts. Q and Obs abbreviate incoming messages. "
    "Never emit Q or Obs. The content in each summary is public evidence only."
)

FEW_SHOT = """
Q: Who led Bayport immediately after Nira?
<think>The question names Nira and Bayport and asks for the successor. The graph contains the known leadership interval and a second leadership edge for the requested person after that interval.</think><init_gq>{"edges":[{"id":"e1","s":"Nira","r":"led","o":"Bayport"},{"id":"e2","s":"?who","r":"led","o":"Bayport"}],"constraints":[{"id":"c1","type":"IMMEDIATELY_AFTER","target":"e2","ref":"e1"}],"target":"?who"}</init_gq>
Obs: e1 and e2 DRAFT.
<think>The anchor is the term of Nira in Bayport. Both endpoint names are given in the question, so a pair probe can supply the dates and the recorded relation.</think><retrieve>{"edge_id":"e1","mode":"probe_pair"}</retrieve>
Obs: g1 Bayport mayor Nira [2001-01-01..2004-12-31].
<think>The group shows Bayport as the subject and Nira as the mayor. The group supplies the anchor interval, and the unresolved successor edge can now use this same direction and relation.</think><evolve>{"ops":[{"op":"bind_group","edge_id":"e1","group_id":"g1"},{"op":"revise_edge","edge_id":"e2","s":"Bayport","r":"mayor","o":"?who"}]}</evolve>
Obs: e1 BOUND through 2004-12-31. e2 DRAFT.
<think>The leadership interval for Nira ends in December 2004. Bayport is known on the successor edge, and the missing mayor is the unknown endpoint of this entity probe.</think><retrieve>{"edge_id":"e2","mode":"probe_entity"}</retrieve>
Obs: g1 Bayport mayor Vela [2005-01-01..2008-12-31], first eligible term.
<think>The returned group contains Vela as the mayor of Bayport with the first eligible term after the anchor. Binding this group records the successor and the dates on the second edge.</think><evolve>{"ops":[{"op":"bind_group","edge_id":"e2","group_id":"g1"}]}</evolve>
Obs: both BOUND. Vela follows Nira.
<think>The timeline shows the end of the term of Nira followed by the term of Vela. The requested entity is the name on the second bound leadership edge for Bayport.</think><answer>Vela</answer>

Q: What is Elm's one-based ascending end-time rank among Elm at Fox, Iris at Kite and Moss at Reed?
<think>Three employment intervals are named. Each pair has a separate edge, and the requested result is the position of Elm in ascending order of the three recorded end dates.</think><init_gq>{"edges":[{"id":"e1","s":"Elm","r":"worked at","o":"Fox"},{"id":"e2","s":"Iris","r":"worked at","o":"Kite"},{"id":"e3","s":"Moss","r":"worked at","o":"Reed"}],"target":"rank of e1 by te ascending"}</init_gq>
Obs: three DRAFT edges.
<think>The first pair is Elm and Fox. The query asks about employment end dates, so the pair probe requests the interval for that named employment relationship on the first edge.</think><retrieve>{"edge_id":"e1","mode":"probe_pair"}</retrieve>
Obs: g1 Elm employer Fox [2008..2014].
<think>Group g1 records Elm at Fox through 2014. This is the named target relationship, and binding the returned group makes its full interval available to the timeline for ranking.</think><evolve>{"ops":[{"op":"bind_group","edge_id":"e1","group_id":"g1"}]}</evolve>
Obs: e1 BOUND, e2 and e3 DRAFT.
<think>The target employment ends in 2014. The next comparison pair is Iris and Kite, both named in the question, and the second edge needs its own employment interval.</think><retrieve>{"edge_id":"e2","mode":"probe_pair"}</retrieve>
Obs: g1 Iris employer Kite [2004..2010].
<think>The second probe returned employment at Kite through 2010. The group handle belongs to the pending second edge, and binding it adds the comparison interval for Iris to the timeline.</think><evolve>{"ops":[{"op":"bind_group","edge_id":"e2","group_id":"g1"}]}</evolve>
Obs: e1 and e2 BOUND, e3 DRAFT.
<think>The two bound employment records end in 2014 and 2010. The remaining comparison is the employment of Moss at Reed, and this probe targets that last named pair.</think><retrieve>{"edge_id":"e3","mode":"probe_pair"}</retrieve>
Obs: g1 Moss employer Reed [2012..2016].
<think>The third employment record belongs to Moss at Reed and ends in 2016. Binding this last group provides the complete set of three intervals requested for the comparison.</think><evolve>{"ops":[{"op":"bind_group","edge_id":"e3","group_id":"g1"}]}</evolve>
Obs: e1, e2, e3 BOUND. End years 2014, 2010, 2016.
<think>The three bound end years in ascending order are 2010 for Iris, 2014 for Elm and 2016 for Moss. The question requests the one-based numeric position of Elm.</think><answer>2</answer>
"""
TEACHER_INSTRUCTIONS += "\n" + FEW_SHOT.strip()


@lru_cache(maxsize=1)
def student_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(QWEN), local_files_only=True)


class SynthesisPolicy:
    """Add teacher guidance without changing the student's conversation or labels."""
    def __init__(self, teacher, tokenizer):
        self.teacher, self.tokenizer = teacher, tokenizer

    def __call__(self, messages):
        system = dict(messages[0], content=messages[0]["content"] + "\n\n" + TEACHER_INSTRUCTIONS)
        if hasattr(self.teacher, "format_note"):
            note = self.teacher.format_note()
            if note:
                system["content"] += "\n" + note
        return self.teacher([system, *messages[1:]])


def summary_lengths(messages, tokenizer):
    """Measure only the trimmed public summary after the whole trajectory has run."""
    lengths = []
    for message in messages:
        if message["role"] != "assistant":
            continue
        text = message["content"]
        if not has_think(text):
            lengths.append(None)
            continue
        body = text.partition("<think>")[2].partition("</think>")[0].strip()
        lengths.append(count_tokens(body, tokenizer))
    return lengths


class RequestExhausted(RuntimeError):
    """A transport failure is not an invalid graph action or a new question draw."""


def _response_result(data):
    """Inspect the public completion and its envelope, never log reasoning content."""
    if not data or not isinstance(data, dict):
        return {"error": "empty_http_response", "raw_output": "", "retryable": True}
    choices = data.get("choices") or []
    items = data.get("output") or []
    shape = []
    parts = []
    if choices:
        msg = choices[0].get("message") or {}
        finish = choices[0].get("finish_reason")
        text = msg.get("content") or ""
        status = "completed" if finish in (None, "stop") else "incomplete"
        shape.append({"type": "message", "role": msg.get("role"), "fields": sorted(msg)})
        refused = bool(msg.get("refusal") or finish == "content_filter")
    else:
        finish = data.get("finish_reason")
        status = data.get("status")
        refused = False
        for item in items:
            content = item.get("content") or []
            shape.append({"type": item.get("type"), "role": item.get("role"),
                          "status": item.get("status"), "phase": item.get("phase"),
                          "finish_reason": item.get("finish_reason"),
                          "fields": sorted(item), "content_types": [part.get("type") for part in content]})
            if item.get("type") != "message" or item.get("role") != "assistant":
                continue
            if item.get("phase") == "commentary":
                continue
            refused |= any(p.get("type") == "refusal" for p in content)
            text = "".join(p.get("text", "") for p in content if p.get("type") == "output_text")
            if text.strip():
                parts.append((item.get("phase"), text))
        finals = [s for phase, s in parts if phase == "final_answer"]
        text = "\n".join(finals or [s for _, s in parts])
        if not items:
            text = data.get("output_text") or ""
    text = text.strip() if isinstance(text, str) else ""
    usage = data.get("usage") or {}
    incomplete = (data.get("incomplete_details") or {}).get("reason")
    err = (data.get("error") or {}).get("code")
    if refused:
        err = "refusal"
    elif not err and (not text or status != "completed"):
        err = incomplete or finish or ("empty_final_output" if not text else "incomplete_response")
    return {
        "raw_output": "" if err else text, "error": err, "status": status,
        "retryable": bool(err and not refused and (not text or status == "incomplete")),
        "finish_reason": finish, "incomplete_reason": incomplete, "visible_chars": len(text),
        "response_id": data.get("id"), "model": data.get("model"),
        "response_fields": sorted(data), "output_shape": shape,
        "input_tokens": usage.get("input_tokens", usage.get("prompt_tokens", 0)) or 0,
        "output_tokens": usage.get("output_tokens", usage.get("completion_tokens", 0)) or 0,
        "reasoning_tokens": (usage.get("output_tokens_details") or
                             usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0,
        "cached_input_tokens": (usage.get("input_tokens_details") or
                                usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0,
    }


def _transport_error(exc):
    """Return only a safe diagnostic. Never echo request headers or an exception body."""
    if isinstance(exc, (json.JSONDecodeError, UnicodeDecodeError)):
        return "empty_or_invalid_json"
    code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    m = re.match(r"OpenAI HTTP (\d+)", str(exc))
    if m:
        code = int(m[1])
    if code is not None:
        if code in (400, 413, 422):
            # A rejected input is local to one turn. Never retry the same
            # rejected payload or expose server messages in the receipt.
            detail = re.fullmatch(r"OpenAI HTTP \d+ \(([a-zA-Z0-9_]{1,80})\)", str(exc))
            return f"http_{code}" + ("_" + detail[1] if detail else "")
        if code in (408, 409, 425, 429) or (isinstance(code, int) and code >= 500):
            return f"http_{code}"
        raise RuntimeError(f"Non-retryable teacher HTTP status {code}") from None
    if (isinstance(exc, (OSError, TimeoutError, http.client.HTTPException))
            or str(exc).startswith("OpenAI transport failed")
            or type(exc).__name__ in ("APIConnectionError", "APITimeoutError")):
        return "network_error"
    return None


class RemoteTeacher:
    """One budgeted ledger for both transports. Only successful requests are cached."""
    def __init__(self, args):
        self.model = args.model
        self.limit, self.cap = args.max_tokens, args.api_call_limit
        self.effort = args.reasoning_effort
        self.ledger = args.output.with_suffix(".requests.jsonl")
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        self.cache, self.calls = {}, 0
        self.rejected = {}
        self.consecutive_rejections = 0
        self.local = threading.local()
        self.lock = threading.RLock()
        self.token_limit = getattr(args, "api_token_limit", None)
        self.tokens = 0
        self.format_notes = {}
        self.legacy_ids = set()
        if self.ledger.exists():
            for record in rows(self.ledger):
                if record.get("question_id") and not record.get("format_note"):
                    self.legacy_ids.add(record["question_id"])
                if record.get("started"):
                    self.calls += 1
                result = record.get("result")
                if result:
                    self.tokens += result.get("input_tokens", 0) + result.get("output_tokens", 0)
                if result and not result.get("error") and result.get("raw_output"):
                    self.cache[record["hash"]] = result
                if result and result.get("error") and result.get("retryable") is False:
                    self.rejected[record["hash"]] = result["error"]

    def _log(self, row):
        with self.ledger.open("a", encoding="utf-8") as stream:
            print(json.dumps(row, ensure_ascii=False), file=stream, flush=True)

    def begin_sample(self, qid, draw):
        self.local.sample = (qid, draw)

    def begin_turn(self, turn, correction):
        self.local.turn = (turn, correction)

    def format_note(self):
        qid, _ = getattr(self.local, "sample", (None, 1))
        if qid in self.legacy_ids:
            return ""
        return self.format_notes.get(qid, "")

    def __call__(self, messages):
        payload = self.payload(messages)
        sample = getattr(self.local, "sample", (None, 1))
        turn = getattr(self.local, "turn", (0, 0))
        digest = hashlib.sha256(json.dumps([sample, turn, payload],
                                           sort_keys=True).encode()).hexdigest()
        with self.lock:
            if digest in self.cache:
                return self.cache[digest]["raw_output"]
            if digest in self.rejected:
                raise RequestExhausted(self.rejected[digest])
        for retry in range(4):
            if retry:
                time.sleep(2 ** (retry - 1))
            with self.lock:
                if self.calls >= self.cap or (self.token_limit and self.tokens >= self.token_limit):
                    raise StopIteration("API request budget exhausted")
                self.calls += 1
                meta = {"hash": digest, "question_id": sample[0], "sample": sample[1],
                        "turn": turn[0], "correction": turn[1], "request_retry": retry,
                        "request_number": self.calls, "max_output_tokens": self.limit,
                        "reasoning_effort": self.effort, "format_note": bool(self.format_note())}
                self._log(dict(meta, started=True))
            try:
                result = _response_result(self.request(payload))
            except Exception as exc:
                reason = _transport_error(exc)
                if not reason:
                    raise
                result = {"error": reason, "raw_output": "",
                          "retryable": not reason.startswith(("http_400", "http_413", "http_422"))}
            with self.lock:
                self._log(dict(meta, result=result))
                self.tokens += result.get("input_tokens", 0) + result.get("output_tokens", 0)
                if result["error"] and not result["retryable"]:
                    self.rejected[digest] = result["error"]
                    self.consecutive_rejections += 1
                    if self.consecutive_rejections >= 10:
                        raise RuntimeError("Repeated non-retryable API errors. Check model and request settings.")
                else:
                    self.consecutive_rejections = 0
                if not result["error"]:
                    self.cache[digest] = result
                    return result["raw_output"]
            if not result["retryable"]:
                break
        raise RequestExhausted(result["error"])


class ResponsesTeacher(RemoteTeacher):
    def __init__(self, args):
        super().__init__(args)
        from openai import OpenAI
        secret = os.environ.get("OPENAI_API_KEY", "").strip()
        if not secret and args.env_file:
            from dotenv import dotenv_values
            secret = (dotenv_values(args.env_file, interpolate=False).get("OPENAI_API_KEY") or "").strip()
        if not secret:
            raise ValueError("Provide OPENAI_API_KEY through the environment or a private --env-file")
        # The ledger owns all retries. Do not inherit a custom chat endpoint here.
        self.client = OpenAI(api_key=secret, base_url="https://api.openai.com/v1",
                             max_retries=0, timeout=90)

    def payload(self, messages):
        return {"model": self.model, "input": messages, "store": False,
                "reasoning": {"effort": self.effort}, "max_output_tokens": self.limit}

    def request(self, payload):
        return self.client.responses.create(**payload).model_dump(exclude_none=True)


class ChatTeacher(RemoteTeacher):
    def __init__(self, args):
        super().__init__(args)
        from openai import OpenAI
        # A custom endpoint must never inherit credentials for the official API.
        secret = os.environ.get("BILAYER_CHAT_API_KEY", "").strip()
        if not secret:
            raise ValueError("Set BILAYER_CHAT_API_KEY for the selected chat endpoint")
        self.client = OpenAI(base_url=args.teacher_url, api_key=secret, max_retries=0, timeout=90)
        self.temperature = args.temperature

    def payload(self, messages):
        params = {"model": self.model, "messages": messages}
        if self.model.startswith("gpt-"):
            params.update(max_completion_tokens=self.limit, reasoning_effort=self.effort)
        else:
            params.update(max_tokens=self.limit, temperature=self.temperature)
        return params

    def request(self, payload):
        return self.client.chat.completions.create(**payload).model_dump()


def _turn_issue(env, trial, text, tokenizer):
    if trial.error:
        if env.graph is None:
            return trial.error + ". Start with init_gq: edges, optional constraints, target."
        if env.pending:
            return trial.error + f". Bind or refine pending edge {env.pending} before switching or answering."
        return trial.error + ". Use exactly one legal action for the current graph."
    if not has_think(text):
        return "Missing required public summary for SFT. Prepend a single <think>...</think> block."
    body = text.partition("<think>")[2].partition("</think>")[0].strip()
    size = count_tokens(body, tokenizer)
    if not SUMMARY_MIN <= size <= SUMMARY_MAX:
        return f"Public summary was {size} Qwen tokens. Supply 30 to 80, aiming for 45."
    return None


def _replay(env, qa, steps):
    """Recreate every observation, termination flag and final state without teacher calls."""
    fresh = BiLayerEnv(env.engine, tokenizer=env.tokenizer, max_turns=env.max_turns)
    fresh.reset(qa.question, qa.hint)
    actions = [msg["content"] for msg in env.messages if msg["role"] == "assistant"]
    if len(steps) != len(actions):
        return False
    for action, expected in zip(actions, steps):
        if fresh.done or fresh.step(action) != expected:
            return False
    return (fresh.messages == env.messages and fresh.graph == env.graph and fresh.stats == env.stats
            and fresh.pending == env.pending and fresh.turns == env.turns and fresh.answer == env.answer
            and fresh.done == env.done and fresh.error == env.error and score(fresh, qa.answers, kind=qa.kind, level=qa.level) == score(env, qa.answers, kind=qa.kind, level=qa.level))


def _sample_episode(engine, policy, qa, max_turns, turn_retries):
    """Commit a turn only after its isolated transition succeeds."""
    env = BiLayerEnv(engine, tokenizer=policy.tokenizer, max_turns=max_turns)
    env.reset(qa.question, qa.hint)
    repairs, steps = [], []
    while not env.done:
        problem = None
        for attempt in range(turn_retries + 1):
            messages = [dict(m) for m in env.messages]
            if problem:
                # Only the teacher sees this temporary annotation. The failed action,
                # correction and any failed observations never enter the student history.
                messages[-1]["content"] += (
                    "\n[Retry current turn] " + problem[:360]
                    + " The previous attempt was discarded. Return one corrected turn only.")
            if hasattr(policy.teacher, "begin_turn"):
                policy.teacher.begin_turn(env.turns, attempt)
            output = policy(messages)
            text = output if isinstance(output, str) else output.text
            trial = copy.deepcopy(env, {id(engine): engine, id(policy.tokenizer): policy.tokenizer})
            with _ENGINE_LOCK:
                transition = trial.step(text)
                problem = _turn_issue(env, trial, text, policy.tokenizer)
            if problem and attempt < turn_retries:
                repairs.append({"turn": env.turns, "retry": attempt + 1, "reason": problem[:360]})
                continue
            if trial.error:
                return env, repairs, False, trial.error
            # Runtime permits untagged actions. A nonconforming summary after the
            # last retry still fails the post-episode SFT filter.
            env = trial
            steps.append(transition)
            break
    with _ENGINE_LOCK:
        return env, repairs, _replay(env, qa, steps), None



def inspect_episode(qa, episode, tokenizer):
    """Gold labels are used only after the independent environment has stopped."""
    reward = score(episode, qa.answers, kind=qa.kind, level=qa.level)
    values = metrics(parse_answer(episode.answer, episode.graph), qa.answers)
    lengths = summary_lengths(episode.messages, tokenizer)
    reasons = [name for name, failed in (
        ("environment", episode.error), ("incomplete", episode.answer is None),
        ("outcome", reward.outcome != 1 or values["exact_set_em"] != 1 or values["f1"] != 1),
        ("grounding", reward.gate != 1), ("no_updates", not episode.stats.updates),
        ("no_bindings", not episode.stats.bindings),
    ) if failed]
    if qa.qid.startswith("cron_na_derived_"):
        from .derived_cron import matches_visible_events
        if not matches_visible_events(qa, episode.graph):
            reasons.append("unverified_event_set")
    for turn, length in enumerate(lengths, 1):
        if length is None:
            reasons.append(f"turn_{turn}_think_missing_or_malformed")
        elif not SUMMARY_MIN <= length <= SUMMARY_MAX:
            reasons.append(f"turn_{turn}_think_length")
    return {"id": qa.qid, "level": qa.level, "kind": qa.kind, "passed": not reasons,
            "turns": episode.turns, "think_lengths": lengths, "reject_reasons": reasons,
            "updates": episode.stats.updates, "bindings": episode.stats.bindings,
            "corrected": episode.stats.corrected, "outcome": reward.outcome,
            "gate": reward.gate, "error": episode.error, **values}


def _one_question(engine, policy, qa, draws, max_turns, turn_retries, first_draw=1):
    teacher = policy.teacher
    entries = []
    for draw in range(first_draw, draws + 1):
        if hasattr(teacher, "begin_sample"):
            teacher.begin_sample(qa.qid, draw)
        try:
            episode, repairs, replay_ok, failed_turn = _sample_episode(
                engine, policy, qa, max_turns, turn_retries)
        except RequestExhausted as exc:
            # A transport failure does not trigger a new question sample.
            entries.append({"id": qa.qid, "sample": draw, "passed": False,
                            "reject_reasons": ["request_exhausted"], "error": str(exc)})
            break
        except StopIteration:
            if not isinstance(teacher, RemoteTeacher):
                raise
            entries.append({"id": qa.qid, "sample": draw, "passed": False,
                            "reject_reasons": ["api_call_limit"]})
            break
        row = dict(inspect_episode(qa, episode, policy.tokenizer), sample=draw,
                   turn_repairs=repairs, replay_ok=replay_ok)
        if failed_turn:
            row["reject_reasons"].append("turn_retries_exhausted")
            row["error"] = failed_turn
        elif not replay_ok:
            row["reject_reasons"].append("replay_mismatch")
        row["passed"] = not row["reject_reasons"]
        entries.append(dict(row, messages=episode.messages))
        if row["passed"]:
            break
    return entries


def _batches(questions, sample, workers):
    """Use a bounded queue and commit in seeded order even when a question needs more turns."""
    if workers == 1:
        for qa in questions:
            yield [sample(qa)]
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        queue = deque()
        try:
            for qa in questions:
                queue.append(pool.submit(sample, qa))
                if len(queue) >= 2 * workers:
                    yield [queue.popleft().result()]
            while queue:
                yield [queue.popleft().result()]
        finally:
            for pending in queue:
                pending.cancel()


def training_item(row):
    item = {k: row[k] for k in ("id", "sample", "messages", "think_lengths", "corrected")}
    item["loss_mask"] = [int(m["role"] == "assistant") for m in row["messages"]]
    return item


def collect(engine, teacher, questions, *, target=2000, attempts=5000, max_turns=10, seed=42,
            journal=None, target_tokenizer=None, hard_samples=3, easy_samples=2, turn_retries=2,
            dry_run=False, workers=1, eligible=None, preserve_order=False, resume_draws=None):
    """Independent clean rollouts. Workers share the read-only KG and request ledger."""
    if not 0 < target <= attempts or not 1 <= hard_samples <= 3:
        raise ValueError("Expected 0 < target <= attempts and 1 <= hard_samples <= 3")
    if not 1 <= easy_samples <= 2 or not 0 <= turn_retries <= 2:
        raise ValueError("Invalid easy sample or turn retry limit")
    if workers < 1 or (workers > 1 and not isinstance(teacher, RemoteTeacher)):
        raise ValueError("Parallel collection requires a remote teacher")
    rng = random.Random(seed)
    questions = list(questions)
    if not dry_run and not preserve_order:
        rng.shuffle(questions)
    policy = SynthesisPolicy(teacher, student_tokenizer() if target_tokenizer is None else target_tokenizer)
    accepted = []

    def sample(qa):
        draws = hard_samples if qa.difficulty == "hard" else easy_samples
        first = (resume_draws or {}).get(qa.qid, 1)
        if not 1 <= first <= draws:
            raise ValueError(f"Invalid resumed draw for {qa.qid}")
        return _one_question(engine, policy, qa, draws, max_turns, turn_retries, first)

    for batch in _batches(questions[:attempts], sample, workers):
        exhausted = False
        for entries in batch:
            for row in entries:
                exhausted |= "api_call_limit" in row["reject_reasons"]
                if journal:
                    print(json.dumps({k: v for k, v in row.items() if k != "messages"}), flush=True)
                    print(json.dumps(row, ensure_ascii=False), file=journal, flush=True)
                if row["passed"]:
                    item = training_item(row)
                    accepted.append(item)
                    if eligible:
                        print(json.dumps(item, ensure_ascii=False), file=eligible, flush=True)
        if exhausted:
            break
        if not dry_run and len(accepted) >= target:
            break
    # Corrected is a diagnostic only. Never trim a valid sample to meet a ratio.
    return accepted



def aligned_inputs(args):
    """Use question manifests only. No fields from historical teacher responses are loaded."""
    path = args.tempr1_dir / (args.dataset + ".sft.jsonl")
    report = json.loads((args.tempr1_dir / (args.dataset + ".audit.json")).read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != report["manifest_sha256"]:
        raise ValueError("SFT question manifest changed since the audit")
    if report.get("variant") == "derived_train":
        from .derived_cron import DERIVED, verify_selection
        if (not args.resume or args.delta or not args.openai_responses
                or args.model != "gpt-6.1-terra" or args.dataset != "cron"
                or args.tempr1_dir.name != DERIVED
                or args.output.resolve() != (args.tempr1_dir/"primary/cron.jsonl").resolve()):
            raise ValueError("Separate derived manifest, ledger, and verified teacher required")
        verify_selection(args.tempr1_dir.parent)
    elif args.resume:
        from .zero_leakage_audit import verify_lock
        verify_lock(args.tempr1_dir.parent, path)
    records = list(rows(path))
    if any(row.get("split") != "train" for row in records):
        raise ValueError("Alignment requires train rows")
    if any(not r["scorable"] for r in records):
        print(json.dumps({"unscorable": [r["sft_key"] for r in records if not r["scorable"]]}))
    args.qa = path
    if args.calibration is None:
        args.calibration = Path(__file__).with_name("preflight.json")
    engine, questions = inputs(args)
    questions = list(questions)
    if len(questions) != sum(r["scorable"] for r in records):
        raise ValueError("Unexpected changes in scorable question count")
    if args.dry_run:
        keys = report["dry_run_keys"]
        table = {r["sft_key"]: q for r, q in zip((r for r in records if r["scorable"]), questions)
                 if not r["in_validation"] and not r["in_test"]}
        questions = [table[k] for k in keys]
    return engine, questions


def cron_format_note(qa):
    """Format only. This never uses the target answer, physical ID, or event labels."""
    base = ("Use a single evidenced occurrence for each named event unless the question asks for all. "
            "Never bridge repeated appointments by joining their endpoints. ")
    if qa.hint == "start date and end date":
        return base + "Exact answer template: YYYY-MM-DD and YYYY-MM-DD. Keep the literal word and, even for equal dates."
    if qa.hint == "end date - start date":
        return base + ("Return the two ISO dates in reverse order, literally END_DATE - START_DATE with spaces. "
                       "Do not evaluate the subtraction or return a count of days or years.")
    if qa.kind in ("sum", "average"):
        return base + ("Use the actual elapsed days (end minus start) of each named event. "
                       "For totals sum these durations. For averages divide by the number of named events first. "
                       "Use 365 days per year and 30 per month. Keep all six plural unit labels, even for 1.")
    if qa.kind in ("rank_start_time", "rank_end_time", "duration_compare") and qa.level == "complex":
        return base + ("Bind all three events. Return only the one-based numeric position of the requested "
                       "event, sorting by the requested property. No ordinal suffix or entity name.")
    if qa.kind in ("union", "intersection"):
        return base + ("For each named event probe its two endpoints independently with probe_pair, "
                       "then bind its exact group before the next probe. Include every named event. "
                       "Keep edges unfiltered while gathering evidence. Do not use an OVERLAP "
                       "constraint to filter out the very intervals to be compared. Use one "
                       "init_gq, one retrieve and evolve per event, then answer. For 'at the same "
                       "time', use the latest start and earliest end. For 'or', merge the intervals "
                       "in chronological order, checking every gap. Return (YYYY-MM-DD, YYYY-MM-DD) "
                       "for the resulting single interval. If the intersection is empty or the "
                       "union is disconnected, return No Answer. The public final summary should "
                       "cite the observed boundaries that justify the answer.")
    if qa.kind == "duration":
        return base + ("For interval results return exactly (YYYY-MM-DD, YYYY-MM-DD). "
                       "A connected union covers the outer endpoints. An intersection uses the latest "
                       "start and earliest end. Distinguish the two operations.")
    return base


def delta_note(qa):
    """One independent repair pass. Only visible format conventions may be appended."""
    note = ("A group_id is valid for the current probe only. After evolve, slice a canonical "
            "edge without group_id or probe it again. For one missing endpoint use probe_entity. "
            "Keep each occurrence separate, even when appointments touch at a boundary. "
            "If a concrete day count precedes before or after, the constraint can carry "
            "offset_days as an integer. The answer must match the requested punctuation exactly. ")
    if qa.hint == "canonical name":
        note += ("For a singular entity question return one canonical endpoint of the requested "
                 "relation. 'Which organisation' is a placeholder for that endpoint, not a new "
                 "organisation edge. If a clause contains two named endpoints with an unclear "
                 "relation, probe the pair and check the direction against evidence. Two temporal "
                 "clauses modifying the same event take the same target edge and separate refs. "
                 "In an inline relation dictionary X is the target and Y is the reference. For "
                 "N days before or after, set offset_days=N on the corresponding constraint. "
                 "Bind each anchor first. Plan one probe and one evolve per edge, leaving a turn "
                 "for the answer. Verify the chosen name against a bound occurrence. ")
    elif qa.kind == "duration_compare" and qa.level == "complex":
        note += ("This corpus requests the first listed event's numeric duration rank in ascending "
                 "order. Rank is 1 plus the count of strictly shorter events. Ties share rank. ")
    elif qa.kind in ("rank_start_time", "rank_end_time"):
        note += ("For the first listed event, count the events with a strictly earlier requested "
                 "endpoint and add one. Tied endpoints have equal ranks. ")
    elif qa.kind in ("average", "sum"):
        note += ("Use one timeline duration per named triple. For averages drop the fractional "
                 "part of the average day count before converting units. ")
    elif qa.kind == "duration_compare":
        note += "Compare the first named duration against the second. Answer shorter, longer or equals. "
    return note + cron_format_note(qa)


def resume_state(output, questions, easy, hard, *, resume_draws=None):
    """Recover already committed successes and completed failures without any API calls."""
    table = {q.qid: q for q in questions}
    if len(table) != len(questions):
        raise ValueError("Duplicate synthesis IDs")
    done, accepted = set(), {}
    eligible = output.with_suffix(".eligible.jsonl")
    attempts = output.with_suffix(".attempts.jsonl")
    if eligible.exists():
        for item in rows(eligible):
            qid = item["id"]
            if qid not in table or qid in accepted:
                raise ValueError("Invalid resumed trajectory ID")
            accepted[qid] = item
    if attempts.exists():
        for row in rows(attempts):
            qid = row["id"]
            qa = table[qid]
            if "api_call_limit" in row["reject_reasons"]:
                # Only the interrupted draw needs reconstruction from the HTTP
                # cache. Earlier completed draws must not reappear in the journal.
                if resume_draws is not None:
                    resume_draws[qid] = row["sample"]
                continue
            if row["passed"]:
                if not row["replay_ok"] or row["reject_reasons"]:
                    raise ValueError("Unsafe cached success")
                item = training_item(row)
                if qid not in accepted:
                    with eligible.open("a", encoding="utf-8") as sink:
                        print(json.dumps(item, ensure_ascii=False), file=sink)
                    accepted[qid] = item
                if accepted[qid] != item:
                    raise ValueError(f"Cached dialogue mismatch {qid}")
                done.add(qid)
            elif (row["sample"] >= (hard if qa.difficulty == "hard" else easy)
                    or "request_exhausted" in row["reject_reasons"]):
                done.add(qid)
    if not set(accepted) <= done:
        raise ValueError("Missing accepted attempt in the journal")
    print(json.dumps({"resume": True, "previously_completed": len(done), "accepted": len(accepted),
                      "remaining": len(table) - len(done)}), flush=True)
    return [qa for qa in questions if qa.qid not in done], list(accepted.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common_args(parser, training=True)
    parser.set_defaults(max_tokens=2048)
    parser.add_argument("--reasoning-effort", choices=("none", "low", "medium", "high"), default="none")
    parser.add_argument("--turn-retries", type=int, choices=(0, 1, 2), default=2)
    parser.add_argument("--easy-samples", type=int, choices=(1, 2), default=2)
    parser.add_argument("--attempts", type=int, default=5000)
    parser.add_argument("--target", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--teacher-url", help="Explicit OpenAI-compatible endpoint")
    parser.add_argument("--openai-responses", action="store_true",
                        help="Use the official Responses API, with --model gpt-6.1-terra")
    parser.add_argument("--env-file", type=Path, help="Private OpenAI .env, Responses API only")
    parser.add_argument("--api-call-limit", type=int, default=64)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--api-token-limit", type=int,
                        help="Stop dispatch once reported input + output tokens reach this threshold")
    parser.add_argument("--tokenizer", help=argparse.SUPPRESS)  # legacy CLI option
    parser.add_argument("--tempr1-dir", type=Path, help="Directory of audited Temp-R1 question manifests")
    parser.add_argument("--hard-samples", type=int, choices=(1, 2, 3), default=3,
                        help="Total independent draws for Multiple, medium and complex, including the first")
    parser.add_argument("--dry-run", action="store_true",
                        help="Interact on the fixed audit sample only and write preview artifacts")
    parser.add_argument("--resume", action="store_true",
                        help="Append to the audited strict run, never resampling completed questions")
    parser.add_argument("--delta", action="store_true",
                        help="One fresh draw on only the reviewed, unsuccessful CRON IDs")
    args = parser.parse_args()
    if args.resume and (args.dry_run or not args.tempr1_dir):
        parser.error("--resume requires a strict aligned manifest and cannot be used for previews")
    if args.delta and (not args.resume or args.dataset != "cron" or not args.openai_responses
                       or args.model != "gpt-6.1-terra" or args.output.resolve() !=
                       (args.tempr1_dir.parent / "delta/cron.jsonl").resolve()):
        parser.error("Delta requires --resume, the strict CRON manifest, Terra and a separate delta output")
    if args.dry_run and not args.tempr1_dir:
        parser.error("--dry-run requires --tempr1-dir")
    if args.tempr1_dir and (args.qa or args.dataset not in ("multitq", "cron")):
        parser.error("Choose one aligned dataset without a separate --qa")
    if args.dry_run:
        args.output = args.output.with_suffix(".dryrun.jsonl")
    if args.openai_responses and args.teacher_url:
        parser.error("Choose one teacher endpoint")
    engine, questions = aligned_inputs(args) if args.tempr1_dir else inputs(args)
    if args.delta:
        from .export_sft import delta_ids
        ids = delta_ids(args.tempr1_dir.parent)
        if not ids:
            print("No eligible CRON failures for the delta pass")
            return
        available = {q.qid: q for q in questions}
        questions = [available[i] for i in ids]
        args.target = args.attempts = len(ids)
        args.easy_samples = args.hard_samples = 1
    if args.dry_run:
        args.target = args.attempts = len(questions)
    if args.openai_responses:
        teacher = ResponsesTeacher(args)
    elif args.teacher_url:
        teacher = ChatTeacher(args)
    else:
        teacher = LocalPolicy(*load_model(args.model, args.device, args.adapter),
                              max_tokens=args.max_tokens, temperature=args.temperature)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    previous, resume_draws = [], {}
    if args.resume:
        questions, previous = resume_state(args.output, questions, args.easy_samples, args.hard_samples,
                                           resume_draws=resume_draws)
        if args.dataset == "cron" and isinstance(teacher, RemoteTeacher):
            note = delta_note if args.delta else cron_format_note
            teacher.format_notes = {q.qid: note(q) for q in questions}
    mode = "a" if args.resume else "w"
    stage = (nullcontext(None) if args.dry_run else
             args.output.with_suffix(".eligible.jsonl").open(mode, encoding="utf-8"))
    with args.output.with_suffix(".attempts.jsonl").open(mode, encoding="utf-8") as journal, stage as eligible:
        accepted = previous + collect(engine, teacher, questions, target=args.target, attempts=args.attempts,
                           max_turns=args.max_turns, seed=args.seed, journal=journal,
                           hard_samples=args.hard_samples, easy_samples=args.easy_samples,
                           turn_retries=args.turn_retries, dry_run=args.dry_run,
                           workers=args.workers, eligible=eligible, preserve_order=args.delta,
                           resume_draws=resume_draws)
    tmp = args.output.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        for sample in accepted:
            print(json.dumps(sample, ensure_ascii=False), file=stream)
    tmp.replace(args.output)
    print(json.dumps({"accepted": len(accepted), "target": args.target,
                      "corrected": sum(s["corrected"] for s in accepted)}))


if __name__ == "__main__":
    main()
