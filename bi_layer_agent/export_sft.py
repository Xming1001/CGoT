"""Replay strict candidates, isolate one CRON retry set and export tokenizer-neutral messages.

No API calls are made here. Each dataset is independently replayed using a newly
constructed engine and a new BiLayerEnv per attempt. The on-disk receipts link
both student prompt variants to the exact verified dialogue.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from .bi_layer_env import BiLayerEnv, DEFAULT_MAX_TURNS
from .clean_splits import TASKS, absent, bucket, check, fingerprint, jsonlines, key, read, uid, write
from .datasets import answer_list, format_key, load_facts, load_questions, paths
from .hybrid_engine import HybridEngine
from .prompts import LEGACY_PROMPTS, READOUT_V1_PROMPTS, STUDENT_PROMPTS, SYSTEM_PROMPT, has_think, parse_action
from .readout import readout
from .reward import metrics, normalize, parse_answer
from .rollout import E5
from .zero_leakage_audit import STAGE, audit, digest, save_json, verify_lock

CALIBRATION = Path(__file__).with_name("preflight.json")
PHASES = (("multitq", "primary"), ("cron", "primary"), ("cron", "delta"))


def strict_rows(root, name):
    path = root / "strict" / f"{name}.sft.jsonl"
    verify_lock(root, path)
    return {uid(r): r for r in jsonlines(path)}


def prompt_family(variant, text):
    """Resolve the exact source template before reconstructing any replay digest."""
    for family in (LEGACY_PROMPTS, READOUT_V1_PROMPTS, STUDENT_PROMPTS):
        if variant in family and family[variant] == text:
            return family
    raise ValueError("Unexpected student prompt")


def prompt_file_family(path, variant):
    raw = path.read_bytes().decode("utf-8")
    check(raw.endswith("\n"), "Incomplete student prompt file")
    return prompt_family(variant, raw[:-1])


def check_messages(messages, prompt, question):
    check(len(messages) % 2 == 1 and 9 <= len(messages) <= 2 * DEFAULT_MAX_TURNS + 1, "Invalid dialogue length")
    check(messages[0]["role"] == "system" and messages[0]["content"] == prompt, "Teacher prompt leaked")
    check(messages[1]["content"] == question, "The question or format hint changed")
    last = None
    for i, message in enumerate(messages):
        role = "system" if not i else "user" if i % 2 else "assistant"
        text = message["content"]
        check(message["role"] == role and isinstance(text, str), "Invalid role or text")
        check("[Retry current turn]" not in text, "Temporary correction in student data")
        if role == "assistant":
            tag, value = parse_action(text)
            check(has_think(text) and text.partition("<think>")[2].partition("</think>")[0].strip(),
                  "Missing public summary in student data")
            check((i == 2) == (tag == "init_gq"), "Bad initial action")
            check((i == len(messages) - 1) == (tag == "answer"), "Bad answer position")
            last = tag
        if role == "user" and i > 1:
            wrapper = "evidence" if last == "retrieve" else "gq_state"
            check("<error>" not in text and text.startswith("<" + wrapper + " ")
                  and text.endswith("</" + wrapper + ">"),
                  "Incorrect environment wrapper")
    return value


def replay_candidate(engine, tokenizer, qa, row, proof=None):
    from .sft_data_gen import _replay, inspect_episode
    episode = BiLayerEnv(engine, tokenizer=tokenizer, max_turns=DEFAULT_MAX_TURNS, max_retries=0)
    episode.reset(qa.question, qa.hint)
    check_messages(row["messages"], SYSTEM_PROMPT, episode.messages[1]["content"])
    steps = []
    for turn in row["messages"][2::2]:
        check(not episode.done, "Environment terminated early")
        steps.append(episode.step(turn["content"]))
        check(not episode.error, f"Replay protocol error {episode.error}")
    check(episode.done and episode.answer is not None, "Missing terminal response")
    check(episode.messages == row["messages"], "Reconstructed observations differ")
    check(_replay(episode, qa, steps), "Fresh graph replay mismatch")
    info = inspect_episode(qa, episode, tokenizer)
    # Length is monitored. Every nonempty, protocol-valid public action remains
    # eligible if exact scoring, grounding, and replay pass.
    failures = [reason for reason in info["reject_reasons"] if not reason.endswith("_think_length")]
    check(not failures, "Rejected on replay " + ",".join(failures))
    check(info["exact_set_em"] == info["f1"] == info["outcome"] == info["gate"] == 1,
          "A gate did not pass")
    if episode.readout_spec is not None:
        values = readout(episode.graph, episode.readout_spec)
        check(values == parse_answer(episode.answer, episode.graph), "Inconsistent symbolic readout")
        info["readout_values"] = values
    if proof is not None:
        from .derived_cron import bound_events
        bound = sorted("|".join(e) for e in bound_events(episode.graph))
        check(bound == sorted(proof["events"]) and proof["id"] == qa.qid and
              proof["operation"] == qa.kind, "Replayed events differ from full KG proof")
        info["bound_events_sha256"] = digest(bound)
    return info


def source_fingerprints(root, name, phase):
    files = [root / phase / f"{name}{suffix}.jsonl" for suffix in ("", ".attempts", ".eligible")]
    return {str(p.relative_to(root)): fingerprint(p) for p in files}


def completed_attempts(root, name, phase, questions, expected):
    """Only finalized attempts can be candidates. A budget stop is never a failed question."""
    attempts = defaultdict(list)
    successful = {}
    for row in jsonlines(root / phase / f"{name}.attempts.jsonl"):
        check(row["id"] in expected, "Out-of-pool attempt")
        if "api_call_limit" in row["reject_reasons"]:
            continue
        attempts[row["id"]].append(row)
        if row["passed"]:
            check(row["id"] not in successful, "Repeated passing question")
            successful[row["id"]] = row
    check(set(attempts) == expected, f"{len(expected - set(attempts))} prompts have no complete attempt")
    for qid, group in attempts.items():
        limit = 1 if phase == "delta" else (3 if questions[qid].difficulty == "hard" else 2)
        last = group[-1]
        check(last["passed"] or "request_exhausted" in last["reject_reasons"] or
              last["sample"] == limit, f"Incomplete question {qid}")
        if phase == "delta":
            check(len(group) == 1 and last["sample"] == 1, "Delta must use exactly one draw")
    for suffix in ("", ".eligible"):
        seen = set()
        for row in jsonlines(root / phase / f"{name}{suffix}.jsonl"):
            qid = row["id"]
            check(qid in successful and qid not in seen, "Inconsistent accepted question")
            check(row["messages"] == successful[qid]["messages"], "Candidate transcript changed")
            seen.add(qid)
        check(seen == set(successful), "Eligible trajectories were dropped")
    return attempts, successful


def delta_ids(root):
    """The only permitted retry cohort is the failed subset of the completed CRON run."""
    review = root / "review"
    state = read(review / "cron.primary.json")
    check(state["dataset"] == "cron" and state["phase"] == "primary", "Wrong retry cohort")
    check(state["inputs"] == source_fingerprints(root, "cron", "primary"), "Primary artifacts changed")
    check(fingerprint(review / "cron.primary.jsonl") == state["accepted_sha256"], "Review changed")
    passed = {r["id"] for r in jsonlines(root / "primary/cron.eligible.jsonl")}
    recovered = {r["id"] for r in jsonlines(review / "cron.primary.jsonl")}
    allowed = set(strict_rows(root, "cron"))
    failed = state["failed_ids"]
    check(len(failed) == len(set(failed)) and set(failed) == allowed - (passed | recovered),
          "Invalid or repeated retry ID")
    return failed


def inspect_first16(root, engine, tokenizer, questions):
    """Replay the fixed 16 doubly rejected attempts offline. Never call a teacher."""
    from .clean_splits import OUT
    from .sft_data_gen import inspect_episode
    path = root / "cron_first16.json"
    if not path.exists():
        return
    info = read(path)
    source = OUT / "full/cron.attempts.jsonl"
    check(fingerprint(source) == info["source_sha256"], "Historic diagnostic source changed")
    original = list(jsonlines(source))
    check(len(info["records"]) == 16, "Unexpected diagnostic cohort")
    for item in info["records"]:
        row = original[item["log_line"] - 1]
        qa = questions[row["id"]]
        check(row["id"] == item["id"] and row["sample"] == item["sample"], "Wrong historic attempt")
        episode = BiLayerEnv(engine, tokenizer=tokenizer, max_turns=DEFAULT_MAX_TURNS, max_retries=0)
        episode.reset(qa.question, qa.hint)
        for m in row["messages"][2::2]:
            episode.step(m["content"])
        item["observations_equal"] = episode.messages == row["messages"]
        stats = inspect_episode(qa, episode, tokenizer)
        item["new_gate"] = stats["gate"]
        item["new_em"] = stats["exact_set_em"]
        item["observed_bindings"] = {
            eid: [[s.raw_ts, s.raw_te] for b in e.bindings for s in b.spans]
            for eid, e in episode.graph.edges.items()}
    info["same_observations"] = sum(r["observations_equal"] for r in info["records"])
    info["new_grounded"] = sum(r["new_gate"] == 1 for r in info["records"])
    info["new_exact"] = sum(r["new_em"] == 1 for r in info["records"])
    save_json(path, info)


def prior_multitq_review(root, table):
    """The v1 receipt already certifies each old replay. Only run the new questions."""
    old = root / "v1_1404"
    previous = strict_rows(old, "multitq")
    check(all(table.get(k) == row for k, row in previous.items()), "Changed v1 question")
    new_ids = set(table) - set(previous)
    extension = read(root / "strict/multitq.audit.json")["extension"]
    check(new_ids == set(extension["source_ids"]) and len(new_ids) == 480,
          "Wrong extension cohort")
    state = read(old / "review/multitq.primary.json")
    path = old / "review/multitq.primary.jsonl"
    check(state["inputs"] == source_fingerprints(old, "multitq", "primary") and
          state["accepted_sha256"] == fingerprint(path), "Invalid historical review")
    for suffix, field in (("requests", "question_id"), ("attempts", "id"), ("eligible", "id")):
        relative = f"primary/multitq.{suffix}.jsonl"
        prefix = (old / relative).read_bytes()
        with (root / relative).open("rb") as stream:
            check(stream.read(len(prefix)) == prefix, f"Overwritten {suffix} ledger")
            actual = {json.loads(line)[field] for line in stream}
        check(actual <= new_ids, f"Unexpected question appended to {suffix}")
        if suffix != "eligible":
            check(actual == new_ids, f"Missing extension question in {suffix}")
    kept = list(jsonlines(path))
    check(len(kept) == state["accepted"] == 524 and state["questions"] == len(previous) == 631 and
          not state["old_success_replay_rejections"], "Incomplete original MultiTQ review")
    rejected = list(jsonlines(old / "review/multitq.primary.rejected.jsonl"))
    return set(previous), kept, rejected, state["recovered"]


def review_corpus(root, name, phase, device, model):
    from .sft_data_gen import student_tokenizer
    check((name, phase) in PHASES, "Unsupported review")
    derived = root.name == "derived"
    proofs = {}
    if derived:
        from .derived_cron import verify_selection
        check((name, phase) == ("cron", "primary"), "Unsupported supplement")
        rows, evidence, _ = verify_selection(root.parent)
        table = {uid(row): row for row in rows}
        proofs = {row["id"]: row for row in evidence}
        check(all(r["question_id"] in table for r in jsonlines(root / "primary/cron.requests.jsonl")),
              "Question outside the independently audited supplement")
    else:
        table = strict_rows(root, name)
    expected = set(delta_ids(root)) if phase == "delta" else set(table)
    hints = read(CALIBRATION)[name]["hints"]
    folder = root if derived else root / "strict"
    questions = {q.qid: q for q in load_questions(folder / f"{name}.sft.jsonl",
                                                 split="train", hints=hints)}
    inputs = source_fingerprints(root, name, phase)
    attempts, passed = completed_attempts(root, name, phase, questions, expected)
    if phase == "delta":
        for record in jsonlines(root / "delta/cron.requests.jsonl"):
            check(record["question_id"] in expected and record["sample"] == 1, "Out of scope delta request")
    out = root / "review"
    out.mkdir(exist_ok=True)
    frozen, accepted, rejection, recovered = set(), [], [], []
    if name == "multitq" and (root / "multitq_extension.json").is_file():
        frozen, accepted, rejection, recovered = prior_multitq_review(root, table)
        print("Reusing", len(accepted), "passed reviews. Skipping", len(frozen), "v1 prompts.", flush=True)
    engine = HybridEngine(load_facts(paths(name, "train")[0]), model_name=model, device=device)
    tokenizer = student_tokenizer()
    if name == "cron" and phase == "primary" and not derived:
        inspect_first16(root, engine, tokenizer, questions)
    for i, (qid, source) in enumerate(table.items()):
        if qid not in expected or qid in frozen:
            continue
        # Prefer an already approved candidate. No other draw is needed after it passes.
        group = sorted(attempts[qid], key=lambda r: not r["passed"])
        for row in group:
            if not row.get("messages") or row.get("exact_set_em") != 1 or row.get("f1") != 1:
                continue
            try:
                info = replay_candidate(engine, tokenizer, questions[qid], row, proofs.get(qid))
            except ValueError as exc:
                rejection.append({"id": qid, "sample": row["sample"], "old_pass": row["passed"],
                                  "reason": str(exc)})
                continue
            if not row["passed"]:
                recovered.append(qid)
            accepted.append({"dataset": name, "id": qid, "split": "train", "source": source["source"],
                             "sft_key": source["sft_key"], "bucket": bucket(source), "phase": phase,
                             "sample": row["sample"], "corrected": info["corrected"],
                             "messages": row["messages"], "candidate_sha256": digest(row),
                             "replay_ok": True, "exact_set_em": 1.0, "set_f1": 1.0, "grounded": 1.0})
            if "readout_values" in info:
                accepted[-1]["readout_values"] = info["readout_values"]
            if derived:
                accepted[-1].update(phase="derived", bound_events_sha256=info["bound_events_sha256"])
            break
        if (i + 1) % 100 == 0:
            print(name, phase, i + 1, "checked", len(accepted), "retained", flush=True)
    check(inputs == source_fingerprints(root, name, phase), "Source changed during replay")
    ids = {r["id"] for r in accepted}
    check(len(accepted) == len(ids), "Duplicate accepted ID")
    # A prior success is never sent back to the teacher, even if a more precise
    # independent replay rejects it. Keep such cases separately for review.
    failed = expected - ids - set(passed)
    def priority(qid):
        item = table[qid]
        rare = item.get("answer_type") in ("subject", "object") and item.get("question_level") in ("medium", "complex")
        return (not rare, questions[qid].difficulty != "hard", qid)
    path = out / f"{name}.{phase}.jsonl"
    write(path, accepted)
    write(out / f"{name}.{phase}.rejected.jsonl", rejection)
    stats = {"dataset": name, "phase": phase, "inputs": inputs, "questions": len(expected),
             "frozen_questions": len(frozen), "reviewed_questions": len(expected - frozen),
             "previously_accepted": len(passed), "accepted": len(accepted), "recovered": recovered,
             "old_success_replay_rejections": sorted(set(passed) - ids),
             "failed_ids": sorted(failed, key=priority), "accepted_sha256": fingerprint(path)}
    save_json(out / f"{name}.{phase}.json", stats)
    print(json.dumps({k: len(v) if isinstance(v, list) else v for k, v in stats.items()
                      if k not in ("inputs", "accepted_sha256")}), flush=True)


def export_row(item, variant):
    messages = [dict(m, loss_mask=int(m["role"] == "assistant")) for m in item["messages"]]
    messages[0]["content"] = prompt_family("standard", messages[0]["content"])[variant]
    meta = {k: item[k] for k in ("id", "dataset", "sft_key", "source", "split", "bucket",
                                "corrected", "phase", "sample")}
    return dict(meta, prompt_variant=variant, messages=messages, loss_mask=[m["loss_mask"] for m in messages])


def retention(root, table, kept, reviews):
    counts = defaultdict(Counter)
    edits = Counter()
    for (name, _), r in table.items():
        c = counts[name + "/" + bucket(r)]
        c["train"] += 1
        c["input_no_answer"] += absent(r)
    for r in kept:
        c = counts[r["dataset"] + "/" + r["bucket"]]
        c[r["phase"]] += 1
        c["kept"] += 1
        c["corrected"] += r["corrected"]
        # A bind can align a surface relation or swap a direction automatically.
        # Count separately when the teacher actually issues a non-binding edit.
        operations = [op["op"] for m in r["messages"][2::2]
                      for tag, data in (parse_action(m["content"]),) if tag == "evolve"
                      for op in data["ops"] if not op["op"].startswith("bind_")]
        edits.update(operations)
        c["explicit_edit_trajectories"] += bool(operations)
        c["explicit_edit_ops"] += len(operations)
        c["bind_only_alignment"] += bool(r["corrected"] and not operations)
        c["no_answer"] += absent(table[r["dataset"], r["id"]])
    for row in jsonlines(root / "excluded_nonphysical.jsonl"):
        if row["part"] == "sft":
            counts[row["dataset"] + "/" + row["bucket"]]["excluded_nonphysical"] += 1
    fields = ("train", "primary", "delta", "kept", "corrected", "explicit_edit_trajectories",
              "explicit_edit_ops", "bind_only_alignment", "no_answer", "excluded_nonphysical")
    data = {b: {k: c[k] for k in fields} for b, c in sorted(counts.items())}
    census = {"buckets": data, "phases": reviews, "explicit_edit_ops": edits}
    lines = ["# Stage 1 留存统计", "", "每个训练题只计一次。补采列只统计新增成功轨迹，纠错比例仅供监控。",
             "图变化按环境的 corrected 标记统计，包含绑定证据时自动对齐关系或方向。显式改图按模型在 evolve 中发出非绑定编辑的轨迹数统计，两个指标可能重叠。",
             "来源隔离指缺少官方 train 物理来源的原候选题，不计入留存率分母。",
             "", "| 数据集与题型 | 独立 train | 首轮 | 补采新增 | 合格保留 | 留存率 | 图变化 | 显式改图 | No Answer | 来源隔离 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, c in [*sorted(counts.items()), ("合计", sum(counts.values(), Counter()))]:
        rate = f"{c['kept']/c['train']:.1%}" if c["train"] else "—"
        lines.append(f"| {name} | {c['train']} | {c['primary']} | {c['delta']} | {c['kept']} | {rate} | "
                     f"{c['corrected']} | {c['explicit_edit_trajectories']} | {c['no_answer']} | {c['excluded_nonphysical']} |")
    lines.extend(["", "## 显式改图操作次数", "", "| 操作 | 次数 |", "|---|---:|"])
    lines.extend(f"| `{op}` | {n} |" for op, n in sorted(edits.items()))
    if (root / "multitq_extension.json").is_file():
        old = root / "v1_1404"
        verify_lock(old, old / "retention.json", final=True)
        prior = read(old / "retention.json")["buckets"]
        ext = read(root / "multitq_extension.json")
        check(ext == read(root / "strict/multitq.audit.json")["extension"], "Extension metadata changed")
        check(all(data[k] == v for k, v in prior.items() if k.startswith("cron/")),
              "Official CRON comparison changed")
        comparison = {}
        lines.extend(["", "## MultiTQ 增量与第一版对照", "",
                      "原有 631 道候选题全部跳过。新增合格数以独立重放后正式导出为准。",
                      "", "| 题型 | 原候选 | 新增候选 | 现候选 | 原留存 | 新增合格 | 现留存 | 新题通过率 |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|"])
        for k in sorted(n for n in data if n.startswith("multitq/")):
            prev, now = prior[k], data[k]
            added, accepted = now["train"] - prev["train"], now["kept"] - prev["kept"]
            name = k.split("/", 1)[1]
            check(added == ext["by_type"].get(name, 0) and 0 <= accepted <= added,
                  "Invalid retention change for " + name)
            comparison[name] = dict(prior_train=prev["train"], added=added, train=now["train"],
                                    prior_kept=prev["kept"], accepted=accepted, kept=now["kept"])
        total = sum((Counter(v) for v in comparison.values()), Counter())
        check(total["added"] == 480 and total["prior_kept"] == 524, "Invalid MultiTQ baseline")
        census["multitq_extension"] = comparison
        for name, c in [*comparison.items(), ("合计", total)]:
            rate = f"{c['accepted']/c['added']:.1%}" if c["added"] else "—"
            lines.append(f"| {name} | {c['prior_train']} | {c['added']} | {c['train']} | "
                         f"{c['prior_kept']} | {c['accepted']} | {c['kept']} | {rate} |")
    save_json(root / "retention.json", census)
    (root / "RETENTION.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

def export(root):
    table = {(name, k): v for name in TASKS for k, v in strict_rows(root, name).items()}
    retained, phases = [], {}
    for name, phase in PHASES:
        if phase == "delta" and not delta_ids(root):
            continue
        state = read(root / "review" / f"{name}.{phase}.json")
        path = root / "review" / f"{name}.{phase}.jsonl"
        check(state["inputs"] == source_fingerprints(root, name, phase) and
              state["accepted_sha256"] == fingerprint(path), "Stale review")
        records = list(jsonlines(path))
        check(len(records) == state["accepted"], "Review does not match its count")
        if phase == "delta":
            check(state["questions"] == len(delta_ids(root)), "Incomplete delta coverage")
        else:
            check(state["questions"] == sum(n == name for n, _ in table), "Incomplete primary coverage")
        phases[f"{name}.{phase}"] = {k: state[k] for k in ("questions", "previously_accepted", "accepted",
                                                            "old_success_replay_rejections", "recovered")}
        retained.extend(records)
    check(len({(r["dataset"], r["id"]) for r in retained}) == len(retained) > 0, "Nonunique final SFT")
    old = root / "v1_1404"
    extended = (root / "multitq_extension.json").is_file()
    if extended:
        verify_lock(old, old / "replay_receipts.jsonl", final=True)
        by_id = {(r["dataset"], r["id"]): r for r in retained}
        prefix = []
        for receipt in jsonlines(old / "replay_receipts.jsonl"):
            r = by_id.pop((receipt["dataset"], receipt["id"]))
            check(digest(r["messages"]) == receipt["messages_sha256"], "v1 dialogue changed")
            prefix.append(r)
        extra = list(by_id.values())
        check(len(prefix) == 1404 and all(r["dataset"] == "multitq" for r in extra),
              "Expected only new MultiTQ dialogues after v1")
        random.Random(20261216).shuffle(extra)
        retained = prefix + extra
    else:
        random.Random(20261215).shuffle(retained)
    templates = prompt_family("standard", retained[0]["messages"][0]["content"])
    check(all(r["messages"][0]["content"] == templates["standard"] for r in retained),
          "Export each source protocol in a separate audited directory")
    for variant in templates:
        path = root / "strict" / f"sft.{variant}.jsonl"
        temp = path.with_suffix(".candidate")
        write(temp, (export_row(r, variant) for r in retained))
        if extended:
            baseline = old / "strict" / path.name
            verify_lock(old, baseline, final=True)
            check(temp.read_bytes().startswith(baseline.read_bytes()), "v1 export changed")
        temp.replace(path)
        (root / f"student.{variant}.txt").write_text(templates[variant] + "\n", encoding="utf-8")
    # The portable receipt log avoids moving API ledgers or rejected attempts.
    receipts = []
    for r in retained:
        entry = {k: v for k, v in r.items() if k != "messages"}
        entry["messages_sha256"] = digest(r["messages"])
        receipts.append(entry)
    receipt_path = root / "replay_receipts.jsonl"
    tmp = receipt_path.with_suffix(".candidate")
    write(tmp, receipts)
    if extended:
        check(tmp.read_bytes().startswith((old / receipt_path.name).read_bytes()), "Changed v1 receipts")
    tmp.replace(receipt_path)
    retention(root, table, retained, phases)
    report = audit(root, final=True)
    print(json.dumps(report["final_sft"], ensure_ascii=False))


def audit_dialogue(sample, receipt, src, variant, inputs):
    """Verify a student dialogue against its own source and replay evidence."""
    name = sample["dataset"]
    templates = prompt_family(variant, sample["messages"][0]["content"])
    system = templates[variant]
    check(all(sample[k] == receipt[k] for k in ("source", "dataset", "id", "sft_key", "split",
                                                 "bucket", "phase", "sample", "corrected")),
          "Replay receipt metadata mismatch")
    check(receipt["source"] == src["source"] and receipt["sft_key"] == src["sft_key"]
          and receipt["bucket"] == bucket(src) and receipt["split"] == "train", "Origin mismatch")
    check(receipt["replay_ok"] is True and receipt["grounded"] == receipt["exact_set_em"] ==
          receipt["set_f1"] == 1, "Failed trajectory in student export")
    check(sample["prompt_variant"] == variant, "Mixed student prompts")
    check(all(set(m) == {"role", "content", "loss_mask"} and
              type(m["loss_mask"]) is int and m["loss_mask"] == int(m["role"] == "assistant")
              for m in sample["messages"]), "Untrusted per-message mask")
    check(sample["loss_mask"] == [m["loss_mask"] for m in sample["messages"]], "Mask mismatch")
    hint = inputs[name]["hints"].get(format_key(src), "")
    q = src["question"] + (f"\nAnswerFormatHint: {hint}" if hint else "")
    value = check_messages(sample["messages"], system, q)
    canonical = [{"role": m["role"], "content": m["content"]} for m in sample["messages"]]
    canonical[0]["content"] = templates["standard"]
    check(digest(canonical) == receipt["messages_sha256"], "Unverified or modified dialogue")
    gold = answer_list(src)
    if isinstance(value, dict):
        pred = receipt.get("readout_values")
        check(templates is not LEGACY_PROMPTS and isinstance(pred, list) and pred
              and all(isinstance(x, str) and x.strip() for x in pred) and len(set(pred)) == len(pred),
              "Missing or invalid replayed readout values")
    else:
        check("readout_values" not in receipt, "Literal answer carrying a readout receipt")
        # A replay has checked the binding. A name containing commas stays one prediction.
        pred = [value] if len(gold) == 1 and normalize(value) == normalize(gold[0]) else parse_answer(value)
    scores = metrics(pred, gold)
    check(scores["f1"] == scores["exact_set_em"] == 1, "Final answer no longer matches the audited label")
    return pred


def audit_export(root, manifest, report, texts, ids):
    """Re-verify student transcripts against physical rows and the replay receipts."""
    f = root / "replay_receipts.jsonl"
    files = [f, root / "retention.json", root / "RETENTION.md"]
    census = read(root / "retention.json")
    receipts = list(jsonlines(f))
    check(len(receipts) == sum(r["kept"] for r in census["buckets"].values()) ==
          sum(r["accepted"] for r in census["phases"].values()) > 0, "Post-filter trimming detected")
    check(len(set((r["dataset"], r["id"]) for r in receipts)) == len(receipts), "Duplicate replay ID")
    inputs = read(CALIBRATION)
    texts["sft"].clear()
    ids["sft"].clear()
    for variant in STUDENT_PROMPTS:
        path = root / "strict" / f"sft.{variant}.jsonl"
        prompt_file = root / f"student.{variant}.txt"
        system = prompt_file_family(prompt_file, variant)[variant]
        files.extend([path, prompt_file])
        count = 0
        for sample, receipt in zip(jsonlines(path), receipts, strict=True):
            check(sample["messages"][0]["content"] == system, "Student prompt file differs from sample")
            name, qid = sample["dataset"], sample["id"]
            src = manifest[name, qid]
            audit_dialogue(sample, receipt, src, variant, inputs)
            texts["sft"].add(key(src))
            ids["sft"].add((name, src["source"]["id"]))
            count += 1
        check(count == len(texts["sft"]) == len(ids["sft"]) == len(receipts),
              "Duplicate or missing SFT rows")
    report["final_sft"] = {"rows": len(receipts), "physical_train": len(receipts),
                           "replay_passed": len(receipts), "qualified_kept": len(receipts),
                           "quota_dropped": 0, "by_dataset": Counter(r["dataset"] for r in receipts),
                           "corrected": sum(r["corrected"] for r in receipts),
                           "no_answer": sum(absent(manifest[r["dataset"], r["id"]]) for r in receipts),
                           "per_message_masks": True, "variants": list(STUDENT_PROMPTS)}
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=STAGE)
    parser.add_argument("--dataset", choices=TASKS)
    parser.add_argument("--phase", choices=("primary", "delta"), default="primary")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--e5", default=str(E5))
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    if args.export:
        if args.dataset:
            parser.error("Export combines both data sets. Omit --dataset")
        export(args.root)
    elif args.dataset:
        review_corpus(args.root, args.dataset, args.phase, args.device, args.e5)
    else:
        parser.error("Choose --dataset to replay or --export to assemble the reviewed dialogues")


if __name__ == "__main__":
    main()
