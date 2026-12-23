"""Offline action replay and lossless migration of the two audited SFT exports."""
from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from .bi_layer_env import BiLayerEnv, DEFAULT_MAX_TURNS
from .clean_splits import TASKS, check, fingerprint, jsonlines, read, write
from .datasets import load_facts, load_questions, paths
from .derived_cron import DERIVED, MIXED, _audit_retained, _combined_info
from .export_sft import CALIBRATION, export_row, replay_candidate
from .hybrid_engine import HybridEngine
from .prompts import PROTOCOL, STUDENT_PROMPTS, parse_action
from .readout import readout
from .reward import is_refusal, metrics, normalize, parse_answer
from .rollout import E5, QWEN
from .train_sft import require_sft_file, upgrade_protocol
from .zero_leakage_audit import GRPO_PLAN, STAGE, audit, digest, save_json, verify_lock


def _originals(root):
    path = root / MIXED / "sft.standard.jsonl"
    require_sft_file(path)
    receipts = []
    for folder in (root, root / DERIVED):
        f = folder / "replay_receipts.jsonl"
        verify_lock(root, f, final=True)
        receipts.extend(jsonlines(f))
    for row, receipt in zip(jsonlines(path), receipts, strict=True):
        canonical = [{"role": m["role"], "content": m["content"]} for m in row["messages"]]
        check(receipt["messages_sha256"] == digest(canonical)
              and all(receipt[k] == row[k] for k in ("id", "dataset", "source", "phase", "sample")),
              "Source does not match its replay receipt")
        yield row, receipt


def _convert(graph, action, question, hint, previous_values=None):
    """Use only the original prediction and actual graph, never the gold label."""
    from .symbolic_conversion import choose_readout
    tag, value = parse_action(action)
    check(tag == "answer", "Expected a terminal answer")
    if isinstance(value, dict):
        pred = readout(graph, value)
        check(pred == previous_values, "Prior symbolic values changed during replay")
        if value["op"] != "project" or "var" in value:
            return action, pred
    else:
        check(previous_values is None, "Literal answer carrying symbolic values")
        pred = parse_answer(value, graph)
    spec = choose_readout(graph, pred, question=question, hint=hint)
    if spec is None:
        return action, previous_values
    if previous_values is not None and ("var" not in spec or readout(graph, spec) != pred):
        return action, previous_values
    values = readout(graph, spec)
    check(metrics(values, pred)["exact_set_em"] == 1, "Non-equivalent readout")
    if spec["op"] != "project" and not is_refusal(pred):
        check(list(map(normalize, values)) == list(map(normalize, pred)), "Changed answer order")
    prefix, marker, suffix = action.partition("<answer>")
    encoded = json.dumps(spec, ensure_ascii=False, separators=(",", ":"))
    return prefix + marker + encoded + "</answer>" + suffix.partition("</answer>")[2], values


def refresh_row(row, receipt, qa, engine, tokenizer, proof=None):
    # Rebuild every observation. Old messages are never injected as evidence.
    actions = [m["content"] for m in upgrade_protocol(row)["messages"][2::2]]
    env = BiLayerEnv(engine, tokenizer=tokenizer, max_retries=0)
    env.reset(qa.question, qa.hint)
    check(env.messages[1]["content"] == row["messages"][1]["content"], "Question or hint changed")
    for action in actions[:-1]:
        env.step(action)
        check(not env.done and not env.error, f"Turn {env.turns} failed: {env.error}")
    action, values = _convert(env.graph, actions[-1], qa.question, qa.hint, receipt.get("readout_values"))
    env.step(action)
    check(env.done and not env.error and env.answer is not None, f"Bad terminal step: {env.error}")
    # A second fresh environment validates every observation, EM/F1, grounding and proof.
    info = replay_candidate(engine, tokenizer, qa, {"messages": env.messages}, proof)
    check(info.get("readout_values") == values and info["corrected"] == receipt["corrected"],
          "Replay values or graph correction history changed")
    if proof is not None:
        check(env.readout_spec is not None and env.readout_spec["op"] == proof["operation"]
              and values == ["No Answer"], "Refusal requires an equivalent symbolic operation")
        check(info["bound_events_sha256"] == receipt["bound_events_sha256"], "Refusal evidence changed")
    updated = dict(receipt, previous_messages_sha256=receipt["messages_sha256"],
                   messages_sha256=digest(env.messages), protocol=PROTOCOL)
    if values is not None:
        updated["readout_values"] = values
    return dict(updated, messages=env.messages)


def replay_dataset(root, work, dataset, engine, tokenizer):
    hints = read(CALIBRATION)[dataset]["hints"]
    questions = {}
    for part in (("strict", DERIVED) if dataset == "cron" else ("strict",)):
        path = root / part / f"{dataset}.sft.jsonl"
        verify_lock(root, path, final=True)
        for qa in load_questions(path, split="train", hints=hints):
            check(qa.qid not in questions, "Duplicate source ID")
            questions[qa.qid] = qa
    proofs = {}
    if dataset == "cron":
        path = root / DERIVED / "cron.proofs.jsonl"
        verify_lock(root, path, final=True)
        proofs = {p["id"]: p for p in jsonlines(path)}
    work.mkdir(parents=True, exist_ok=True)
    target = work / f"{dataset}.replayed.jsonl"
    check(not target.exists(), "Use a fresh work directory for a new replay")
    failures, accepted = [], []
    for row, receipt in _originals(root):
        if row["dataset"] != dataset:
            continue
        qid = row["id"]
        try:
            proof = proofs[qid] if row["phase"] == DERIVED else None
            accepted.append(refresh_row(row, receipt, questions[qid], engine, tokenizer, proof))
        except (ValueError, KeyError) as exc:
            failures.append({"id": qid, "reason": str(exc)[:240]})
            if len(failures) < 6:
                print(dataset, failures[-1], flush=True)
        if (len(accepted) + len(failures)) % 100 == 0:
            print(dataset, "passed", len(accepted), "failed", len(failures), flush=True)
    if failures:
        write(work / f"{dataset}.failures.jsonl", failures)
        raise ValueError(f"{len(failures)} failed replays. No partial export allowed")
    tmp = target.with_suffix(".partial")
    write(tmp, accepted)
    tmp.replace(target)
    save_json(work / f"{dataset}.replayed.json", {"sha256": fingerprint(target), "rows": len(accepted)})
    print(dataset, "passed", len(accepted), "symbolic", sum("readout_values" in r for r in accepted))


def _collect(root, work):
    results = {}
    for name in TASKS:
        path = work / f"{name}.replayed.jsonl"
        meta = read(work / f"{name}.replayed.json")
        check(meta["sha256"] == fingerprint(path), "Replay output hash mismatch")
        rows = list(jsonlines(path))
        check(meta["rows"] == len(rows), "Missing replay rows")
        for r in rows:
            ident = name, r["id"]
            check(name == r["dataset"] and ident not in results, "Duplicate or foreign replay")
            results[ident] = r
    for row, original in _originals(root):
        r = results.pop((row["dataset"], row["id"]))
        replaced = {"messages_sha256", "previous_messages_sha256", "protocol"}
        check(all(r[k] == v for k, v in original.items() if k not in replaced)
              and r["protocol"] == PROTOCOL
              and r["previous_messages_sha256"] == original["messages_sha256"]
              and r["messages_sha256"] == digest(r["messages"]), "Changed replay identity")
        yield r
    check(not results, "Unexpected additional replay")


def assemble(root, work, output):
    """Publish a separate immutable selection only after re-auditing both tracks."""
    check(not output.exists(), "Refusing to replace a previous selection")
    old = read(root / "zero_leakage_audit.json")
    retained = list(_collect(root, work))
    pure = [r for r in retained if r["phase"] != DERIVED]
    extra = [r for r in retained if r["phase"] == DERIVED]
    check(pure + extra == retained and len(retained) == old["combined_sft"]["rows"], "Order changed")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".sft-") as tmp:
        dest = Path(tmp)
        for rel, expected in old["files"].items():
            p = Path(rel)
            check(not p.is_absolute() and ".." not in p.parts, "Invalid manifest path")
            check(fingerprint(root / p) == expected, f"Source changed: {rel}")
            (dest / p).parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(root / p, dest / p)
        shutil.copyfile(root / "zero_leakage_audit.json", dest / "zero_leakage_audit.json")
        if (dest / GRPO_PLAN).is_file():
            plan = read(dest / GRPO_PLAN)
            plan["max_turns"] = DEFAULT_MAX_TURNS
            save_json(dest / GRPO_PLAN, plan)
        for variant, system in STUDENT_PROMPTS.items():
            (dest / f"student.{variant}.txt").write_text(system + "\n", encoding="utf-8")
            for folder, records in (("strict", pure), (DERIVED, extra), (MIXED, retained)):
                write(dest / folder / f"sft.{variant}.jsonl", (export_row(r, variant) for r in records))
        for folder, records in ((dest, pure), (dest / DERIVED, extra)):
            write(folder / "replay_receipts.jsonl",
                  ({k: v for k, v in r.items() if k != "messages"} for r in records))
        verified, _, _ = _audit_retained(dest, persist=True)
        census = read(dest / "retention.json")
        census.update(derived=verified, combined=_combined_info(old["final_sft"], verified))
        stats = {}
        for name in TASKS:
            rows = [r for r in retained if r["dataset"] == name]
            ops = Counter(parse_action(r["messages"][-1]["content"])[1]["op"]
                          for r in rows if "readout_values" in r)
            stats[name] = dict(rows=len(rows), symbolic=sum(ops.values()), by_op=ops,
                               literal=len(rows)-sum(ops.values()), actions=sum(len(r["messages"][2::2]) for r in rows))
        census["refresh"] = dict(protocol=PROTOCOL, by_dataset=stats,
                                 source_sha256=old["files"][MIXED + "/sft.standard.jsonl"])
        save_json(dest / "retention.json", census)
        with (dest / "RETENTION.md").open("a", encoding="utf-8") as f:
            print("\n## 离线重放与符号读出\n\n| 数据集 | 通过 | 符号读出 | 文本读出 |\n|---|---:|---:|---:|", file=f)
            for name, s in stats.items():
                print(f"| {name} | {s['rows']} | {s['symbolic']} | {s['literal']} |", file=f)
        report = audit(dest, final=True, include_derived=True)
        check(report["combined_sft"] == old["combined_sft"], "Lost or changed training population")
        check(not output.exists(), "Selection already exists")
        dest.rename(output)
    print(json.dumps(stats), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=STAGE)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--e5", type=Path, default=E5)
    parser.add_argument("--tokenizer", type=Path, default=QWEN)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dataset", choices=TASKS)
    mode.add_argument("--assemble", type=Path, metavar="NEW_STAGE")
    args = parser.parse_args()
    os.umask(0o077)
    if args.assemble:
        assemble(args.root, args.work, args.assemble)
        return
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer), local_files_only=True)
    engine = HybridEngine(load_facts(paths(args.dataset, "train")[0]), model_name=args.e5, device=args.device)
    replay_dataset(args.root, args.work, args.dataset, engine, tokenizer)


if __name__ == "__main__":
    main()
