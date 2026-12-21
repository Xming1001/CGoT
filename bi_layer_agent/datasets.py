"""Read the existing MultiTQ and TimelineKGQA corpora without importing a solver."""
from __future__ import annotations

import csv
import json
import os
import sys
import warnings
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .schema import ReversedInterval, TemporalFact, parse_span

ROOT = Path(__file__).resolve().parents[1]
# External corpora or the self-contained B200 bundle.
BASE = Path(os.environ.get("BILAYER_TEMPR1", ROOT / "Temp-R1-vllm085")).expanduser().resolve()
DATA = Path(os.environ.get("BILAYER_DATA", BASE / "data")).expanduser().resolve()
CORPUS = Path(os.environ.get("BILAYER_CORPUS", BASE / "corpus")).expanduser().resolve()
RUNS = Path(os.environ.get("BILAYER_RUNS", ROOT / "bi_layer_agent/runs")).expanduser().resolve()
TIMELINE = DATA / "TimelineKGQA"
DATASETS = ("multitq", "cron", "icews")


def paths(dataset, split):
    if dataset == "multitq":
        name = "train_MULTITQ" if split == "train" else split
        return CORPUS / "full_kg.jsonl", DATA / f"MultiTQ/{name}.json"
    if dataset == "cron":
        name = {"test": "test_cron_questions", "train": "unified_kg_cron_questions_train"}
        return CORPUS / "unified_kg_cron.csv", TIMELINE / (name.get(
            split, "unified_kg_cron_questions_all") + ".json")
    if dataset == "icews":
        sources = sorted(p for p in TIMELINE.glob("icews-actor-official-*") if p.is_dir())
        if len(sources) != 1:
            raise ValueError(f"Expected one icews-actor-official-* directory in {TIMELINE}, found {len(sources)}")
        source = sources[0]
        name = ("test_icews_actor_questions" if split == "test"
                else "unified_kg_icews_actor_questions_all")
        return source / "unified_kg_icews_actor.csv", source / (name + ".json")
    raise ValueError(f"Unknown dataset {dataset}")


def rows(path, split=None):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        suffix = Path(path).suffix
        if suffix == ".csv":
            source = csv.DictReader(stream)
        elif suffix == ".jsonl":
            source = (json.loads(line) for line in stream if line.strip())
        else:
            source = json.load(stream)
        for row in source:
            if not split or row.get("split", split) == split:
                yield row


def date_label(value):
    """Keep the source spelling. Only schema._endpoint maps it to an ordinal."""
    return str(value)


def load_facts(path, *, rejected=None, rejected_rows=None):
    """Keep original order and optionally collect source rows for offline auditing."""
    cached = lru_cache(maxsize=65536)(parse_span)
    invalid = {"reversed": [], "missing_endpoint": []}
    for i, row in enumerate(rows(path)):
        start = row.get("start_time", row.get("date", row.get("ts", row.get("timestamp"))))
        end = row.get("end_time", row.get("te", start))
        s = row.get("subject", row.get("subj"))
        r = row.get("predicate", row.get("relation", row.get("rel")))
        o = row.get("object", row.get("obj"))
        if None in (s, r, o):
            raise ValueError(f"Missing triple in {path} row {i}")
        if not all(label.strip() for label in (s, r, o)):
            reason = "missing_endpoint"
        else:
            try:
                span = cached(date_label(start), date_label(end))
            except ReversedInterval:
                reason = "reversed"
            except ValueError:
                reason = "invalid_date"
            else:
                yield TemporalFact(int(row.get("fact_id", row.get("id", i))),
                                   sys.intern(s), sys.intern(r), sys.intern(o), span)
                continue
        invalid.setdefault(reason, []).append(row.get("id", i))
        if rejected_rows is not None:
            rejected_rows.append((reason, row))
    if rejected is not None:
        rejected.update(invalid)
    else:
        for reason, ids in invalid.items():
            if ids:
                warnings.warn(f"{path}: excluded {len(ids)} records ({reason})")


@dataclass(frozen=True)
class QA:
    question: str
    answers: list[str]
    difficulty: str
    kind: str
    qid: str
    hint: str = ""
    level: str = ""
    null_answer: bool = False
    # Only used by the terminal verifier. Never included in the policy context.
    required_events: tuple[str, ...] = ()


def is_null_answer(row):
    """An explicit JSON null is distinct from an absent label or an empty list."""
    key = "answers" if "answers" in row else "answer"
    return key in row and row[key] is None


def answer_list(row, *, split=None):
    test = (split or row.get("split")) == "test"
    if test and is_null_answer(row):
        return ["No Answer"]
    labels = row.get("answers", row.get("answer"))
    if not isinstance(labels, list):
        labels = [labels]
    answers = [str(a) for a in labels if a is not None]
    if test and not any(a.strip() for a in answers):
        raise ValueError(f"Missing test answer for ID {row.get('quid', row.get('id'))}")
    return answers


def official_test_ids(path):
    """Read every official test ID, including the subset explicitly labeled null."""
    seen, null_ids = set(), set()
    for row in rows(path):
        qid = str(row.get("quid", row.get("id")))
        if (row.get("split", "test") != "test" or qid == "None" or qid in seen
                or not row.get("question", "").strip()):
            raise ValueError("Official test requires unique IDs and nonempty questions")
        seen.add(qid)
        answer_list(row, split="test")
        if is_null_answer(row):
            null_ids.add(qid)
    return seen, null_ids


def icews_test_info():
    """Validate the exact offline OOD inputs and report the full test denominator."""
    kg, qa = paths("icews", "test")
    for path in (kg, qa):
        if not path.is_file():
            raise FileNotFoundError(f"Missing ICEWS test input: {path}")
    facts = sum(1 for _ in load_facts(kg))
    seen, null_ids = official_test_ids(qa)
    if not facts or not seen:
        raise ValueError("Empty ICEWS graph or no scorable test questions")
    return {"dataset": "icews", "split": "test", "facts": facts, "raw": len(seen),
            "scored": len(seen), "unlabeled": 0, "null_answers": len(null_ids)}


def format_key(row):
    kind = row.get("answer_type", "")
    if kind == "time":
        return f"time/{row.get('time_level', '')}"
    if kind in ("relation_duration", "relation_ranking"):
        return f"{kind}/{row.get('temporal_relation', '')}/{row.get('question_level', '')}"
    return kind


def load_questions(path, *, split=None, hints=None, paraphrase=False):
    for i, row in enumerate(rows(path, split)):
        answers = answer_list(row, split=split)
        if not answers:
            continue
        level = row.get("qlabel", row.get("question_level", row.get("difficulty", "hard")))
        difficulty = "easy" if level.casefold() in ("single", "simple", "easy") else "hard"
        question = (row.get("paraphrased_question") if paraphrase else None) or row["question"]
        kind = row.get("qtype") or row.get("temporal_relation") or row.get("kind", level)
        yield QA(question, answers, difficulty, kind, str(row.get("quid", row.get("id", i))),
                 (hints or {}).get(format_key(row), ""), level, null_answer=is_null_answer(row))
