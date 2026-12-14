"""Read published splits locally, construct disjoint RL panels and check test coverage."""
import gzip
import json
import os
import random
import re
from collections import defaultdict
from pathlib import Path
from unicodedata import normalize

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.getenv("DATA_ROOT", ROOT / "data")).expanduser()
POINT = DATA / "MultiTQ"
TIMELINE = DATA / "TimelineKGQA"
NAMES = {"multitq": "MultiTQ", "cron": "TimelineCRON", "icews": "TimelineICEWS"}
KG = {"multitq": POINT / "kg/full.txt", "cron": TIMELINE / "unified_kg_cron.csv",
      "icews": TIMELINE / "unified_kg_icews_actor.csv"}
EXPECTED = {"multitq": (54584, 0), "cron": (8344, 198), "icews": (14621, 80)}
LEVELS = ("simple", "medium", "complex")
POINT_TYPES = ("before_last", "after_first", "equal_multi", "equal", "before_after", "first_last")
SEED = 73963


def data_path(path):
    packed = path.with_name(path.name + ".gz")
    return packed if packed.is_file() else path


def load_json(path):
    path = data_path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def key(text):
    return " ".join(re.findall(r"[^\W_]+", normalize("NFKC", text).casefold()))


def sft_rows(name, split):
    path = ROOT / "sft" / name / (split + ".jsonl")
    with path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if [x["role"] for x in row["messages"]] != ["system", "user", "assistant"]:
                raise ValueError(f"Invalid SFT messages in {path}")
            yield row


def split_rows(name, split):
    if name == "multitq":
        return load_json(POINT / "questions" / (split + ".json"))
    path = KG[name].with_name(KG[name].stem + "_questions_all.json")
    return [r for r in load_json(path) if r["split"] == split]


def ident(r):
    return r["quid"] if "quid" in r else r["id"]


def sample(r):
    point = "quid" in r
    gold = r["answers"] if point else ([r["answer"]] if r["answer"] is not None else None)
    if gold is None:
        if r["answer_type"] != "relation_duration":
            raise ValueError(f"Unexpected null for {ident(r)}")
    elif not isinstance(gold, list) or not gold or not all(isinstance(v, str) and v.strip() for v in gold):
        raise ValueError(f"Unexpected label for {ident(r)}")
    if not r["question"].strip():
        raise ValueError(f"Empty question for {ident(r)}")
    return {"id": ident(r), "question": r["question"], "expected": gold,
            "level": r["qlabel"] if point else r["question_level"],
            "answer_type": r["answer_type"], "type": r["qtype"] if point else r["question_type"]}


def test_rows(name):
    rows = [sample(r) for r in split_rows(name, "test")]
    size = (len(rows), sum(r["expected"] is None for r in rows))
    if size != EXPECTED[name] or len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"Expected {EXPECTED[name]} (test rows, null durations), got {size}. Check the official files.")
    return rows


def event_group(r):
    return tuple(sorted(r["events"]))


def task(r):
    kind, relation = r["answer_type"], r["temporal_relation"]
    if (kind, relation) == ("relation_duration", "duration"):
        kind, relation = "relation_union_or_intersection", "intersection"
    aliases = {"X fi Y": "X f Y", "X si Y": "X s Y", "duration_during": "X d Y"}
    return event_group(r), kind, tuple(sorted(aliases.get(a, a) for a in (relation or "").split("&")))


def schedule(name, steps, width, seed=SEED):
    """No RL downloads or precomputed rollout files. Only official train rows are updated."""
    if name not in {"multitq", "cron"} or min(steps, width) < 1:
        raise ValueError("Check training dataset, steps and width")
    rng = random.Random(seed)
    point = name == "multitq"
    train = split_rows(name, "train")
    dev = split_rows(name, "dev" if point else "validation")
    test = split_rows(name, "test")
    blocked_ids = {r["id"] for split in ("train", "validation") for r in sft_rows(name, split)}
    previous = [r for r in train if ident(r) in blocked_ids]
    if len(previous) != len(blocked_ids):
        raise ValueError("The SFT IDs do not match the official training data")
    blocked_text = set()
    blocked_tasks = set()

    def exclude(rows):
        for r in rows:
            blocked_ids.add(ident(r))
            for field in ("question", "paraphrased_question"):
                if r.get(field):
                    blocked_text.add(key(r[field]))
            if not point:
                blocked_tasks.add(task(r))

    exclude(previous)
    exclude(test)
    del test
    for split in ("train", "validation"):
        for r in sft_rows(name, split):
            content = r["messages"][1]["content"]
            question = (content.splitlines()[0][len("Question: "):] if content.startswith("Question: ")
                        else json.loads(content.splitlines()[0])["question"])
            blocked_text.add(key(question))

    def eligible(r):
        return (ident(r) not in blocked_ids and key(r["question"]) not in blocked_text
                and (point or task(r) not in blocked_tasks))

    # Hold out 100 examples per question type or 200 per difficulty.
    quotas = dict.fromkeys(POINT_TYPES, 100) if point else dict.fromkeys(LEVELS, 200)
    previous_groups = set() if point else {event_group(r) for r in previous}
    held_groups = set()
    panel = []
    rng.shuffle(dev)
    for r in dev:
        label = r["qtype"] if point else r["question_level"]
        if not quotas[label] or not eligible(r) or (not point and event_group(r) in previous_groups):
            continue
        panel.append(sample(r))
        quotas[label] -= 1
        blocked_text.add(key(r["question"]))
        if not point:
            held_groups.add(event_group(r))
        if len(panel) == 600:
            break
    if any(quotas.values()):
        raise ValueError(f"Insufficient validation data: {quotas}")
    exclude(dev)

    rng.shuffle(train)
    pools = defaultdict(list)
    seen = set()
    for r in train:
        if not eligible(r):
            continue
        q = key(r["question"])
        if not q or q in seen:
            continue
        if not point:
            if event_group(r) in held_groups:
                continue
            # Exclude defective entity prompts that already give away their answer.
            if r["answer_type"] in ("subject", "object") and f" {key(r['answer'])} " in f" {q} ":
                continue
        seen.add(q)
        pools[r["qtype"] if point else r["question_level"]].append(r)

    # Keep the original 16-question curriculum and scale its phase boundaries for short runs.
    rows = []
    mix = [k for k, n in zip(POINT_TYPES, (16, 13, 10, 9, 8, 8)) for _ in range(n)]
    rng.shuffle(mix)
    for step in range(steps):
        if point:
            labels = [mix[(step * width + i) % len(mix)] for i in range(width)]
        else:
            phase = step / steps
            pattern = (("simple",) if phase < 1/6 else ("medium", "complex") if phase < 2/3
                       else ("simple",)*2 + ("medium",)*3 + ("complex",)*3)
            labels = [pattern[i % len(pattern)] for i in range(width)]
        rng.shuffle(labels)
        for label in labels:
            if not pools[label]:
                raise ValueError(f"Insufficient distinct {label} questions for this schedule")
            rows.append(sample(pools[label].pop()))
    if len({r["id"] for r in rows + panel}) != len(rows) + len(panel):
        raise ValueError("Unexpected repeated question ID")
    return rows, panel
