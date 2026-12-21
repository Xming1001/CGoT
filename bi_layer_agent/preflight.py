"""Calibrate format-only hints on training labels, then audit the requested split."""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from .datasets import DATASETS, answer_list, date_label, format_key, is_null_answer, load_facts, paths, rows
from .reward import metrics
from .schema import NEG_INF, POS_INF, date_parts, format_day, ordinal_day, parse_span


def _shape(value):
    if re.fullmatch(r"\d+(st|nd|rd|th)", value):
        return "ordinal (1st, 2nd, ...)"
    if value.isdigit():
        return "integer"
    if re.fullmatch(r"[+-]?\d+-\d\d-\d\d", value):
        return "YYYY-MM-DD"
    if re.fullmatch(r"[+-]?\d+-\d\d", value):
        return "YYYY-MM"
    if " - " in value:
        return "end date - start date"
    if " and " in value:
        return "start date and end date"
    if value.startswith("(") and ", " in value:
        return "(start date, end date)"
    if re.fullmatch(r"\d+ years, \d+ months, \d+ days, \d+ hours, \d+ minutes, \d+ seconds", value):
        return "N years, N months, N days, N hours, N minutes, N seconds"
    if value in ("shorter", "longer", "equals"):
        return "shorter / longer / equals"
    if value in ("forever", "beginning of time", "end of time"):
        return "open"
    if re.fullmatch(r"\d+ (days?|years?)", value):
        return "number in " + value.split()[1]
    return "text"


def _rank_evidence(row, label):
    # Only calibration sees event annotations. Ties do not determine direction.
    events = row.get("events", [])
    if len(events) < 2:
        return None
    # ICEWS serializes some comma-containing entity names as multiple list items.
    dates, pieces = [], []
    for fragment in events:
        pieces.append(fragment)
        event = ", ".join(pieces)
        if event.count("|") >= 4:
            dates.append(parse_span(*(date_label(v) for v in event.rsplit("|", 2)[-2:])))
            pieces.clear()
    if pieces or len(dates) < 2:
        return "malformed"
    marks = [d.ts if row["temporal_relation"] == "rank_start_time" else d.te for d in dates]
    asc = 1 + sum(x < marks[0] for x in marks)
    desc = 1 + sum(x > marks[0] for x in marks)
    value = re.fullmatch(r"(\d+)(?:st|nd|rd|th)?", label)
    if not value or asc == desc:
        return None
    rank = int(value[1])
    return "ascending" if rank == asc else "descending" if rank == desc else "other"


def calibrate(path, split="train"):
    shapes, ranks = defaultdict(Counter), defaultdict(Counter)
    for row in rows(path, split):
        labels = answer_list(row)
        if not labels or labels == ["No Answer"]:
            continue
        key = format_key(row)
        if key in ("entity", "subject", "object"):
            shapes[key]["canonical name"] += 1
            if len(labels) > 1:
                shapes[key]["multiple"] += 1
            continue
        shape = _shape(labels[0])
        if key == "time/year" and shape == "integer":
            shape = "YYYY"
        shapes[key][shape] += 1
        if row.get("answer_type") == "relation_ranking":
            direction = _rank_evidence(row, labels[0])
            if direction:
                ranks[key][direction] += 1

    hints = {}
    for key, counts in shapes.items():
        forms = [form for form, _ in counts.most_common() if form not in
                 ("multiple", "open", "text")]
        if not forms:
            continue
        if "multiple" in counts:
            forms.append("JSON array for multiple answers")
        if "open" in counts:
            forms.append("open time labels for unbounded intervals")
        if key in ranks:
            direction = ranks[key].most_common(1)[0][0]
            if direction in ("ascending", "descending"):
                forms = [f"{forms[0]}, one-based {direction} rank"]
        hints[key] = " or ".join(forms)
    return {"hints": hints, "shapes": dict(shapes), "rank_direction": dict(ranks)}


def _cron_audit(excluded, rejected_rows, events, matched):
    """Compare annotations to source facts offline. No annotations enter model hints."""
    triples = set()
    endpoints = Counter(negative_year=0, zero_month=0, zero_day=0, invalid_date=0)
    widths = Counter()
    for reason, row in rejected_rows:
        details = excluded[reason]
        details.setdefault("relations", Counter())[row["predicate"]] += 1
        triple = tuple(row[key] for key in ("subject", "predicate", "object"))
        triples.add("|".join(triple))
        for key, label in zip(("subject", "predicate", "object"), triple):
            if not label.strip():
                details.setdefault("missing_fields", Counter())[key] += 1
        if row["id"] in details["sample_ids"]:
            details.setdefault("samples", []).append({k: row[k] for k in (
                "id", "subject", "predicate", "object", "start_time", "end_time")})
        for field in ("start_time", "end_time"):
            raw = date_label(row[field])
            try:
                value = parse_span(raw).ts
                if value in (NEG_INF, POS_INF):
                    endpoints["open"] += 1
                    continue
                year, month, day = date_parts(raw)
            except ValueError:
                endpoints["invalid_date"] += 1
                continue
            widths[str(len(raw.strip().lstrip("+-").split("-", 1)[0]))] += 1
            endpoints["negative_year"] += year < 0
            endpoints["zero_month"] += month == 0
            endpoints["zero_day"] += day == 0
            endpoints["before_1677"] += value < ordinal_day(1677, 1, 1)

    missing = events.keys() - matched
    return {
        "excluded_rows": len(rejected_rows), "excluded_unique_triples": len(triples),
        "excluded_date_endpoints": endpoints, "excluded_year_digit_counts": widths,
        "annotated_events": sum(events.values()), "unique_events": len(events),
        "matched_events": sum(events[event] for event in matched),
        "missing_events": sum(events[event] for event in missing),
        "events_sharing_excluded_triple": sum(
            count for event, count in events.items() if event.rsplit("|", 2)[0] in triples),
    }


def preflight(name, split="test"):
    kg, qa = paths(name, split)
    _, train = paths(name, "train")
    profile = calibrate(train)
    events, matched = Counter(), set()
    counts = Counter(unlabeled=0, null_answers=0)
    multi_example = None
    for row in rows(qa, split):
        if name == "cron":
            events.update(row.get("events", []))
        labels = answer_list(row, split=split)
        if not labels:
            counts["unlabeled"] += 1
            continue
        counts["null_answers"] += is_null_answer(row)
        counts["scored"] += 1
        counts[row.get("qlabel", row.get("question_level", "other"))] += 1
        if len(set(labels)) > 1:
            counts["multiple_answers"] += 1
            if multi_example is None:
                multi_example = labels
    dates = Counter()
    parts = lru_cache(maxsize=65536)(date_parts)
    earliest, latest = POS_INF, NEG_INF
    cutoff = ordinal_day(1677, 1, 1)
    rejected = {}
    rejected_rows = [] if name == "cron" else None
    n = 0
    for fact in load_facts(kg, rejected=rejected, rejected_rows=rejected_rows):
        n += 1
        if events:
            event = "|".join((fact.subj, fact.rel, fact.obj, fact.span.raw_ts, fact.span.raw_te))
            if event in events:
                matched.add(event)
        for value, raw in [(fact.span.ts, fact.span.raw_ts), (fact.span.te, fact.span.raw_te)]:
            if value in (NEG_INF, POS_INF):
                dates["open"] += 1
                continue
            year, month, day = parts(raw)
            dates["day" if day else "month" if month else "year"] += 1
            dates["before_1677"] += int(value < cutoff)
            if name == "cron":
                dates["negative_year"] += year < 0
                dates["zero_month"] += month == 0
                dates["zero_day"] += day == 0
            earliest, latest = min(earliest, value), max(latest, value)
    if not n or not counts["scored"]:
        raise ValueError("No facts or labeled questions")
    if multi_example:
        counts["multi_full"] = metrics(multi_example, multi_example)
        counts["multi_first_only"] = metrics(multi_example[:1], multi_example)
        if counts["multi_full"]["f1"] != 1 or counts["multi_first_only"]["exact_set_em"] != 0:
            raise ValueError("Unexpected multi-answer calibration")
    excluded = {reason: {"count": len(ids), "sample_ids": ids[:5]}
                for reason, ids in rejected.items()}
    if name == "cron":
        profile["cron_audit"] = _cron_audit(excluded, rejected_rows, events, matched)
    return {"dataset": name, "split": split, "facts": n, "date_endpoints": dates,
            "excluded": excluded,
            "first_finite": format_day(earliest), "last_finite": format_day(latest),
            "questions": counts, **profile}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=(*DATASETS, "all"), default="all")
    parser.add_argument("--split", default="test")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    for date in ("-0044-03-15", "0000-02-29", "0440-01-01", "1676-12-31"):
        if format_day(parse_span(date).ts) != date:
            raise ValueError(f"Ordinal round-trip failed for {date}")
    results = {}
    for name in DATASETS if args.dataset == "all" else (args.dataset,):
        report = preflight(name, args.split)
        print(json.dumps(report, ensure_ascii=False), flush=True)
        results[name] = report
    if args.output:
        args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
