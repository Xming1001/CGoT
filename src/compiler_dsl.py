"""Few-shot functional event DSL compiler and a single bounded retry."""

import ast
import json
import re
from time import perf_counter
from unicodedata import normalize

from dsl import parse_dsl
from solver import RELATIONS, time_bounds

TOKENS = re.compile(r"[^\W_]+|[^\w\s]", re.UNICODE)


def label_token(value):
    return normalize("NFKC", value).casefold()


class EntitySpans:
    """Token trie of KG labels, with longest matching labels first."""

    def __init__(self, names):
        self.root = {}
        self.lookup_ms = []
        for name in names:
            parts = [label_token(match.group()) for match in TOKENS.finditer(name)]
            if not parts or len(name) < 2 or all(part.isdecimal() for part in parts):
                continue
            current = self.root
            for part in parts:
                current = current.setdefault(part, {})
            current[None] = True

    def find(self, question, max_spans=10):
        started = perf_counter()
        tokens = list(TOKENS.finditer(question))
        keys = [label_token(token.group()) for token in tokens]
        matches = []
        for start in range(len(keys)):
            current = self.root
            for end in range(start, len(keys)):
                current = current.get(keys[end])
                if current is None:
                    break
                if None in current:
                    matches.append((start, end))
        claimed = set()
        selected = []
        for start, end in sorted(matches, key=lambda span: (span[0] - span[1], span[0])):
            covered = set(range(start, end + 1))
            if not claimed & covered:
                claimed.update(covered)
                selected.append((start, question[tokens[start].start():tokens[end].end()]))
                if len(selected) >= max_spans:
                    break
        self.lookup_ms.append((perf_counter() - started) * 1000)
        return list(dict.fromkeys(value for _, value in sorted(selected)))


SYSTEM = """Write only a temporal query program, usually 2–6 lines. Preserve question text names, and do not answer it. Each fact is subject, KG relation, object; put ?x only in the asked-for slot. Define an event before referring to it. Every program ends with one return.
E1 = fact("person", "relation", "organization")
E2 = fact(?x, "relation", "organization")
constrain(E2, AFTER, E1)
return select(?x, E2)

constrain(target, relation, reference): target BEFORE/AFTER reference uses strictly separated intervals. DURING/CONTAINS includes endpoints. EQUAL matches endpoints; MEETS ends when reference starts; MET_BY is its inverse. OVERLAPS starts earlier and ends inside reference; INTERSECTS is any overlap. Also SAME_START, SAME_END, STARTS, FINISHES and inverses. For same calendar period add granularity=year/month/day to SIMULTANEOUS; use exclude_same_fact=True when the question asks for another matching fact.
window(E1, "2003", "2003", DURING) adds a calendar filter. Use quoted year, month, date, or None for an open bound. Date-range queries with explicitly stated event endpoints use EQUAL. first(E1) / last(E1) selects the first/last event after its filters. Optional second argument end_time selects by ending date.
Return select(?x,E1), start_time(E1), end_time(E1), time_range(E1), duration(E1), avg_duration(E1,E2), sum_duration(E1,E2), duration_compare(E1,E2), count(E1), or rank_by(E1,E1,E2,key=end_time,order=asc) where the first argument is the ranked target and the remaining arguments form the group. For a shared or combined time range use time_range(E1,E2,combine=intersection/union), using one choice. start_time/end_time allow unit=month/year. Use asc for unspecified temporal rank. Do not guess dates, fill ?x, or add unasked constraints. Entity candidates are optional hints; ground from the wording.
"""

CRON_EXAMPLES = """Use the explicit relation wording. For example: actor -> position held -> office, award -> winner -> person. For directional "while" use OVERLAPS and for generic intersection use INTERSECTS.
Q: Who held the office of chancellor from 1201-01-01 to 1202-01-01?
E1 = fact(?x, "position held", "chancellor")
window(E1, "1201-01-01", "1202-01-01", EQUAL)
return select(?x, E1)
Q: What was the average duration that Ian Kells employed by Ravel Press and the Noro Prize winner Ada Nare?
E1 = fact("Ian Kells", "employer", "Ravel Press")
E2 = fact("Noro Prize", "winner", "Ada Nare")
return avg_duration(E1, E2)
"""

ICEWS_EXAMPLES = """All facts are actor -> Affiliation To -> organization. Keep actor/organization labels, including parentheses. The literal endpoints "beginning of time" and "end of time" are valid. For a shared period use time_range with combine=intersection; for an entity "at the same time" use EQUAL.
Q: Which organization was Ama Neves Affiliation Toed during Jon Kail Affiliation Toed Tudra Parliament?
E1 = fact("Jon Kail", "Affiliation To", "Tudra Parliament")
E2 = fact("Ama Neves", "Affiliation To", ?x)
constrain(E2, DURING, E1)
return select(?x, E2)
"""

POINT_EXAMPLES = """Facts occur on one day. Visitor -> make a visit -> host. A wish to meet -> express intent to meet or negotiate; actual negotiations -> engage in negotiation. Preserve relation wording. Before/after with an explicit month/year compares against the entire period.
Q: Who was the last to visit Rutavia before Anya Manes?
E1 = fact("Anya Manes", "make a visit", "Rutavia")
E2 = fact(?x, "make a visit", "Rutavia")
constrain(E2, BEFORE, E1)
last(E2)
return select(?x,E2)
Q: Who visited Tavrak in the same month as Carla Novi?
E1 = fact("Carla Novi", "make a visit", "Tavrak")
E2 = fact(?x, "make a visit", "Tavrak")
constrain(E2, SIMULTANEOUS, E1, granularity=month, exclude_same_fact=True)
return select(?x,E2)
"""


class DSLCompilerV2:
    def __init__(self, entity_spans=None):
        self.entity_spans = entity_spans

    def messages(self, question, dataset, feedback=None):
        examples = {"timelineicews": ICEWS_EXAMPLES, "multitq": POINT_EXAMPLES}.get(dataset.casefold(), CRON_EXAMPLES)
        user = f"Question: {question}"
        hints = self.entity_spans.find(question) if self.entity_spans else []
        if hints:
            user += f"\nDetected entity candidates: {json.dumps(hints, ensure_ascii=False)}"
        if feedback:
            user += f"\nRewrite the DSL. {feedback}"
        if dataset == "TimelineCRON":
            examples += CRON_OFFSET
        return [{"role": "system", "content": SYSTEM + examples}, {"role": "user", "content": user}]

    def parse(self, text, dataset):
        return parse_dsl(text, dataset, lambda module: normalize_syntax(module, dataset))


CRON_OFFSET = """Use an exact day offset for a stated number of days. For E2 exactly 30 days after E1, write offset_days(E2, 30, E1). For exactly 30 days before, write offset_days(E2, -30, E1).
"""

def symbol(node):
    if isinstance(node, ast.Name):
        return node.id
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def symbol_key(node):
    return (symbol(node) or "").casefold()


def call(node, name):
    return isinstance(node, ast.Call) and symbol_key(node.func) == name


def name(value):
    return ast.Name(id=value, ctx=ast.Load())


def date_literal(node):
    if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
        return False
    try:
        time_bounds(node.value)
    except ValueError:
        return False
    return True


def normalize_calendar(node, point):
    if not 3 <= len(node.args) <= 4 or not all(date_literal(value) for value in node.args[2:]):
        return
    relation = symbol_key(node.args[1]).upper()
    if relation not in RELATIONS or any(kw.arg not in {"unit", "granularity"} for kw in node.keywords):
        return
    start, end = node.args[2], node.args[-1]
    if point and relation in {"EQUAL", "SIMULTANEOUS"}:
        relation = "DURING"
    node.func = name("window")
    node.args = [node.args[0], start, end, ast.Constant(value=relation)]
    node.keywords = []


def normalize_offset(node):
    if len(node.args) != 4 or node.keywords:
        return
    target, relation, reference, days = node.args
    direction = symbol_key(relation)
    if direction not in {"before", "after"} or not isinstance(target, ast.Name) or not isinstance(reference, ast.Name):
        return
    if not isinstance(days, ast.Constant) or type(days.value) is not int or days.value <= 0:
        return
    offset = days.value if direction == "after" else -days.value
    node.func = name("offset_days")
    node.args = [target, ast.copy_location(ast.Constant(value=offset), days), reference]


def interval_terminal(value):
    function = symbol_key(value.func) if isinstance(value, ast.Call) else ""
    if function in {"intersection_range", "union_range"} and not value.keywords:
        value.func = name("time_range")
        value.keywords = [ast.keyword(arg="combine", value=ast.Constant(value=function.split("_", 1)[0]))]
    if not isinstance(value, ast.Tuple) or not value.elts:
        return value
    calls = value.elts
    if not all(call(part, "time_range") and len(part.args) >= 2 and
               all(isinstance(arg, ast.Name) for arg in part.args) for part in calls):
        return value
    options = [{kw.arg: symbol_key(kw.value) for kw in part.keywords} for part in calls]
    if options[0].get("combine") != "intersection" or any(option != options[0] for option in options):
        return value
    args = {arg.id: arg for part in calls for arg in part.args}
    merged = ast.Call(func=name("time_range"), args=list(args.values()), keywords=calls[0].keywords)
    return ast.copy_location(merged, value)


def normalize_syntax(module, dataset):
    point = dataset.casefold() == "multitq"
    timeline = dataset.casefold() in {"cron", "icews", "timelinecron", "timelineicews"}
    output = []
    for stmt in module.body:
        if isinstance(stmt, ast.Return):
            # Timeline's "duration ... jointly when" asks for the shared interval.
            # Only the nested, unitless form is shorthand. Numeric requests stay explicit.
            if (timeline and call(stmt.value, "duration") and not stmt.value.keywords
                    and len(stmt.value.args) == 1 and call(stmt.value.args[0], "intersection_range")):
                stmt.value = stmt.value.args[0]
            stmt.value = interval_terminal(stmt.value)
            value = stmt.value
            if point and call(value, "time_range") and len(value.args) == 1 and len(value.keywords) == 1:
                option = value.keywords[0]
                if option.arg == "unit" and symbol_key(option.value) in {"day", "month", "year"}:
                    value.func = name("start_time")
        if isinstance(stmt, ast.Expr) and call(stmt.value, "constrain"):
            node = stmt.value
            normalize_calendar(node, point)
            if call(node, "constrain"):
                normalize_offset(node)
            if call(node, "constrain") and len(node.args) > 3 and all(isinstance(arg, ast.Name) for arg in node.args[2:]):
                for ref in node.args[2:]:
                    edge = ast.Call(func=node.func, args=[*node.args[:2], ref], keywords=node.keywords)
                    output.append(ast.copy_location(ast.Expr(value=ast.copy_location(edge, node)), stmt))
                continue
        output.append(stmt)
    module.body = output
