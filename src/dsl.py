"""Parse the CGoT query DSL into the existing validated graph representation."""

import ast
import io
import re
import tokenize

from compiler import GRANULARITIES, OPERATORS, RANK_KEYS, normalize_graph
from solver import RELATIONS, time_bounds

VARIABLE_PREFIX = "_cgot_variable_"
NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*\Z")
VARIABLE = re.compile(r"\?([A-Za-z][A-Za-z0-9_]*)\Z")
ENDPOINT = r"(?:[0-9]{1,4}(?:-[0-9]{2}(?:-[0-9]{2})?)?|beginning of time|end of time)"
DATE_SUFFIX = re.compile(
    rf"(?P<relation>.+?)\s+from\s+(?P<start>{ENDPOINT})\s+(?:to|through)\s+"
    rf"(?P<end>{ENDPOINT})\Z", re.IGNORECASE,
)
FENCED = re.compile(r"\A```(?:dsl|python|py)?[^\S\r\n]*\r?\n(.*?)\r?\n```\Z",
                    re.IGNORECASE | re.DOTALL)
INTERROGATIVES = {
    "who", "whom", "what", "which", "where",
    "who/which organisation", "who/which organization",
    "who or which organisation", "who or which organization",
    *(f"{word} {kind}" for word in ("which", "what")
      for kind in ("actor", "country", "entity", "organisation", "organization", "person")),
}
MODIFIERS = {"constrain", "offset_days", "window", "time", "date", "first", "last"}
OPERATOR_NAMES = {name.casefold(): name for name in OPERATORS}
OPERATOR_NAMES["select"] = "SELECT_ENTITY"


class DSLError(ValueError):
    """Invalid syntax or graph semantics in a model-generated DSL position."""


def fail(node, message):
    raise DSLError(f"Line {getattr(node, 'lineno', 1)}: {message}")


def rewrite_variables(source):
    """Treat ?x as a name token outside strings and comments."""
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    except tokenize.TokenError as error:
        message, position = error.args
        raise DSLError(f"Line {position[0]}: {message}") from error
    except IndentationError as error:
        raise DSLError(f"Line {error.lineno}: {error.msg}") from error
    lines = source.splitlines(keepends=True)
    for index in reversed(range(len(tokens))):
        token = tokens[index]
        line, column = token.start
        if token.type == tokenize.NAME and token.string.startswith(VARIABLE_PREFIX):
            raise DSLError(f"Line {line}: reserved variable name")
        if token.type not in {tokenize.ERRORTOKEN, tokenize.OP} or token.string != "?":
            continue
        following = tokens[index + 1]
        if following.type != tokenize.NAME or token.end != following.start or not NAME.fullmatch(following.string):
            raise DSLError(f"Line {line}: expected an identifier immediately after '?'")
        text = lines[line - 1]
        lines[line - 1] = f"{text[:column]}{VARIABLE_PREFIX}{text[column + 1:]}"
    return "".join(lines)


def identifier(node):
    if isinstance(node, ast.Name) and NAME.fullmatch(node.id):
        return node.id
    fail(node, "expected an event identifier")


def call_name(node):
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        return node.func.id.casefold()
    fail(node, "expected a DSL function call")


def string(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.strip():
        return node.value.strip()
    fail(node, "expected a nonempty quoted string")


def symbol(node):
    return node.id if isinstance(node, ast.Name) else string(node)


def endpoint(node):
    if isinstance(node, ast.Constant) and node.value is None:
        return None
    value = string(node)
    try:
        time_bounds(value)
    except ValueError as error:
        fail(node, str(error))
    return value


def keyword_args(call, allowed=()):
    values = {}
    for keyword in call.keywords:
        if keyword.arg not in allowed or keyword.arg in values:
            fail(keyword, f"unexpected or repeated keyword {keyword.arg!r}")
        values[keyword.arg] = keyword.value
    return values


def arity(call, minimum, maximum):
    count = len(call.args)
    if not minimum <= count <= maximum:
        expected = str(minimum) if minimum == maximum else f"{minimum} to {maximum}"
        fail(call, f"{call_name(call)} expects {expected} positional arguments")


def variable(node):
    if isinstance(node, ast.Name) and node.id.startswith(VARIABLE_PREFIX):
        return node.id[len(VARIABLE_PREFIX):]
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        match = VARIABLE.fullmatch(node.value.strip())
        if match:
            return match.group(1)
    return None


def role(node):
    alias = variable(node)
    if alias or (isinstance(node, ast.Constant) and node.value is None):
        return None, alias
    value = string(node)
    normalized = " ".join(value.casefold().removesuffix("?").split())
    if normalized in INTERROGATIVES or value == "?":
        return None, None
    return value, None


def relation_label(value, dataset, call):
    match = DATE_SUFFIX.fullmatch(value)
    if not match:
        return value, {}
    spans = [match["start"], match["end"]]
    try:
        left, right = time_bounds(spans[0])[0], time_bounds(spans[1])[1]
    except ValueError:
        # A suffix that cannot be parsed as a calendar window stays part of the label.
        return value, {}
    if left > right:
        fail(call, "date range in relation label is reversed")
    mode = "DURING" if dataset.casefold() == "multitq" else "EQUAL"
    return match["relation"], {"time": spans, "time_relation": mode}


def declare_fact(statement, nodes, unknowns, dataset):
    if len(statement.targets) != 1:
        fail(statement, "assign each fact to one event identifier")
    node_id = identifier(statement.targets[0])
    if node_id in nodes:
        fail(statement, f"duplicate event {node_id!r}")
    call = statement.value
    if call_name(call) != "fact":
        fail(statement, "assignments must declare fact(subject, relation, object)")
    arity(call, 3, 3)
    keyword_args(call)
    subject, alias_s = role(call.args[0])
    object_, alias_o = role(call.args[2])
    if subject is None and object_ is None:
        fail(call, "at least one fact endpoint must be known")
    relation, time = relation_label(string(call.args[1]), dataset, call)
    mentions = {"relation": relation}
    if subject is not None:
        mentions["subject"] = subject
    if object_ is not None:
        mentions["object"] = object_
    if subject is None or object_ is None:
        unknowns[node_id] = alias_s or alias_o
    nodes[node_id] = {"id": node_id, "mentions": mentions, **time}


def referenced(node, nodes):
    node_id = identifier(node)
    if node_id not in nodes:
        fail(node, f"unknown event {node_id!r}")
    return node_id


def relation_symbol(node):
    relation = symbol(node).upper()
    if relation not in RELATIONS:
        fail(node, f"unsupported temporal relation {relation!r}")
    return relation


def integer_literal(node):
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        operand = node.operand
        if isinstance(operand, ast.Constant) and type(operand.value) is int:
            return -operand.value if isinstance(node.op, ast.USub) else operand.value
    fail(node, "expected a signed integer number of days")


def add_modifier(name, call, nodes, edges, dataset):
    if name == "offset_days":
        arity(call, 3, 3)
        keyword_args(call)
        target, days, reference = call.args
        edge = {
            "target": referenced(target, nodes), "ref": referenced(reference, nodes),
            "relation": "OFFSET_DAYS", "days": integer_literal(days),
        }
        if edge["target"] == edge["ref"]:
            fail(call, "a temporal edge needs two distinct events")
        edges.append(edge)
        return

    if name == "constrain":
        arity(call, 3, 3)
        kwargs = keyword_args(call, ("granularity", "exclude_same_fact"))
        target, relation, ref = call.args
        edge = {"target": referenced(target, nodes), "ref": referenced(ref, nodes),
                "relation": relation_symbol(relation)}
        if edge["target"] == edge["ref"]:
            fail(call, "a temporal edge needs two distinct events")
        if "granularity" in kwargs:
            grain = symbol(kwargs["granularity"]).casefold()
            if grain not in GRANULARITIES or edge["relation"] != "SIMULTANEOUS":
                fail(call, "calendar granularity needs a SIMULTANEOUS constraint")
            edge["granularity"] = grain
        if "exclude_same_fact" in kwargs:
            value = kwargs["exclude_same_fact"]
            if not isinstance(value, ast.Constant) or type(value.value) is not bool:
                fail(value, "exclude_same_fact must be True or False")
            edge["exclude_same_fact"] = value.value
        edges.append(edge)
        return

    if name in {"first", "last"}:
        arity(call, 1, 2)
        keyword_args(call)
        node = nodes[referenced(call.args[0], nodes)]
        if "selection" in node:
            fail(call, f"event {node['id']!r} already has a first/last selection")
        node["selection"] = name
        if len(call.args) == 2:
            key = symbol(call.args[1]).casefold()
            if key not in RANK_KEYS:
                fail(call.args[1], f"unsupported selection key {key!r}")
            node["selection_key"] = key
        return

    if name == "date":
        arity(call, 2, 2)
        value = endpoint(call.args[1])
        if value is None:
            fail(call, "date requires a calendar value")
        bounds = [value, value]
    else:
        arity(call, 3, 4)
        bounds = [endpoint(value) for value in call.args[1:3]]
    kwargs = keyword_args(call, ("relation",))
    if len(call.args) == 4 and "relation" in kwargs:
        fail(call, "explicit time relation specified twice")
    relation = call.args[3] if len(call.args) == 4 else kwargs.get("relation")
    mode = relation_symbol(relation) if relation is not None else "DURING"
    node = nodes[referenced(call.args[0], nodes)]
    if "time" in node and (bounds != node["time"] or mode != node["time_relation"]):
        fail(call, f"conflicting explicit windows for {node['id']!r}")
    node.update(time=bounds, time_relation=mode)


def node_group(arguments, nodes):
    if len(arguments) == 1 and isinstance(arguments[0], (ast.Tuple, ast.List)):
        arguments = arguments[0].elts
    return [referenced(value, nodes) for value in arguments]


def select_target(call, nodes, unknowns):
    arity(call, 1, 2)
    alias = variable(call.args[0])
    if alias is None:
        if len(call.args) != 1:
            fail(call, "select with two arguments expects select(?variable, event)")
        target = referenced(call.args[0], nodes)
    elif len(call.args) == 2:
        target = referenced(call.args[1], nodes)
        if target in unknowns and unknowns[target] not in {None, alias}:
            fail(call, f"?{alias} is not the unknown endpoint of {target!r}")
    else:
        matches = [name for name, value in unknowns.items() if value == alias]
        if not matches and len(unknowns) == 1 and next(iter(unknowns.values())) is None:
            matches = list(unknowns)
        if len(matches) != 1:
            fail(call, f"select ?{alias} needs exactly one matching event or an explicit event ID")
        target, = matches
    if target not in unknowns:
        fail(call, f"select requires one unknown endpoint in {target!r}")
    return target


def parse_operator(name, call, nodes, unknowns, dataset):
    kind = OPERATOR_NAMES[name]
    allowed = {
        "START_TIME": ("unit",), "END_TIME": ("unit",),
        "DURATION": ("unit", "combine"), "TIME_RANGE": ("unit", "combine"),
        "AVG_DURATION": ("unit",), "SUM_DURATION": ("unit",),
        "RANK_BY": ("rank_key", "key", "order"),
    }.get(kind, ())
    kwargs = keyword_args(call, allowed)
    op = {"type": kind}
    if kind == "SELECT_ENTITY":
        op["target"] = select_target(call, nodes, unknowns)
        return op
    if "unit" in kwargs:
        op["unit"] = symbol(kwargs["unit"]).casefold()
    if "combine" in kwargs:
        op["combine"] = symbol(kwargs["combine"]).casefold()
    if kind == "RANK_BY":
        arity(call, 2, 7)
        target = referenced(call.args[0], nodes)
        group = node_group(call.args[1:], nodes)
        if target not in group:
            group.insert(0, target)
        key = kwargs.get("rank_key") or kwargs.get("key")
        if key is None or {"rank_key", "key"} <= kwargs.keys():
            fail(call, "rank_by requires exactly one rank_key")
        op.update(target=target, group=group, rank_key=symbol(key).casefold(),
                  order=symbol(kwargs["order"]).casefold() if "order" in kwargs else "asc")
    elif kind in {"AVG_DURATION", "SUM_DURATION", "DURATION_COMPARE", "UNION", "INTERSECTION"} or "combine" in op:
        arity(call, 1, 6)
        op["group"] = node_group(call.args, nodes)
    elif kind == "COUNT" and len(call.args) > 1:
        arity(call, 2, 6)
        op["group"] = node_group(call.args, nodes)
    else:
        arity(call, 1, 1)
        op["target"] = referenced(call.args[0], nodes)
    interval_data = dataset.casefold() in {"timelinecron", "timelineicews", "cron", "icews"}
    if kind == "DURATION" and interval_data and "combine" not in op:
        op.setdefault("unit", "days" if "icews" in dataset.casefold() else "cron_difference")
    if kind in {"AVG_DURATION", "SUM_DURATION"} and interval_data:
        op.setdefault("unit", "days" if "icews" in dataset.casefold() else "cron_duration")
    return op


def parse_dsl(text, dataset, normalize_ast=None):
    """Parse and validate a DSL program without executing model-generated text."""
    source = text.strip()
    fenced = FENCED.fullmatch(source)
    if fenced:
        source = fenced.group(1)
    if len(source) > 16_384:
        raise DSLError("Line 1: DSL output exceeds 16384 characters")
    try:
        module = ast.parse(rewrite_variables(source), mode="exec")
    except SyntaxError as error:
        raise DSLError(f"Line {error.lineno or 1}: {error.msg}") from error
    except (RecursionError, OverflowError) as error:
        raise DSLError("Line 1: DSL expression is too deeply nested") from error
    if normalize_ast is not None:
        normalize_ast(module)
    if len(module.body) > 48:
        raise DSLError("Line 1: too many DSL statements")
    nodes, edges, unknowns = {}, [], {}
    operation = None
    for statement in module.body:
        if operation is not None:
            fail(statement, "the output operator must be the last statement")
        if isinstance(statement, ast.Assign):
            declare_fact(statement, nodes, unknowns, dataset)
            continue
        if not isinstance(statement, (ast.Expr, ast.Return)):
            fail(statement, "only fact assignments, constraints and a return operator are allowed")
        call = statement.value
        name = call_name(call)
        if name in MODIFIERS and isinstance(statement, ast.Expr):
            add_modifier(name, call, nodes, edges, dataset)
        elif name in OPERATOR_NAMES:
            if not isinstance(statement, ast.Return):
                fail(statement, f"write 'return {name}(...)' for the output operator")
            operation = parse_operator(name, call, nodes, unknowns, dataset)
        else:
            fail(statement, f"unsupported DSL function {name!r}")
    if operation is None:
        raise DSLError(f"Line {len(source.splitlines()) or 1}: missing output operator")
    aliases = [alias for alias in unknowns.values() if alias]
    if len(set(aliases)) != len(aliases):
        raise DSLError("Line 1: shared variables across fact nodes are not supported")
    graph = {"nodes": list(nodes.values()), "edges": edges, "operator": operation}
    try:
        return normalize_graph(graph, dataset)
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise DSLError(f"Line {statement.lineno}: {error}") from error
