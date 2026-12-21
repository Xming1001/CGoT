"""Integer days on the proleptic Gregorian calendar, including astronomical year 0."""
from __future__ import annotations

import calendar
import re
from dataclasses import dataclass, field
from typing import Callable, Literal

NEG_INF, POS_INF = -(10**9), 10**9
_OPEN_ENDPOINTS = {"-inf": NEG_INF, "+inf": POS_INF,
                   "beginning of time": NEG_INF, "end of time": POS_INF}


def ordinal_day(year: int, month: int, day: int) -> int:
    if not 1 <= month <= 12 or not 1 <= day <= calendar.monthrange(year, month)[1]:
        raise ValueError("Invalid calendar date")
    y = year - (month <= 2)
    m = (month - 3) % 12
    result = 365*y + y//4 - y//100 + y//400 + (153*m + 2)//5 + day - 306
    if not NEG_INF < result < POS_INF:
        raise ValueError("Date outside the finite ordinal axis")
    return result


def format_day(day: int) -> str:
    if day in (NEG_INF, POS_INF):
        return "-inf" if day == NEG_INF else "+inf"
    # Split into 400-year cycles starting in March, with Feb 29 at cycle end.
    era, d = divmod(day + 305, 146097)
    y = (d - d//1460 + d//36524 - d//146096)//365
    doy = d - (365*y + y//4 - y//100)
    m = (5*doy + 2)//153
    dom = doy - (153*m + 2)//5 + 1
    month = (m + 2) % 12 + 1
    year = era*400 + y + (month <= 2)
    return f"{'-' if year < 0 else ''}{abs(year):04d}-{month:02d}-{dom:02d}"


def shift_years(day: int, years: int) -> int:
    """Shift a finite ordinal by calendar years, clipping leap day to February 28."""
    year, month, dom = map(int, format_day(day).rsplit("-", 2))
    year += years
    return ordinal_day(year, month, min(dom, calendar.monthrange(year, month)[1]))


def date_parts(raw: str) -> tuple[int, int | None, int | None]:
    """Keep explicit zeros distinct from omitted fields for the data audit."""
    match = re.fullmatch(r"([+-]?\d+)(?:-(\d{1,2})(?:-(\d{1,2})(?:T00:00:00Z)?)?)?", raw.strip())
    if not match:
        raise ValueError(f"Invalid date {raw!r}")
    month = int(match[2]) if match[2] else None
    day = int(match[3]) if match[3] else None
    if not month and day:
        raise ValueError(f"Day without a known month in {raw!r}")
    return int(match[1]), month, day


def _endpoint(raw: str, upper: bool) -> int:
    # Normalize a temporary key only. Distinct source labels can share a coordinate.
    opened = _OPEN_ENDPOINTS.get(raw.strip().casefold())
    if opened is not None:
        return opened
    y, month, day = date_parts(raw)
    # Unknown trailing fields (00) have the same precision as omitted fields.
    m = month or (12 if upper else 1)
    d = day or (calendar.monthrange(y, m)[1] if upper else 1)
    return ordinal_day(y, m, d)


class ReversedInterval(ValueError):
    """Both dates are valid but their chronological order is inconsistent."""


@dataclass(frozen=True, slots=True)
class TimeSpan:
    """Immutable coordinates for computation and verbatim endpoint text for display."""

    ts: int
    te: int
    raw_ts: str
    raw_te: str

    def __post_init__(self):
        if type(self.ts) is not int or type(self.te) is not int:
            raise TypeError("Expected integer ordinal coordinates")
        if not isinstance(self.raw_ts, str) or not isinstance(self.raw_te, str):
            raise TypeError("Expected source endpoint strings")
        if self.ts > self.te:
            raise ReversedInterval("Start date exceeds end date")
        if not NEG_INF <= self.ts <= self.te <= POS_INF:
            raise ValueError("Invalid interval bounds")

    @property
    def dur_days(self) -> int:
        return self.te - self.ts

    def __str__(self) -> str:
        return f"[{self.raw_ts}..{self.raw_te}]"


def parse_span(start: str, end: str | None = None) -> TimeSpan:
    end = start if end is None else end
    return TimeSpan(_endpoint(start, False), _endpoint(end, True), start, end)


def parse_condition(condition: str | None) -> Callable[[TimeSpan], bool]:
    if condition is None:
        return lambda span: True
    condition = condition.strip()
    overlap = re.fullmatch(r"overlap\s*\[([^,]+),([^\]]+)\]", condition)
    if overlap:
        window = parse_span(*overlap.groups())
        return lambda span: span.ts <= window.te and span.te >= window.ts
    match = re.fullmatch(r"(ts|te)\s*(<=|>=|<|>)\s*(.+)", condition)
    if not match:
        raise ValueError("Expected ts/te comparison or overlap [start,end]")
    field_name, op, raw = match.groups()
    bound = _endpoint(raw, op in ("<=", ">"))
    if op in ("<", "<="):
        return lambda span: getattr(span, field_name) <= bound - (op == "<")
    return lambda span: getattr(span, field_name) >= bound + (op == ">")


@dataclass(frozen=True, slots=True)
class TemporalFact:
    fact_id: int
    subj: str
    rel: str
    obj: str
    span: TimeSpan


@dataclass
class FoldedTripleBinding:
    subj: str
    rel: str
    obj: str
    spans: list[TimeSpan] = field(default_factory=list)


EdgeStatus = Literal["DRAFT", "BOUND", "AMBIGUOUS", "EMPTY", "PRUNED"]
TempRelType = Literal["BEFORE", "AFTER", "IMMEDIATELY_BEFORE", "IMMEDIATELY_AFTER",
                      "OVERLAP", "EXPLICIT_WINDOW"]


@dataclass
class QueryEdge:
    edge_id: str
    subj: str
    rel: str
    obj: str
    status: EdgeStatus = "DRAFT"
    bindings: list[FoldedTripleBinding] = field(default_factory=list)
    notes: str = ""
    relation_variable: str | None = None


@dataclass
class TimelineConstraint:
    cid: str
    ctype: TempRelType
    target_edge: str | None = None
    ref_edge: str | None = None
    group_edges: list[str] = field(default_factory=list)
    mode: Literal["strict", "relaxed"] = "strict"
    t_min: str | None = None
    t_max: str | None = None
    offset_days: int | None = None
    offset_years: int | None = None
    target_endpoint: Literal["ts", "te"] | None = None
    ref_endpoint: Literal["ts", "te"] | None = None

    @property
    def offset_endpoints(self) -> tuple[str, str]:
        """The legacy boundary-to-boundary gap is the default in either direction."""
        before = self.ctype == "BEFORE"
        return (self.target_endpoint or ("te" if before else "ts"),
                self.ref_endpoint or ("ts" if before else "te"))

    def validate_offset(self, question: str) -> None:
        """Check a supplied quantity without inferring constraints from the question."""
        if self.offset_days is not None and self.offset_years is not None:
            raise ValueError("Use only one of offset_days and offset_years")
        for name in ("target_endpoint", "ref_endpoint"):
            endpoint = getattr(self, name)
            if endpoint is not None:
                if endpoint not in ("ts", "te"):
                    raise ValueError(f"{name} must be ts or te")
                if self.offset_days is None and self.offset_years is None:
                    raise ValueError(f"{name} requires offset_days or offset_years")
        for unit, value in (("day", self.offset_days), ("year", self.offset_years)):
            if value is None:
                continue
            field_name = f"offset_{unit}s"
            if self.ctype not in ("BEFORE", "AFTER"):
                raise ValueError(f"{field_name} requires BEFORE or AFTER")
            if type(value) is not int or value <= 0:
                raise ValueError(f"{field_name} must be a positive integer")
            # CRON may serialize its relation dictionary immediately after the unit.
            quantity = rf"(?<![\w.+-])(?:{value}|{value:,})(?:\s+|-){unit}s?\b"
            if not re.search(quantity, question, re.IGNORECASE):
                raise ValueError(f"{field_name}={value} has no matching quantity in the question")
