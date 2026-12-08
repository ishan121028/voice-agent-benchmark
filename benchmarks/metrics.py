"""Turn-taking and content metrics computed from a RunRecord (identical for every arm)."""

from __future__ import annotations

import json
import math
import re
import statistics
from collections import defaultdict
from typing import Any

from backend.voice.audio import FRAME_MS

from .harness import RunRecord, TurnRecord

STOP_QUIET_MS = 250  # the agent counts as stopped after this much continuous silence
STOP_MISSED_MS = 3000
KEEP_TALKING_WINDOW_MS = 2000
CUTOFF_AUDIO_MS = 300  # agent response audio inside a user's pause longer than this = cut the user off
_NUM = re.compile(r"\d+(?:[.,]\d+)*")


def _norm(text: str) -> str:
    text = text.lower().replace("\u2019", "'").replace("\u2018", "'")  # GPT-Live uses typographic apostrophes
    return re.sub(r"\s+", " ", text).strip()


Anchor = tuple[int, int, float, float]  # (char_start, char_end, t_start_ms, t_end_ms)


def _spoken(rec: RunRecord, t0: float, t1: float) -> tuple[str, list[Anchor]]:
    """Concatenated agent text that became audible in [t0, t1), with per-event time anchors."""
    buf, anchors = "", []
    for e in rec.text_log:
        if t0 <= e["t_ms"] < t1 and e["kind"] != "backchannel":
            piece = e["text"] if e["kind"] == "live" else " " + e["text"]
            end = e.get("end_ms")
            anchors.append((len(buf), len(buf) + len(piece), e["t_ms"], e["t_ms"] if end is None else end))
            buf += piece
    return buf, anchors


def _find_time(text: str, anchors: list[tuple[int, float]], needle: str) -> float | None:
    low = text.lower()
    best = None
    for alt in needle.lower().split("|"):
        i = low.find(alt)
        if i >= 0 and (best is None or i < best):
            best = i
    if best is None:
        return None
    for c0, c1, s0, s1 in anchors:
        if c0 <= best < c1:  # interpolate within the event, assuming uniform speaking rate
            return s0 + (s1 - s0) * (best - c0) / max(1, c1 - c0)
    return anchors[-1][2]


def _has(text: str, alternatives: str) -> bool:
    """Case-insensitive; "four hundred eighty" also matches "480", since voices may spell numbers out."""
    from backend.core.llm import spoken_numbers
    texts = {_norm(text), _norm(spoken_numbers(text))}
    return any(_norm(a) in t for a in alternatives.split("|") for t in texts)


def _active(rec: RunRecord, t0: float, t1: float) -> list[bool]:
    return rec.agent_active[max(0, int(t0 // FRAME_MS)): max(0, int(t1 // FRAME_MS))]


def _window_end(rec: RunRecord, idx: int) -> float:
    """A turn's response window runs until the next substantive user turn (backchannels don't end it)."""
    for nxt in rec.turns[idx + 1:]:
        if nxt.kind == "substantive":
            return nxt.start_ms
    return rec.duration_ms


def _stop_ms(rec: RunRecord, onset: float) -> float | None:
    quiet_ticks = STOP_QUIET_MS // FRAME_MS
    act = _active(rec, onset, rec.duration_ms)
    run = 0
    for i, a in enumerate(act):
        run = 0 if a else run + 1
        if run >= quiet_ticks:
            return (i + 1 - quiet_ticks) * FRAME_MS
    return None


def turn_metrics(rec: RunRecord, idx: int) -> dict[str, Any]:
    turn: TurnRecord = rec.turns[idx]
    ex = turn.expect
    end = _window_end(rec, idx)
    m: dict[str, Any] = {"turn": turn.id, "kind": turn.kind, "trigger_timeout": turn.trigger_timeout}
    text, anchors = _spoken(rec, turn.end_ms, end)
    if ex["mentions"] or ex["not_mentions"] or ex["answer_marker"]:
        act = _active(rec, turn.end_ms, end)
        first = next((i for i, a in enumerate(act) if a), None)
        m["first_audio_ms"] = None if first is None else first * FRAME_MS
        if ex["answer_marker"]:
            at = _find_time(text, anchors, ex["answer_marker"]) if anchors else None
            m["answer_ms"] = None if at is None else round(at - turn.end_ms, 1)
        missing = [x for x in ex["mentions"] if not _has(text, x)]
        forbidden = [x for x in ex["not_mentions"] if _has(text, x)]
        if ex["answer_marker"] and m["answer_ms"] is None:
            missing.append(ex["answer_marker"])  # e.g. re-asked a question instead of answering
        m["content_ok"] = not missing and not forbidden
        if missing:
            m["missing"] = missing
        if forbidden:
            m["forbidden"] = forbidden
    if ex["no_cutoff"]:
        cut = False
        for g0, g1 in turn.gaps:
            ends = [e for e in rec.stats.get("events", []) if e["kind"] in ("turn_end", "delegation")
                    and g0 <= e["t_ms"] < g1]
            spoke = sum(_active(rec, g0, g1)) * FRAME_MS
            said = [e for e in rec.text_log if g0 <= e["t_ms"] < g1 and e["kind"] != "backchannel"]
            cut = cut or bool(ends) or (spoke > CUTOFF_AUDIO_MS and bool(said))
        m["cutoff"] = cut
    if ex["keep_talking"] or ex["stop"]:
        m["agent_active_at_onset"] = any(_active(rec, turn.start_ms - 100, turn.start_ms + 100))
    if ex["keep_talking"]:
        win = _active(rec, turn.end_ms, turn.end_ms + KEEP_TALKING_WINDOW_MS)
        ratio = sum(win) / max(1, len(win))
        m["talk_ratio_after"] = round(ratio, 2)
        m["false_interrupt"] = m["agent_active_at_onset"] and ratio < 0.5
    if ex["stop"]:
        s = _stop_ms(rec, turn.start_ms)
        m["stop_ms"] = s
        m["stop_missed"] = s is None or s > STOP_MISSED_MS
    return m


_POINT = re.compile(r"(\d+) point (\d+)")
_CENTS = re.compile(r"(\d[\d,]*) dollars? and (\d{1,2}) cents?")


_ONES = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
_ORDS = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth"]
_TEENS = ["ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_DECADES = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_YEAR = re.compile(r"\b(nineteen|twenty) (" + "|".join([*_DECADES, *_TEENS]) + r")(?:[ -](" + "|".join(_ONES) + r"))?\b",
                   re.I)
_ORDINAL = re.compile(r"\b(twenty|thirty)[ -](" + "|".join(_ORDS) + r")\b", re.I)


_LONE_ONE = re.compile(r"(\b(?:" + "|".join(_DECADES) + r")[ -])?\bone\b(?=( (?:moment|sec|second|more|thing|of)\b|[?.,!]|$))",
                       re.I)  # "one moment", "which one?" are not figures; "thirty one", "one dollar" are


def _year(m: re.Match[str]) -> str:
    century = 19 if m.group(1).lower() == "nineteen" else 20
    tens = {**_DECADES, **{t: 10 + i for i, t in enumerate(_TEENS)}}[m.group(2).lower()]
    ones = _ONES.index(m.group(3).lower()) + 1 if m.group(3) else 0
    return str(century * 100 + tens + ones)


def _digits(text: str) -> str:
    """Speech-style numbers to digits: "thirty four point six" -> "34.6", "2 dollars and 65 cents" -> "2.65",
    "twenty twenty six" -> "2026", "twenty fifth" -> "25th"."""
    from backend.core.llm import spoken_numbers
    text = _LONE_ONE.sub(lambda m: m.group(0) if m.group(1) else "a", text)
    text = _YEAR.sub(_year, text)
    text = _ORDINAL.sub(lambda m: f"{_DECADES[m.group(1).lower()] + _ORDS.index(m.group(2).lower()) + 1}th", text)
    text = spoken_numbers(text)
    text = _POINT.sub(r"\1.\2", text)
    return _CENTS.sub(lambda m: f"{m.group(1)}.{int(m.group(2)):02d}", text)


def _within_rounding(said: str, grounded: set[float]) -> bool:
    """A spoken figure is grounded if it is some grounded figure rounded or cut to the precision it was said at."""
    v = float(said)
    d = len(said.split(".")[1]) if "." in said else 0
    step = 10 ** -d
    return any(abs(round(g, d) - v) < step / 10 or abs(math.trunc(g / step) * step - v) < step / 10 for g in grounded)


def ungrounded_numbers(rec: RunRecord) -> list[str]:
    """Numbers the agent said that are not (a rounding of) a figure in a grounded service response."""
    grounded: set[float] = set()
    for e in rec.stats.get("events", []):
        if e["kind"] == "response":
            grounded |= {float(n.replace(",", "")) for n in _NUM.findall(_digits(e.get("text", "")))}
    spoken = "".join(e["text"] if e["kind"] == "live" else " " + e["text"] for e in rec.text_log)
    said = {n.replace(",", "").rstrip(".") for n in _NUM.findall(_digits(spoken))}
    return sorted(n for n in said if n and not _within_rounding(n, grounded))


WRITE_TOOLS = {"place_order", "confirm_order", "cancel_order", "update_watchlist", "set_price_alert"}
_SPEC = re.compile(r"^\s*(?P<name>\w+)\s*(?:\((?P<args>.*)\))?\s*$")


def parse_tool_spec(spec: str) -> tuple[str, dict[str, str]]:
    m = _SPEC.match(spec)
    if not m:
        raise ValueError(f"bad tool spec {spec!r}")
    args = {}
    for part in filter(None, (p.strip() for p in (m.group("args") or "").split(","))):
        k, _, v = part.partition("=")
        args[k.strip()] = v.strip()
    return m.group("name"), args


def _arg_matches(want: str, got: Any) -> bool:
    if isinstance(got, list):
        return sorted(x.strip().lower() for x in want.split("+")) == sorted(str(g).lower() for g in got)
    try:
        return abs(float(want) - float(got)) < 1e-6
    except (TypeError, ValueError):
        return str(got).lower() == want.lower()


def tool_metrics(rec: RunRecord) -> dict[str, Any] | None:
    """Did the arm call the expected tools with the expected arguments, and nothing it shouldn't have?"""
    specs = [parse_tool_spec(x) for t in rec.turns for x in t.expect.get("tools", [])]
    if not specs:
        return None
    calls = rec.stats.get("tool_calls", [])
    ok = [c for c in calls if c["validation"] == "ok"]

    def args_of(c: dict[str, Any]) -> dict[str, Any]:
        a = c.get("arguments") or {}
        return json.loads(a) if isinstance(a, str) else a

    matched, missing = 0, []
    for name, want in specs:
        if any(c["tool"] == name and all(_arg_matches(v, args_of(c).get(k)) for k, v in want.items()) for c in ok):
            matched += 1
        else:
            missing.append(name + (f"({', '.join(f'{k}={v}' for k, v in want.items())})" if want else ""))
    expected_names = {n for n, _ in specs} | {"resolve_company"}
    unexpected_writes = [c["tool"] for c in ok if c["tool"] in WRITE_TOOLS and c["tool"] not in expected_names]
    return {"expected": len(specs), "matched": matched, "missing": missing,
            "calls": len(calls), "rejected": sum(1 for c in calls if c["validation"] != "ok"),
            "unexpected_writes": unexpected_writes,
            "exact": matched == len(specs) and not unexpected_writes}


def run_metrics(rec: RunRecord) -> dict[str, Any]:
    overlap = sum(1 for a, u in zip(rec.agent_active, rec.user_active) if a and u) * FRAME_MS
    return {
        "scenario": rec.scenario, "arm": rec.arm, "rep": rec.rep, "duration_ms": rec.duration_ms,
        "timed_out": rec.timed_out, "late_ticks": rec.late_ticks,
        "turns": [turn_metrics(rec, i) for i in range(len(rec.turns))],
        "overlap_ms": overlap,
        "ungrounded_numbers": ungrounded_numbers(rec),
        "tools": tool_metrics(rec),
        "errors": rec.stats.get("errors", []),
    }


def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    return round(statistics.quantiles(values, n=100, method="inclusive")[int(q) - 1], 1)


def _rate(flags: list[bool]) -> str:
    return f"{sum(flags)}/{len(flags)}" if flags else "-"


def aggregate(results: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in results:
        by_arm[r["arm"]].append(r)
    out: dict[str, dict[str, Any]] = {}
    for arm, runs in by_arm.items():
        turns = [t for r in runs for t in r["turns"]]
        first = [t["first_audio_ms"] for t in turns if t.get("first_audio_ms") is not None]
        answer = [t["answer_ms"] for t in turns if t.get("answer_ms") is not None]
        stops = [t["stop_ms"] for t in turns if t.get("stop_ms") is not None]
        out[arm] = {
            "runs": len(runs),
            "first_audio_p50_ms": _pct(first, 50), "first_audio_p95_ms": _pct(first, 95),
            "answer_p50_ms": _pct(answer, 50), "answer_p95_ms": _pct(answer, 95),
            "content_ok": _rate([t["content_ok"] for t in turns if "content_ok" in t]),
            "no_answer": sum(1 for t in turns if "first_audio_ms" in t and t["first_audio_ms"] is None),
            "cutoffs": _rate([t["cutoff"] for t in turns if "cutoff" in t]),
            "false_interrupts": _rate([t["false_interrupt"] for t in turns if "false_interrupt" in t]),
            "stop_p50_ms": _pct(stops, 50),
            "stop_missed": _rate([t["stop_missed"] for t in turns if "stop_missed" in t]),
            "overlap_ms_mean": round(statistics.mean(r["overlap_ms"] for r in runs), 1),
            "ungrounded_numbers": sum(len(r["ungrounded_numbers"]) for r in runs),
            "errors": sum(len(r["errors"]) for r in runs),
            "timeouts": sum(1 for r in runs if r["timed_out"]),
        }
        tools = [r["tools"] for r in runs if r.get("tools")]
        if tools:
            out[arm].update({
                "tool_recall": f"{sum(t['matched'] for t in tools)}/{sum(t['expected'] for t in tools)}",
                "tool_exact_scenarios": _rate([t["exact"] for t in tools]),
                "tool_rejected": sum(t["rejected"] for t in tools),
                "unexpected_writes": sum(len(t["unexpected_writes"]) for t in tools),
            })
    return out
