"""Turn-taking and content metrics computed from a RunRecord (identical for every arm)."""

from __future__ import annotations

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
    low = _norm(text)
    return any(_norm(a) in low for a in alternatives.split("|"))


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


def ungrounded_numbers(rec: RunRecord) -> list[str]:
    """Numbers the agent said that never appeared in a grounded service response."""
    grounded: set[str] = set()
    for e in rec.stats.get("events", []):
        if e["kind"] == "response":
            grounded |= {n.replace(",", "") for n in _NUM.findall(e.get("text", ""))}
    spoken = "".join(e["text"] if e["kind"] == "live" else " " + e["text"] for e in rec.text_log)
    return sorted({n.replace(",", "") for n in _NUM.findall(spoken)} - grounded)


def run_metrics(rec: RunRecord) -> dict[str, Any]:
    overlap = sum(1 for a, u in zip(rec.agent_active, rec.user_active) if a and u) * FRAME_MS
    return {
        "scenario": rec.scenario, "arm": rec.arm, "rep": rec.rep, "duration_ms": rec.duration_ms,
        "timed_out": rec.timed_out, "late_ticks": rec.late_ticks,
        "turns": [turn_metrics(rec, i) for i in range(len(rec.turns))],
        "overlap_ms": overlap,
        "ungrounded_numbers": ungrounded_numbers(rec),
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
    return out
