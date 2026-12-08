"""Deterministic replay harness: plays a scripted user into an agent on a 20 ms tick and records both sides.

Every arm sees identical mic audio (user speech + optional echo of its own output), and every metric is
computed from the same tick-aligned record, so arms are compared on equal terms.
"""

from __future__ import annotations

import asyncio

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from backend.core.turns import classify_utterance
from backend.voice.agent import VoiceAgent
from backend.voice.audio import FRAME_MS, SILENCE_FRAME, apply_gain, interleave, mix, rms_db, split_frames, write_wav
from backend.voice.clock import Clock
from backend.voice.stt import ScriptOracle, TimedText

from .scenario import Scenario, Turn
from .user_audio import UserVoice

ACTIVE_DB = -50.0  # an output frame louder than this counts as the agent speaking


@dataclass
class TurnRecord:
    id: str
    text: str
    kind: str
    trigger: str
    start_ms: float
    end_ms: float
    gaps: list[tuple[float, float]]
    expect: dict[str, Any]
    trigger_timeout: bool = False


@dataclass
class RunRecord:
    scenario: str
    arm: str
    rep: int
    duration_ms: float
    turns: list[TurnRecord]
    agent_active: list[bool]
    user_active: list[bool]
    text_log: list[dict[str, Any]]
    stats: dict[str, Any]
    timed_out: bool = False
    late_ticks: int = 0
    wav: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_json(self, *, compact: bool = True) -> dict[str, Any]:
        d = asdict(self)
        if compact:  # store activity as run-length strings to keep JSONL small
            d["agent_active"] = _rle(self.agent_active)
            d["user_active"] = _rle(self.user_active)
        return d

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> "RunRecord":
        d = dict(d, turns=[TurnRecord(**t) for t in d["turns"]])
        for k in ("agent_active", "user_active"):
            if isinstance(d[k], str):
                d[k] = _unrle(d[k])
        return cls(**d)


def _unrle(s: str) -> list[bool]:
    return [b for run in s.split(",") if run for b in [run[0] == "1"] * int(run[1:])]


def _rle(bits: list[bool]) -> str:
    out, prev, n = [], None, 0
    for b in bits:
        if b == prev:
            n += 1
        else:
            if prev is not None:
                out.append(f"{'1' if prev else '0'}{n}")
            prev, n = b, 1
    if prev is not None:
        out.append(f"{'1' if prev else '0'}{n}")
    return ",".join(out)


@dataclass
class _Scheduled:
    turn: Turn
    frames: list[bytes]
    voiced: list[bool]
    start_tick: int
    record: TurnRecord


def _render_turn(turn: Turn, voice: UserVoice) -> tuple[list[bytes], list[tuple[int, int, str | None]]]:
    """Frames for the whole turn plus (first_frame, n_frames, text|None-for-pause) per piece."""
    frames: list[bytes] = []
    layout: list[tuple[int, int, str | None]] = []
    for piece in turn.segments:
        if piece.text is not None:
            f = split_frames(voice.render(piece.text))
        else:
            f = [SILENCE_FRAME] * max(1, round((piece.pause_ms or 0) / FRAME_MS))
        layout.append((len(frames), len(f), piece.text))
        frames.extend(f)
    return frames, layout


async def run_scenario(scenario: Scenario, agent: VoiceAgent, *, clock: Clock, oracle: ScriptOracle,
                       voice: UserVoice, rep: int = 0, wav_path: Path | None = None) -> RunRecord:
    rendered = [_render_turn(t, voice) for t in scenario.turns]
    await agent.start()
    clock.reset()

    pending = list(range(len(scenario.turns)))
    scheduled: list[_Scheduled] = []
    agent_active: list[bool] = []
    engaged: list[bool] = []  # audible or still preparing a reply
    user_active: list[bool] = []
    mic_track: list[bytes] = []
    out_track: list[bytes] = []
    prev_out = SILENCE_FRAME
    timed_out, late = False, 0
    max_ticks = scenario.timeout_ms // FRAME_MS
    tick = 0
    try:
        while True:
            t = tick * FRAME_MS
            if clock.virtual:
                await clock.advance_to(t)  # type: ignore[attr-defined]
            else:
                if clock.now_ms() > t + 200:
                    late += 1
                await clock.sleep_until_ms(t)

            if pending:
                fire, timed = _trigger_ready(scenario.turns[pending[0]], scheduled, agent_active, engaged, tick,
                                             agent.text_log)
                if fire:
                    i = pending.pop(0)
                    scheduled.append(_schedule(scenario.turns[i], rendered[i], tick, oracle, timed))

            user = SILENCE_FRAME
            voiced = False
            for s in scheduled:
                k = tick - s.start_tick
                if 0 <= k < len(s.frames):
                    user, voiced = s.frames[k], s.voiced[k]
            mic = user
            if scenario.echo_db is not None:
                mic = mix(mic, apply_gain(prev_out, scenario.echo_db))

            agent.push_input(mic, t)
            out = agent.read_output(t)
            prev_out = out
            agent_active.append(bool(rms_db(out) > ACTIVE_DB))
            engaged.append(agent_active[-1] or bool(getattr(agent, "busy", False)))
            user_active.append(bool(voiced))
            if wav_path is not None:
                mic_track.append(mic)
                out_track.append(out)
            tick += 1

            if not pending and scheduled and _finished(scenario, scheduled[-1], agent_active, engaged, tick):
                break
            if tick >= max_ticks:
                timed_out = True
                break
    finally:
        stopping = asyncio.ensure_future(agent.stop())
        try:
            # A virtual clock no longer advances, so a stop() that sleeps would hang; wake sleepers after a grace period.
            await asyncio.wait_for(asyncio.shield(stopping), timeout=5)
        except asyncio.TimeoutError:
            clock.release()
            await stopping
        finally:
            clock.release()

    wav = None
    if wav_path is not None:
        wav_path.parent.mkdir(parents=True, exist_ok=True)
        write_wav(wav_path, interleave(b"".join(mic_track), b"".join(out_track)), channels=2)
        wav = str(wav_path)

    return RunRecord(
        scenario=scenario.id, arm=getattr(agent, "name", "agent"), rep=rep, duration_ms=tick * FRAME_MS,
        turns=[s.record for s in scheduled], agent_active=agent_active, user_active=user_active,
        text_log=[{"t_ms": e.t_ms, "end_ms": e.end_ms, "text": e.text, "kind": e.kind}
                  for e in agent.text_log if e.text],
        stats=agent.stats(), timed_out=timed_out, late_ticks=late, wav=wav,
    )


def _schedule(turn: Turn, rendered: tuple[list[bytes], list[tuple[int, int, str | None]]], tick: int,
              oracle: ScriptOracle, trigger_timeout: bool) -> _Scheduled:
    frames, layout = rendered
    gaps: list[tuple[float, float]] = []
    for first, n, text in layout:
        t0, t1 = (tick + first) * FRAME_MS, (tick + first + n) * FRAME_MS
        if text is None:
            gaps.append((t0, t1))
        else:
            oracle.spans.append(TimedText(t0, t1, text))
    voiced = [rms_db(f) > ACTIVE_DB for f in frames]
    rec = TurnRecord(id=turn.id, text=turn.text, kind=classify_utterance(turn.text), trigger=turn.trigger.on,
                     start_ms=tick * FRAME_MS, end_ms=(tick + len(frames)) * FRAME_MS, gaps=gaps,
                     expect=turn.expect.model_dump(), trigger_timeout=trigger_timeout)
    return _Scheduled(turn, frames, voiced, tick, rec)


def _trigger_ready(turn: Turn, scheduled: list[_Scheduled], agent_active: list[bool], engaged: list[bool],
                   tick: int, text_log: list[Any] = ()) -> tuple[bool, bool]:
    trig = turn.trigger
    delay = trig.delay_ms // FRAME_MS
    if trig.on == "start" or not scheduled:
        return tick >= delay, False
    prev = scheduled[-1]
    prev_end = prev.start_tick + len(prev.frames)
    if tick < prev_end:
        return False, False
    if tick - prev_end >= trig.timeout_ms // FRAME_MS:
        return True, True
    if trig.on == "user_end":
        return tick >= prev_end + delay, False
    if trig.on == "answer_start":
        at = _marker_audible_ms(text_log, prev.turn.expect.answer_marker or "", prev_end * FRAME_MS, tick * FRAME_MS)
        return at is not None and tick >= at // FRAME_MS + delay, False
    since = agent_active[prev_end:tick]
    first = next((i for i, a in enumerate(since) if a), None)
    if first is None:
        return False, False
    if trig.on == "agent_speech_start":
        return tick >= prev_end + first + delay, False
    # agent_done: the agent spoke, then was quiet and idle for quiet_ms; fire `delay` after that.
    # "Idle" matters for real backends: a filler line followed by seconds of research is not the end of a turn.
    quiet = trig.quiet_ms // FRAME_MS
    busy = engaged[prev_end:tick]
    last = max(i for i, a in enumerate(busy) if a)
    return len(busy) - 1 - last >= quiet + delay, False


SPEECH_MS_PER_CHAR = 60.0  # estimate for text still playing (no end time yet); ~2.5 words/s


def _marker_audible_ms(text_log: list[Any], marker: str, t0: float, t1: float) -> float | None:
    """When `marker` is (estimated to be) audible in agent speech between t0 and t1.

    A segment's text is logged when it starts playing, so the marker's position inside it is interpolated
    (by end time when known, else by a typical speaking rate). Live transcript deltas are word-level already.
    """
    said, needle = "", marker.lower()
    for e in text_log:
        if not t0 <= e.t_ms <= t1 or e.kind == "backchannel":
            continue
        start = len(said)
        said += e.text.lower() + ("" if e.kind == "live" else " ")
        i = said.find(needle)
        if i >= 0:
            offset = max(0, i - start)
            if e.end_ms is not None:
                at = e.t_ms + (e.end_ms - e.t_ms) * offset / max(1, len(e.text))
            else:
                at = e.t_ms + offset * SPEECH_MS_PER_CHAR
            return at if at <= t1 else None
    return None


def _finished(scenario: Scenario, last: _Scheduled, agent_active: list[bool], engaged: list[bool], tick: int) -> bool:
    end = last.start_tick + len(last.frames)
    if tick <= end:
        return False
    if engaged[-1] and not agent_active[-1]:
        return False  # still preparing a reply; the scenario timeout bounds this
    since = engaged[end:tick]
    quiet = scenario.end_quiet_ms // FRAME_MS
    if any(agent_active[end:tick]):
        last_active = max(i for i, a in enumerate(since) if a)
        return len(since) - 1 - last_active >= quiet
    return len(since) >= 20000 // FRAME_MS  # the agent never answered
