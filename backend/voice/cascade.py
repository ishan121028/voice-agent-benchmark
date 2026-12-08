"""Cascade voice agent: VAD -> endpointing -> STT -> ResearchService -> TTS -> speaker.

One class implements both arms; `CascadeConfig` switches the research-backed improvements on or off so the
baseline and enhanced arms differ only in the turn-taking/prosody layer, never in the reasoning core.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import logging
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Literal

from backend.core.llm import LLMResponse, ReasoningLLM
from backend.core.service import ResearchService
from backend.core.turns import classify_utterance

from .clock import Clock
from .endpoint import SemanticEndpoint, SilenceEndpoint, looks_complete
from .playback import Segment, Speaker, TextEvent
from .prosody import restates, split_sentences, style_for
from .stt import STTStream
from .tts import TTS, Style, TTSError, synthesize_all
from .vad import EnergyVAD, SpeechTracker

log = logging.getLogger(__name__)

ServiceFactory = Callable[[Callable[[str, dict[str, Any]], None]], ResearchService]


@dataclass(frozen=True)
class CascadeConfig:
    name: str = "cascade"
    endpoint: Literal["silence", "semantic"] = "silence"
    silence_ms: int = 800
    probe_silence_ms: int = 250
    max_silence_ms: int = 1500
    barge_in: Literal["naive", "gated"] = "naive"
    naive_min_speech_ms: int = 200  # naive: any speech this long stops playback
    gated_max_backchannel_ms: int = 700  # gated: longer speech is a real interruption even before transcript
    duck_db: float = -12.0
    echo_guard_db: float | None = None
    vad_threshold_db: float = -40.0
    # full: synthesize everything, then play; stream: one streamed TTS request for the whole reply;
    # sentences: per-sentence requests with per-sentence prosody and bounded lookahead.
    tts_mode: Literal["full", "stream", "sentences"] = "stream"
    lookahead_sentences: int = 2
    ack: bool = False
    filler_after_ms: int | None = None
    filler_text: str = "One moment."
    prosody: bool = False
    agent_backchannel: bool = False
    backchannel_text: str = "Mm-hmm."
    backchannel_min_user_ms: int = 2500
    backchannel_after_silence_ms: int = 350
    backchannel_cooldown_ms: int = 8000
    truncate_history: bool = False
    skip_restated_preface: bool = False  # drop an opening sentence that repeats the ack just spoken
    preroll_ms: int = 200


BASELINE = CascadeConfig(name="baseline")
ENHANCED = CascadeConfig(
    name="enhanced",
    endpoint="semantic",
    barge_in="gated",
    echo_guard_db=10.0,
    tts_mode="sentences",
    ack=True,
    filler_after_ms=600,
    prosody=True,
    agent_backchannel=True,
    truncate_history=True,
    skip_restated_preface=True,
)
PRESETS = {"baseline": BASELINE, "enhanced": ENHANCED}


class DelayedLLM:
    """Adds a fixed per-call latency (on the session clock) to an offline LLM, to mimic network time."""

    def __init__(self, inner: ReasoningLLM, clock: Clock, delay_ms: float = 250.0) -> None:
        self.inner, self.clock, self.delay_ms = inner, clock, delay_ms
        self.model = inner.model

    async def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse:
        await self.clock.sleep_ms(self.delay_ms)
        return await self.inner.complete(messages, tools)


@dataclass
class AgentEvent:
    t_ms: float
    kind: str
    data: dict[str, Any] = field(default_factory=dict)


class CascadeAgent:
    def __init__(self, config: CascadeConfig, *, service_factory: ServiceFactory, stt: STTStream, tts: TTS,
                 clock: Clock, session_id: str = "voice") -> None:
        self.config, self.name = config, config.name
        self.clock, self.stt, self.tts, self.session_id = clock, stt, tts, session_id
        self.service = service_factory(self._on_service_event)
        self.speaker = Speaker()
        self.vad = EnergyVAD(config.vad_threshold_db, config.echo_guard_db)
        self.endpoint = (SemanticEndpoint(config.probe_silence_ms, config.max_silence_ms)
                         if config.endpoint == "semantic" else SilenceEndpoint(config.silence_ms))
        self.events: list[AgentEvent] = []
        self.errors: list[str] = []
        self._tracker = SpeechTracker()
        self._preroll: collections.deque[tuple[bytes, float]] = collections.deque(
            maxlen=max(1, config.preroll_ms // 20))
        self._tasks: set[asyncio.Task] = set()
        self._busy_tasks: set[asyncio.Task] = set()
        self._cache: dict[str, bytes] = {}
        # user turn state
        self._stt_open = False
        self._commits: list[asyncio.Task[str]] = []
        self._gen = 0  # bumps whenever speech resumes; invalidates an in-flight probe
        self._probe_gen = -1
        self._probe_text: str | None = None
        self._probing = False
        self._barge = False  # this user turn started while the agent held the floor
        self._last_backchannel_ms = -1e9
        # response state
        self._seq = 0
        self._respond_task: asyncio.Task | None = None
        self._spoke_seq = -1  # last response sequence that queued any audio
        self._ack_said: tuple[int, str] = (-1, "")  # (seq, text) of the latest ack
        self._truncations: list[asyncio.Task] = []  # history edits that must land before the next graph run
        self._now = 0.0

    # ------------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        await self.stt.start()
        await self.tts.start()
        for text, kind in ((self.config.filler_text, "filler"), (self.config.backchannel_text, "backchannel")):
            if (kind == "filler" and self.config.filler_after_ms is not None) or (
                    kind == "backchannel" and self.config.agent_backchannel):
                style = style_for(text, "filler") if self.config.prosody else None
                self._cache[kind] = await synthesize_all(self.tts, text, style)

    async def stop(self) -> None:
        for t in list(self._tasks):
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        await self.stt.close()
        await self.tts.close()

    @property
    def text_log(self) -> list[TextEvent]:
        return self.speaker.text_log

    def stats(self) -> dict[str, Any]:
        usage: dict[str, int] = collections.Counter()
        models: set[str] = set()
        for ev in self.service.tracer.events:
            if ev["type"] == "llm_call":
                models.add(ev.get("model", ""))
                for k, v in (ev.get("usage") or {}).items():
                    if isinstance(v, int):
                        usage[k] += v
        return {
            "stt_audio_seconds": round(self.stt.audio_seconds, 2),
            "tts_chars": self.tts.chars,
            "llm_usage": dict(usage),
            "llm_models": sorted(m for m in models if m),
            "errors": list(self.errors),
            "events": [{"t_ms": e.t_ms, "kind": e.kind, **e.data} for e in self.events],
        }

    # ------------------------------------------------------------------ helpers
    @property
    def busy(self) -> bool:
        """True while a reply is being prepared, even if nothing is audible yet."""
        return bool(self._busy_tasks)

    def _spawn(self, coro: Any, label: str) -> asyncio.Task:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        if label in ("finish_turn", "respond"):
            self._busy_tasks.add(task)

        def done(t: asyncio.Task) -> None:
            self._tasks.discard(t)
            self._busy_tasks.discard(t)
            if not t.cancelled() and t.exception() is not None:
                self.errors.append(f"{label}: {t.exception()!r}")
                log.error("%s failed", label, exc_info=t.exception())

        task.add_done_callback(done)
        return task

    def _event(self, kind: str, /, **data: Any) -> None:
        self.events.append(AgentEvent(round(self._now, 1), kind, data))

    @property
    def busy(self) -> bool:
        """The agent holds the floor: it is talking, or about to (a response is in flight)."""
        pending = self._respond_task is not None and not self._respond_task.done()
        return pending or self.speaker.holding_floor

    # ------------------------------------------------------------------ audio I/O
    def read_output(self, t_ms: float) -> bytes:
        return self.speaker.read_frame(t_ms)

    def push_input(self, frame: bytes, t_ms: float) -> None:
        self._now = t_ms
        voiced = self.vad.is_speech(frame, self.speaker.playback_db)
        self._preroll.append((frame, t_ms))
        tr = self._tracker
        if not tr.in_speech:
            if tr.update(voiced):
                self._on_onset(t_ms)
            return
        was_silent = tr.silence_ms > 0
        tr.update(voiced)
        if voiced:
            if was_silent:
                self._gen += 1
                self._probing = False
            if self._stt_open:
                self.stt.send(frame, t_ms)
            else:  # speech resumed after a probe commit: reopen with pre-roll so the first syllable is kept
                self._open_stt()
            self._check_barge_in(t_ms)
            return
        if self._stt_open:
            self.stt.send(frame, t_ms)
        self._check_endpoint(t_ms)

    def _open_stt(self) -> None:
        self._stt_open = True
        for f, t in self._preroll:
            self.stt.send(f, t)

    # ------------------------------------------------------------------ user turn
    def _on_onset(self, t_ms: float) -> None:
        self._commits, self._probe_text, self._probing = [], None, False
        self._gen += 1
        self._barge = self.busy
        self._event("user_onset", barge=self._barge)
        self._open_stt()
        if self._barge and self.config.barge_in == "gated":
            self.speaker.duck_db = self.config.duck_db

    def _check_barge_in(self, t_ms: float) -> None:
        if not self._barge:
            return
        limit = (self.config.naive_min_speech_ms if self.config.barge_in == "naive"
                 else self.config.gated_max_backchannel_ms)
        if self._tracker.speech_ms >= limit:
            self._barge = False
            self._interrupt(t_ms, reason="speech")

    def _commit(self) -> asyncio.Task[str]:
        self._stt_open = False
        task = self._spawn(self.stt.commit(), "stt.commit")
        self._commits.append(task)
        return task

    async def _transcript_so_far(self) -> str:
        texts = await asyncio.gather(*self._commits, return_exceptions=True)
        return " ".join(t.strip() for t in texts if isinstance(t, str) and t.strip())

    def _check_endpoint(self, t_ms: float) -> None:
        silence = self._tracker.silence_ms
        probe_text = self._probe_text if self._probe_gen == self._gen else None
        decision = self.endpoint.decide(silence, probe_text)
        if self._barge and probe_text is not None and classify_utterance(probe_text) != "substantive":
            decision = "end"  # a backchannel over our speech: resolve now, don't hold the duck for 1.5 s
        if decision == "probe" and not self._probing:
            self._probing = True
            if self._stt_open:
                self._commit()
            self._spawn(self._probe(self._gen), "probe")
        elif decision == "end":
            self._end_turn(t_ms)

    async def _probe(self, gen: int) -> None:
        text = await self._transcript_so_far()
        if gen != self._gen:
            return
        self._probe_gen, self._probe_text, self._probing = gen, text, False
        self._event("probe", text=text, complete=looks_complete(text))
        cfg = self.config
        if (cfg.agent_backchannel and not self.busy and text and not looks_complete(text)
                and self._tracker.speech_ms >= cfg.backchannel_min_user_ms
                and self._tracker.silence_ms >= cfg.backchannel_after_silence_ms
                and self._now - self._last_backchannel_ms >= cfg.backchannel_cooldown_ms
                and "backchannel" in self._cache):
            self._last_backchannel_ms = self._now
            self.speaker.play("backchannel", cfg.backchannel_text, self._cache["backchannel"], gain_db=-4.0)
            self._event("agent_backchannel")

    def _end_turn(self, t_ms: float) -> None:
        if self._stt_open:
            self._commit()
        commits, barge = list(self._commits), self._barge
        self._tracker.reset()
        self._barge, self._probing, self._probe_text = False, False, None
        self._commits = []
        self._event("turn_end", barge=barge)
        self._spawn(self._finish_turn(commits, barge), "finish_turn")

    async def _finish_turn(self, commits: list[asyncio.Task[str]], barge: bool) -> None:
        texts = await asyncio.gather(*commits, return_exceptions=True)
        text = " ".join(t.strip() for t in texts if isinstance(t, str) and t.strip())
        kind = classify_utterance(text)
        self._event("transcript", text=text, utterance=kind)
        if barge:
            if kind != "substantive":
                self.speaker.duck_db = 0.0
                self._event("barge_in_ignored", text=text)
                return
            self._interrupt(self._now, reason="substantive")
        if kind == "empty":
            return
        self._seq += 1
        if self._respond_task is not None and not self._respond_task.done():
            self._respond_task.cancel()
        self._respond_task = self._spawn(self._respond(self._seq, text), "respond")

    def _interrupt(self, t_ms: float, *, reason: str) -> None:
        self._seq += 1  # anything still in flight is now stale
        if self._respond_task is not None and not self._respond_task.done():
            self._respond_task.cancel()
        cut = self.speaker.flush(t_ms)
        self._event("interrupt", reason=reason, cut=[s.text[:40] for s in cut])
        if self.config.truncate_history:
            revisions = {s.turn for s in cut if s.kind in ("answer", "question", "info") and s.turn}
            for rev in revisions:
                heard = " ".join(
                    s.played_text() for s in self.speaker.history
                    if s.turn == rev and s.kind in ("answer", "question", "info")).strip()
                self._truncations.append(self._spawn(self._record_playback(rev, heard), "record_playback"))

    async def _record_playback(self, rev: int, heard: str) -> None:
        await self.service.record_playback(self.session_id, rev, heard)
        self._event("history_truncated", revision=rev, heard=heard)

    # ------------------------------------------------------------------ response
    def _on_service_event(self, kind: str, payload: dict[str, Any]) -> None:
        if kind != "ack" or not self.config.ack or self._spoke_seq == self._seq:
            return
        seq = self._seq
        self._spoke_seq = seq
        self._ack_said = (seq, payload.get("text", ""))
        seg = self.speaker.open("ack", payload.get("text", ""))
        self._spawn(self._stream_into(seg, seq, Style(speed=1.05, emotion="content") if self.config.prosody else None),
                    "ack")

    async def _filler(self, seq: int) -> None:
        assert self.config.filler_after_ms is not None
        await self.clock.sleep_ms(self.config.filler_after_ms)
        if seq == self._seq and self._spoke_seq != seq and "filler" in self._cache:
            self._spoke_seq = seq
            self.speaker.play("filler", self.config.filler_text, self._cache["filler"])
            self._event("filler")

    async def _respond(self, seq: int, text: str) -> None:
        filler = None
        if self.config.filler_after_ms is not None:
            filler = self._spawn(self._filler(seq), "filler")
        try:
            if self._truncations:
                pending, self._truncations = self._truncations, []
                await asyncio.wait(pending)  # unlike gather, a cancelled wait leaves the edits running
            resp = await self.service.handle_utterance(self.session_id, text)
        finally:
            if filler is not None:
                filler.cancel()
        if resp is None or seq != self._seq:
            self._event("response_dropped", seq=seq, stale=seq != self._seq)
            return
        status = resp.get("status", "answer")
        kind = status if status in ("answer", "question", "info") else "answer"
        spoken = resp.get("spoken_text") or resp.get("text", "")
        self._event("response", status=status, revision=resp.get("revision"), text=spoken)
        self._spoke_seq = seq
        rev = int(resp.get("revision") or 0)
        if self.config.tts_mode == "stream":
            seg = self.speaker.open(kind, spoken, turn=rev)
            await self._stream_into(seg, seq, style_for(spoken, kind) if self.config.prosody else None)
            return
        if self.config.tts_mode == "full":
            seg = self.speaker.open(kind, spoken, turn=rev)
            style = style_for(spoken, kind) if self.config.prosody else None
            try:
                pcm = await synthesize_all(self.tts, spoken, style)
                if seq == self._seq:
                    self.speaker.append(seg, pcm)
            except TTSError as exc:
                self.errors.append(f"tts: {exc}")
            finally:
                self.speaker.close(seg)
            return
        sentences = split_sentences(spoken)
        if (self.config.skip_restated_preface and len(sentences) > 1 and self._ack_said[0] == seq
                and restates(sentences[0], self._ack_said[1])):
            self._event("preface_skipped", text=sentences[0])
            sentences = sentences[1:]
        segs: list[Segment] = []
        for i, sentence in enumerate(sentences):
            ahead = i - self.config.lookahead_sentences
            while ahead >= 0 and segs[ahead].start_ms is None and not segs[ahead].interrupted:
                await self.clock.sleep_ms(20)  # don't synthesize too far ahead of what is audible
            if seq != self._seq:
                return
            seg = self.speaker.open(kind, sentence, turn=rev)
            segs.append(seg)
            await self._stream_into(seg, seq, style_for(sentence, kind) if self.config.prosody else None)

    async def _stream_into(self, seg: Segment, seq: int, style: Style | None) -> None:
        try:
            async with contextlib.aclosing(self.tts.stream(seg.text, style)) as chunks:
                async for chunk in chunks:
                    if seq != self._seq or seg.interrupted:
                        break
                    self.speaker.append(seg, chunk)
        except TTSError as exc:
            self.errors.append(f"tts: {exc}")
        finally:
            self.speaker.close(seg)


def make_config(name: str, **overrides: Any) -> CascadeConfig:
    return replace(PRESETS[name], **overrides)
