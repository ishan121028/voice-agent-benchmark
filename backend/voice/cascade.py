"""Cascade voice agent: VAD -> endpointing -> STT -> ResearchService -> TTS -> speaker.

One class implements both arms; `CascadeConfig` switches the research-backed improvements on or off so the
baseline and enhanced arms differ only in the turn-taking/prosody layer, never in the reasoning core.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import logging
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Callable, Literal

from backend.core import prism
from backend.core.llm import LLMResponse, ReasoningLLM
from backend.core.service import ResearchService, Speculation, same_utterance
from backend.core.trace import tool_calls
from backend.core.turns import classify_utterance

from .audio import rms_db, trim_silence
from .clock import Clock
from .cues import Cues, TurnLevel, VoiceCues, worded_feeling
from .emotion import Emotion, EmotionModel
from .endpoint import SemanticEndpoint, SilenceEndpoint
from .playback import Segment, Speaker, TextEvent
from .prosody import restates, split_sentences, style_for
from .relay import PrefixModel
from .stt import STTStream
from .tts import TTS, Style, TTSError, synthesize_all
from .turn_detector import TextTurnDetector, TurnDetector, pcm24k_to_16k
from .vad import EnergyVAD, SpeechTracker

log = logging.getLogger(__name__)

ServiceFactory = Callable[..., ResearchService]  # (on_event, stream=False)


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
    noise_margin_db: float | None = None  # speech must clear the tracked room noise by this much (see vad.py)
    onset_ms: int = 60  # voiced time before a turn starts; longer ignores clicks and taps
    # full: synthesize everything, then play; stream: one streamed TTS request for the whole reply;
    # sentences: per-sentence requests with per-sentence prosody and bounded lookahead.
    tts_mode: Literal["full", "stream", "sentences"] = "stream"
    lookahead_sentences: int = 2
    # sentences mode: the first sentence is synthesized alone (fast first audio); everything that streams in while
    # it is being synthesized goes out as one request, so the rest of the reply flows without per-sentence restarts.
    merge_sentences: bool = True
    ack: bool = False
    # A "still working" line, only after this much silence while a reply is pending. Each phrase is used at
    # most once per session; production agents (e.g. Vapi's request-response-delayed) do the same.
    filler_after_ms: int | None = None
    fillers: tuple[str, ...] = ("Still pulling that together.", "Nearly there.", "Just a little longer.")
    # Speak the LLM's answer sentence by sentence as it streams, each one grounding-checked before release.
    stream_answers: bool = False
    voice_cues: bool = False  # pace/loudness/frustration cues into the LLM context and TTS delivery
    prosody: bool = False
    agent_backchannel: bool = False
    backchannel_text: str = "Mm-hmm."
    backchannel_min_user_ms: int = 2500
    backchannel_after_silence_ms: int = 350
    backchannel_cooldown_ms: int = 8000
    truncate_history: bool = False
    skip_restated_preface: bool = False  # drop an opening sentence that repeats the ack just spoken
    # Preemptive generation (LiveKit-style): at the endpoint probe, run the whole turn on a scratch copy of the
    # session with its audio held back; adopt it if the final transcript matches, else discard it.
    preemptive: bool = False
    # RelayS2S-style fast prefix: a small model's few opening words, synthesized during the probe and played
    # the instant the turn ends, while the main pipeline (told an opener was spoken) prepares the answer.
    relay_prefix: bool = False
    # With relay_prefix: a pre-synthesized acknowledgement word played the instant the turn ends; the prefix
    # model is told it was said and writes only what follows ("Okay." + "Nvidia, let's see.").
    instant_openers: tuple[str, ...] = ()
    # PRISM's affect-first delivery, applied to the instant opener: when the words state a feeling ("I'm worried",
    # "Ugh", "Wow"), the opener acknowledges it instead of a bare "Okay." Same zero latency (pre-synthesized).
    feeling_openers: tuple[tuple[str, str], ...] = ()
    # ParalinGPT-style serialized prediction: the LLM tags each message with the user's state and its reply style,
    # and the reply style sets one emotion for the whole spoken reply (see backend/core/paralinguistics.py).
    paralinguistic: bool = False
    # PRISM (arXiv:2606.12902, backend/core/prism.py): a structured perceiver state described to the LLM in one
    # sentence, a check of the predicted reply emotion and intensity against it, and a two-stage vocalizer.
    prism: bool = False
    preroll_ms: int = 600  # audio kept from before the onset: a short, soft first word ("buy") precedes it


BASELINE = CascadeConfig(name="baseline")
ENHANCED = CascadeConfig(
    name="enhanced",
    endpoint="semantic",
    probe_silence_ms=200,  # Pipecat's suggested VAD stop time with Smart Turn; speculation absorbs early probes
    barge_in="gated",
    echo_guard_db=10.0,
    noise_margin_db=10.0,
    onset_ms=120,
    tts_mode="sentences",
    ack=True,
    filler_after_ms=4500,
    stream_answers=True,
    voice_cues=True,
    prosody=True,
    agent_backchannel=True,
    truncate_history=True,
    # Off: the model writes its own lead-in and is told not to repeat it, and a word-overlap check dropped real
    # answers ("You don't have any Nvidia shares." after "Checking your Nvidia shares.").
    skip_restated_preface=False,
    preemptive=True,
    # One lead-in per turn: the model's own preamble or the tool's ack. A canned opener stacked on top of it
    # ("Okay." "Right." "Let's take a calm look.") sounded robotic in live calls.
    paralinguistic=True,
    prism=True,
)
PRESETS = {"baseline": BASELINE, "enhanced": ENHANCED}


class DelayedLLM:
    """Wraps an offline LLM with network time on the session clock: `delay_ms` to the first token, then
    `chars_per_s` of generation. Streams content to `on_text` in small chunks when asked."""

    streams = True

    def __init__(self, inner: ReasoningLLM, clock: Clock, delay_ms: float = 250.0, chars_per_s: float = 300.0) -> None:
        self.inner, self.clock, self.delay_ms, self.chars_per_s = inner, clock, delay_ms, chars_per_s
        self.model = inner.model

    async def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]],
                       on_text: Callable[[str], None] | None = None) -> LLMResponse:
        await self.clock.sleep_ms(self.delay_ms)
        resp = await self.inner.complete(messages, tools)
        text = resp.content or ""
        if on_text is None:
            await self.clock.sleep_ms(1000 * len(text) / self.chars_per_s)
            return resp
        for i in range(0, len(text), 20):
            chunk = text[i:i + 20]
            await self.clock.sleep_ms(1000 * len(chunk) / self.chars_per_s)
            on_text(chunk)
        return resp.model_copy(update={"first_token_ms": self.delay_ms})


TURN_AUDIO_BYTES = 8 * 24000 * 2  # the last 8 s of the user's turn (PCM16, 24 kHz): Smart Turn's window


@dataclass
class Ahead:
    """Work started at the endpoint probe for one user-turn generation, before the turn is confirmed over."""

    gen: int
    text: str
    opener: str | None = None  # cache key of the instant opener the prefix was written to follow
    emotion: asyncio.Task | None = None
    prepared: asyncio.Task | None = None  # computes cues, then starts the speculation
    spec: Speculation | None = None
    prefix: asyncio.Task | None = None  # -> PrefixAudio | None


_PREFIX_STYLE = Style(speed=1.05, emotion="content")
_FEELING_STYLES = {"worried": Style(speed=0.95, emotion="calm", tone="gentle, warm and reassuring"),
                   "frustrated": Style(speed=0.95, emotion="calm", tone="calm, steady and understanding"),
                   "excited": Style(speed=1.05, emotion="content", tone="bright and engaged")}


@dataclass
class PrefixAudio:
    """A relay prefix whose speech may still be synthesizing: it can start playing from the first chunk."""

    text: str
    chunks: list[bytes] = field(default_factory=list)
    done: bool = False
    task: asyncio.Task | None = None
    _wake: asyncio.Event = field(default_factory=asyncio.Event)

    def push(self, chunk: bytes) -> None:
        self.chunks.append(chunk)
        self._wake.set()

    def finish(self) -> None:
        self.done = True
        self._wake.set()

    def cancel(self) -> None:
        if self.task is not None and not self.task.done():
            self.task.cancel()

    async def drain(self) -> Any:
        i = 0
        while True:
            while i < len(self.chunks):
                yield self.chunks[i]
                i += 1
            if self.done:
                return
            self._wake.clear()
            await self._wake.wait()


def _cancel_prefix(task: asyncio.Task | None) -> None:
    """Cancel a prefix task, including speech synthesis it has already handed off."""
    if task is None:
        return
    if not task.done():
        task.cancel()
    elif not task.cancelled() and task.exception() is None and isinstance(task.result(), PrefixAudio):
        task.result().cancel()


@dataclass
class AgentEvent:
    t_ms: float
    kind: str
    data: dict[str, Any] = field(default_factory=dict)


class CascadeAgent:
    def __init__(self, config: CascadeConfig, *, service_factory: ServiceFactory, stt: STTStream, tts: TTS,
                 clock: Clock, session_id: str = "voice", turn_detector: TurnDetector | None = None,
                 emotion_model: EmotionModel | None = None, prefix_model: PrefixModel | None = None,
                 phrase_cache: dict[str, bytes] | None = None) -> None:
        """`phrase_cache` can be shared between calls with the same voice, so fixed phrases are synthesized once."""
        self.config, self.name = config, config.name
        self.clock, self.stt, self.tts, self.session_id = clock, stt, tts, session_id
        extra = {"paralinguistic": True} if config.paralinguistic else {}
        self.service = (service_factory(self._on_service_event, stream=True, **extra) if config.stream_answers
                        else service_factory(self._on_service_event, **extra))
        self.speaker = Speaker()
        self.vad = EnergyVAD(config.vad_threshold_db, config.echo_guard_db, config.noise_margin_db)
        self.endpoint = (SemanticEndpoint(config.probe_silence_ms, config.max_silence_ms)
                         if config.endpoint == "semantic" else SilenceEndpoint(config.silence_ms))
        self.events: list[AgentEvent] = []
        self.errors: list[str] = []
        self._tracker = SpeechTracker(onset_ms=config.onset_ms)
        self._preroll: collections.deque[tuple[bytes, float]] = collections.deque(
            maxlen=max(1, config.preroll_ms // 20))
        self._tasks: set[asyncio.Task] = set()
        self._busy_tasks: set[asyncio.Task] = set()
        self._cache: dict[str, bytes] = phrase_cache if phrase_cache is not None else {}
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
        self._cue_model = VoiceCues()
        self._level = TurnLevel()
        self._cues: Cues | None = None  # cues of the turn being answered
        self._feeling: tuple[int, str | None] = (-1, None)  # (seq, predicted reply style) of the current reply
        self._delivery: tuple[int, prism.Delivery | None] = (-1, None)  # (seq, PRISM vocalizer plan)
        self._onset_ms = 0.0
        self._committed_ms = float("-inf")
        self._turn_shape: tuple[float | None, float | None] = (None, None)  # (utterance span, energy spread)
        self._last_queued_ms = 0.0  # when agent audio was last queued
        self._fillers_left = list(config.fillers)
        self._said: dict[int, list[Segment]] = {}  # streamed sentences per response sequence
        self._queued: dict[int, list[tuple[str, int]]] = {}  # streamed sentences waiting for the synthesizer
        self._synthesizing = -1  # response sequence whose sentence is being synthesized
        self._answered = -1  # last response sequence that queued any reply content (not an ack or filler)
        self._last_turn: tuple[int, str] = (-1, "")  # (response seq, text) of the latest user turn answered
        self._cut_unanswered = -1  # response seq interrupted before it said anything
        self.turn_detector = turn_detector or TextTurnDetector()
        self.emotion_model = emotion_model if config.voice_cues else None
        self.prefix_model = prefix_model if config.relay_prefix else None
        self._need_audio = self.turn_detector.name != "text" or self.emotion_model is not None
        self._turn_audio = bytearray()
        self._probe_complete: bool | None = None
        self._ahead: Ahead | None = None
        self._held: dict[str, list[tuple[str, dict[str, Any]]]] = {}  # speculative service events, by scratch id
        self._live_scratch: str | None = None  # the adopted speculation whose events are now live
        self._openers_played = 0
        self._last_opener: str | None = None

    # ------------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        await self.stt.start()
        await self.tts.start()
        await self.warm_phrases()

    async def warm_phrases(self) -> None:
        """Synthesize the fixed phrases (backchannel, fillers, openers) that aren't cached yet."""
        cfg = self.config
        wanted: list[tuple[str, str, Style | None]] = []
        if cfg.agent_backchannel:
            wanted.append(("backchannel", cfg.backchannel_text,
                           style_for(cfg.backchannel_text, "filler") if cfg.prosody else None))
        if cfg.filler_after_ms is not None:
            wanted += [(f"filler:{t}", t, style_for(t, "filler") if cfg.prosody else None) for t in cfg.fillers]
        if self.prefix_model is not None:
            wanted += [(f"opener:{t}", t, _PREFIX_STYLE if cfg.prosody else None) for t in cfg.instant_openers]
            wanted += [(f"opener:{f}:{t}", t, _FEELING_STYLES.get(f) if cfg.prosody else None)
                       for f, t in cfg.feeling_openers]
        for key, text, style in wanted:
            if key not in self._cache:
                pcm = await synthesize_all(self.tts, text, style)
                # TTS clips carry a variable lead-in silence (~100-400 ms) that would delay first audio.
                self._cache[key] = trim_silence(pcm) or pcm

    async def stop(self) -> None:
        self._drop_ahead("stopped")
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
        if self.prefix_model is not None:
            for k, v in self.prefix_model.usage.items():
                usage[k] += v
            if self.prefix_model.usage:
                models.add(self.prefix_model.model)
        return {
            "stt_audio_seconds": round(self.stt.audio_seconds, 2),
            "tts_chars": self.tts.chars,
            "llm_usage": dict(usage),
            "llm_models": sorted(m for m in models if m),
            "tool_calls": tool_calls(self.service.tracer.events),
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
        if voiced and self.config.voice_cues:
            self._level.add(rms_db(frame))
        if not tr.in_speech:
            if tr.update(voiced):
                self._on_onset(t_ms)
            return
        if self._need_audio:
            self._turn_audio += frame
            if len(self._turn_audio) > TURN_AUDIO_BYTES:
                del self._turn_audio[:len(self._turn_audio) - TURN_AUDIO_BYTES]
        was_silent = tr.silence_ms > 0
        tr.update(voiced)
        if voiced:
            if was_silent:
                self._gen += 1
                self._probing = False
                self._drop_ahead("speech_resumed")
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
            if t > self._committed_ms:  # never resend audio an earlier commit already transcribed
                self.stt.send(f, t)

    # ------------------------------------------------------------------ user turn
    def _on_onset(self, t_ms: float) -> None:
        self._commits, self._probe_text, self._probing = [], None, False
        self._drop_ahead("new_turn")
        if self._need_audio:
            self._turn_audio = bytearray(b"".join(f for f, _ in self._preroll))
        self._level = TurnLevel()
        self._onset_ms = t_ms - self._tracker.speech_ms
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
        if self._tracker.speech_ms >= limit and not self.speaker.paused:
            if self.config.barge_in == "gated":
                # Stop talking now, but keep our place: the transcript decides between yielding the floor
                # and carrying on (a "mhm" or a cough shouldn't cost the user the answer).
                self.speaker.paused = True
                self._event("barge_in_hold", t_ms=t_ms)
                return
            self._barge = False
            self._interrupt(t_ms, reason="speech")

    def _commit(self) -> asyncio.Task[str]:
        self._stt_open, self._committed_ms = False, self._now
        task = self._spawn(self.stt.commit(), "stt.commit")
        self._commits.append(task)
        return task

    async def _transcript_so_far(self) -> str:
        texts = await asyncio.gather(*self._commits, return_exceptions=True)
        return " ".join(t.strip() for t in texts if isinstance(t, str) and t.strip())

    def _check_endpoint(self, t_ms: float) -> None:
        silence = self._tracker.silence_ms
        probe_text = self._probe_text if self._probe_gen == self._gen else None
        decision = self.endpoint.decide(silence, probe_text,
                                        self._probe_complete if probe_text is not None else None)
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
        audio = pcm24k_to_16k(bytes(self._turn_audio)) if self._need_audio else None
        emotion = None
        if self.emotion_model is not None and audio is not None and text:
            emotion = self._spawn(self.emotion_model.classify(audio), "emotion")
        cfg = self.config
        # The prefix and speculation don't depend on the verdict, so they run while the turn model thinks.
        if text and (cfg.preemptive or self.prefix_model is not None):
            self._start_ahead(gen, text, emotion)
        elif emotion is not None:
            self._ahead = Ahead(gen, text, emotion=emotion)
        verdict = await self.turn_detector.verdict(text, audio)
        if gen != self._gen:
            return  # the stale ahead is dropped by the next probe or end of turn
        self._probe_gen, self._probe_text, self._probing = gen, text, False
        self._probe_complete = verdict.complete
        self._event("probe", text=text, complete=verdict.complete, turn_prob=verdict.probability)
        if (cfg.agent_backchannel and not self.busy and text and not verdict.complete
                and self._tracker.speech_ms >= cfg.backchannel_min_user_ms
                and self._tracker.silence_ms >= cfg.backchannel_after_silence_ms
                and self._now - self._last_backchannel_ms >= cfg.backchannel_cooldown_ms
                and "backchannel" in self._cache):
            self._last_backchannel_ms = self._now
            self.speaker.play("backchannel", cfg.backchannel_text, self._cache["backchannel"], gain_db=-4.0)
            self._event("agent_backchannel")

    # ------------------------------------------------------------------ work ahead of the end of turn
    def _start_ahead(self, gen: int, text: str, emotion: asyncio.Task | None) -> None:
        self._drop_ahead("reprobe")
        ahead = Ahead(gen, text, emotion=emotion)
        self._ahead = ahead
        if self.busy or self._barge or self._truncations or classify_utterance(text) != "substantive":
            return  # talking over the agent, or a backchannel: nothing to prepare
        voiced_ms, mean_db = self._tracker.speech_ms, self._level.mean_db
        if self.config.preemptive:
            ahead.prepared = self._spawn(self._speculate(ahead, voiced_ms, mean_db), "speculate")
        if self.prefix_model is not None:
            ahead.opener = self._next_opener(text)
            spoken = ahead.opener.rpartition(":")[2] if ahead.opener else None
            ahead.prefix = self._spawn(self._make_prefix(text, spoken), "prefix")

    async def _speculate(self, ahead: Ahead, voiced_ms: float, mean_db: float | None) -> None:
        cues = None
        if self.config.voice_cues:
            emotion = await self._await_emotion(ahead.emotion)
            cues = self._cue_model.describe(ahead.text, voiced_ms, mean_db, emotion=emotion, commit=False,
                                            **self._prism_args(self._now))
        if self._ahead is not ahead:
            return
        spec = self.service.speculate(self.session_id, ahead.text, voice_cues=cues.text if cues else None,
                                      opener_spoken=self.prefix_model is not None)
        if spec is not None:
            self._held[spec.scratch_id] = []
            ahead.spec = spec
            self._event("speculation_started", text=ahead.text)

    async def _await_emotion(self, task: asyncio.Task | None) -> Emotion | None:
        if task is None:
            return None
        try:
            emotion = await asyncio.shield(task)
        except Exception as exc:  # noqa: BLE001 - emotion is optional colour, never fatal
            self._event("emotion_failed", error=repr(exc)[:120])
            return None
        if emotion is not None:
            self._event("emotion", label=emotion.label, score=emotion.score)
        return emotion

    def _drop_ahead(self, reason: str) -> None:
        ahead, self._ahead = self._ahead, None
        if ahead is not None:
            self._cancel_ahead(ahead, reason)

    def _cancel_ahead(self, ahead: Ahead, reason: str) -> None:
        for task in (ahead.prepared, ahead.emotion):
            if task is not None and not task.done():
                task.cancel()
        _cancel_prefix(ahead.prefix)
        if ahead.spec is not None:
            self._discard(ahead.spec, reason)

    def _discard(self, spec: Speculation, reason: str) -> None:
        self._held.pop(spec.scratch_id, None)
        self._event("speculation_discarded", reason=reason)
        self._spawn(self.service.discard(spec), "discard")

    def _next_opener(self, text: str = "") -> str | None:
        """A cache key suffix: a feeling opener when the words state a feeling (not twice running), else the next
        plain acknowledgement in rotation."""
        feeling = worded_feeling(text) if text else None
        match = next((f"{f}:{t}" for f, t in self.config.feeling_openers if f == feeling), None)
        if match is not None and match != self._last_opener:
            return match
        openers = self.config.instant_openers
        return openers[self._openers_played % len(openers)] if openers else None

    async def _make_prefix(self, text: str, after: str | None = None) -> PrefixAudio | None:
        """Returns as soon as the prefix text is known; its speech keeps streaming into the result."""
        assert self.prefix_model is not None
        last = next((s.text for s in reversed(self.speaker.history)
                     if s.kind in ("answer", "question", "info") and s.text), None)
        try:
            prefix = await self.prefix_model.prefix(text, last_agent=last, after=after)
        except Exception as exc:  # noqa: BLE001 - a missing prefix only costs latency
            self._event("prefix_failed", error=repr(exc)[:120])
            return None
        if not prefix:
            return None
        audio = PrefixAudio(prefix)
        style = _PREFIX_STYLE if self.config.prosody else None
        audio.task = self._spawn(self._synthesize_prefix(audio, style), "prefix_tts")
        return audio

    async def _synthesize_prefix(self, audio: PrefixAudio, style: Style | None) -> None:
        try:
            async with contextlib.aclosing(self.tts.stream(audio.text, style)) as chunks:
                async for chunk in chunks:
                    audio.push(chunk)
        except Exception as exc:  # noqa: BLE001 - a cut-short prefix only costs a few words
            self._event("prefix_failed", error=repr(exc)[:120])
        finally:
            audio.finish()

    # ------------------------------------------------------------------ end of turn
    def _end_turn(self, t_ms: float) -> None:
        if self._stt_open:
            self._commit()
        commits, barge = list(self._commits), self._barge
        voiced_ms, mean_db = self._tracker.speech_ms, self._level.mean_db
        self._turn_shape = (max(t_ms - self._tracker.silence_ms - self._onset_ms, 0.0), self._level.std_db)
        ahead = self._ahead if self._ahead is not None and self._ahead.gen == self._gen else None
        if ahead is None:
            self._drop_ahead("stale")
        self._ahead = None
        audio = bytes(self._turn_audio) if self._need_audio else b""
        self._tracker.reset()
        self._barge, self._probing, self._probe_text = False, False, None
        self._commits = []
        self._event("turn_end", barge=barge)
        self._spawn(self._finish_turn(commits, barge, voiced_ms, mean_db, ahead, audio), "finish_turn")

    async def _finish_turn(self, commits: list[asyncio.Task[str]], barge: bool, voiced_ms: float = 0.0,
                           mean_db: float | None = None, ahead: Ahead | None = None, audio: bytes = b"") -> None:
        texts = await asyncio.gather(*commits, return_exceptions=True)
        text = " ".join(t.strip() for t in texts if isinstance(t, str) and t.strip())
        kind = classify_utterance(text)
        words = len(text.split())
        if self.config.noise_margin_db is not None and words >= 4 and words * 1000 / max(voiced_ms, 1) > 12:
            # More words than the caller's detected voice could hold (people say about 3 a second): a TV or
            # someone across the room, picked up by speech recognition but not by the voice detector.
            kind = "empty"
        log.info("heard %r (%s, %.0f ms of voice)", text, kind, voiced_ms)
        self._event("transcript", text=text, utterance=kind)
        same = ahead is not None and same_utterance(ahead.text, text)
        if ahead is not None and (not same or kind == "empty" or (barge and kind != "substantive")):
            self._cancel_ahead(ahead, "transcript_changed" if not same else "not_a_turn")
            ahead = None
        if barge:
            if kind != "substantive":
                self.speaker.duck_db, self.speaker.paused = 0.0, False
                self._event("barge_in_ignored", text=text)
                return
            self._interrupt(self._now, reason="substantive")
        if kind == "empty":
            return
        prev_seq, prev_text = self._last_turn
        pending = self._respond_task is not None and not self._respond_task.done()
        continues = bool(prev_text) and self._answered != prev_seq and (pending or self._cut_unanswered == prev_seq)
        if continues:
            # The user paused mid-thought and carried on before we answered: one request, not two.
            text = f"{prev_text} {text}"
            self._event("turn_merged", text=text)
        word = None
        if self.prefix_model is not None and kind == "substantive":
            key = ahead.opener if ahead is not None and ahead.prefix is not None else self._next_opener(text)
            if key is not None:  # cached audio: plays now, before cues and the prefix are ready
                word = key.rpartition(":")[2]
                self._openers_played += ":" not in key
                self._last_opener = key
                self._last_queued_ms = self._now
                self.speaker.play("ack", word, self._cache[f"opener:{key}"])
                self._event("instant_opener", text=word)
        cues = None
        if self.config.voice_cues and kind == "substantive":
            emotion_task = ahead.emotion if ahead is not None else None
            if emotion_task is None and self.emotion_model is not None and audio:
                emotion_task = self._spawn(self.emotion_model.classify(pcm24k_to_16k(audio)), "emotion")
            emotion = await self._await_emotion(emotion_task)
            span_ms, std_db = self._turn_shape
            cues = self._cue_model.describe(text, voiced_ms, mean_db, interrupted=barge, emotion=emotion,
                                            span_ms=span_ms, std_db=std_db, prism_mode=self.config.prism)
            self._event("voice_cues", labels=cues.labels, mood=cues.mood,
                        **({"state": asdict(cues.state), "summary": cues.summary} if cues.state else {}))
        opener = self.prefix_model is not None and kind == "substantive"
        spec = None
        if ahead is not None and ahead.prepared is not None:
            await asyncio.gather(ahead.prepared, return_exceptions=True)
            spec = ahead.spec
            if spec is not None and not spec.matches(text, cues.text if cues else None, opener):
                self._discard(spec, "cues_changed")
                spec = None
        prefix = None
        if opener:
            reuse = ahead is not None and ahead.prefix is not None
            prefix = ahead.prefix if reuse else self._spawn(self._make_prefix(text, word), "prefix")
        elif ahead is not None:
            _cancel_prefix(ahead.prefix)
        self._seq += 1
        self._cues = cues
        if self._respond_task is not None and not self._respond_task.done():
            self._respond_task.cancel()
        self._last_turn = (self._seq, text)
        self._respond_task = self._spawn(
            self._respond(self._seq, text, cues.text if cues else None, spec=None if continues else spec,
                          prefix=prefix, opener=opener, continues=bool(continues)),
            "respond")

    def _interrupt(self, t_ms: float, *, reason: str) -> None:
        if self._respond_task is not None and not self._respond_task.done() and self._answered != self._last_turn[0]:
            self._cut_unanswered = self._last_turn[0]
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
    def _style(self, text: str, kind: str) -> Style | None:
        return self._finish_style(style_for(text, kind) if self.config.prosody else None)

    def _prism_args(self, now: float) -> dict[str, Any]:
        """Turn shape for the PRISM perceiver while the user may still be talking (speculation)."""
        if not self.config.prism:
            return {}
        span = max(now - self._tracker.silence_ms - self._onset_ms, 0.0)
        return {"span_ms": span, "std_db": self._level.std_db, "prism_mode": True}

    def _finish_style(self, style: Style | None) -> Style | None:
        style = self._cues.apply(style) if self._cues else style
        seq, feeling = self._feeling
        if feeling and seq == self._seq:
            style = replace(style or Style(), feeling=feeling)
        dseq, plan = self._delivery
        if plan is not None and dseq == self._seq:
            style = prism.apply_to(style or Style(), plan)  # type: ignore[assignment]
        return style

    def _plan_delivery(self, payload: dict[str, Any]) -> None:
        """PRISM Manager check plus Vocalizer, once the reply's predicted emotion arrives."""
        state = self._cues.state if self._cues is not None else None
        decision = prism.align(payload.get("user") or "neutral", payload.get("reply") or "neutral",
                               payload.get("intensity"), state)
        if decision.fixes:
            self._event("alignment_fix", predicted=payload.get("reply"), intensity=payload.get("intensity"),
                        reply=decision.reply, fixed_intensity=decision.intensity, fixes=list(decision.fixes))
        plan = prism.vocalize(decision.reply, decision.intensity, state)
        self._feeling = (self._seq, plan.feeling)
        self._delivery = (self._seq, plan)
        self._event("delivery", **plan.as_dict())

    def _on_service_event(self, kind: str, payload: dict[str, Any]) -> None:
        sid = payload.get("session_id")
        if sid not in (None, self.session_id, self._live_scratch):
            if sid in self._held:
                self._held[sid].append((kind, payload))  # speculative: hold until adopted
            return
        self._handle_service_event(kind, payload)

    def _handle_service_event(self, kind: str, payload: dict[str, Any]) -> None:
        if kind == "tone":
            self._feeling = (self._seq, payload.get("reply"))
            self._event("tone", user=payload.get("user"), reply=payload.get("reply"),
                        intensity=payload.get("intensity"))
            if self.config.prism:
                self._plan_delivery(payload)
            return
        if kind == "say" and self.config.stream_answers:
            self._say(payload)
            return
        if kind != "ack" or not self.config.ack or self._spoke_seq == self._seq:
            return
        seq = self._seq
        self._spoke_seq, self._last_queued_ms = seq, self._now
        text = payload.get("text", "")
        self._ack_said = (seq, text)
        key = f"ack:{text}"
        if key in self._cache:  # acks repeat ("Setting up that order."), so each is synthesized once
            self.speaker.play("ack", text, self._cache[key])
            return
        seg = self.speaker.open("ack", text)
        style = Style(speed=1.05, emotion="content") if self.config.prosody else None
        self._spawn(self._stream_into(seg, seq, self._finish_style(style), cache_key=key), "ack")

    def _say(self, payload: dict[str, Any]) -> None:
        """One grounded sentence of a streaming reply: queue it now, synthesize with bounded lookahead."""
        seq, text = self._seq, payload.get("text", "")
        if not text:
            return
        self._spoke_seq, self._last_queued_ms = seq, self._now
        if seq not in self._said:
            self._said = {seq: []}  # only the current reply's sentences matter
            if (self.config.skip_restated_preface and self._ack_said[0] == seq
                    and restates(text, self._ack_said[1])):
                self._event("preface_skipped", text=text)
                return
        segs = self._said[seq]
        dseq, plan = self._delivery
        if plan is not None and dseq == seq:
            text = prism.shape_text(text, plan, headline=not segs)
        self._answered = seq
        self._event("say", text=text)
        rev = int(payload.get("revision") or 0)
        if self.config.merge_sentences:
            self._queued.setdefault(seq, []).append((text, rev))
            if self._synthesizing != seq:
                self._spawn(self._synthesize_queued(seq), "say")
            return
        seg = self.speaker.open("answer", text, turn=rev)
        segs.append(seg)
        self._spawn(self._synthesize_said(seg, seq, segs, len(segs) - 1), "say")

    async def _synthesize_queued(self, seq: int) -> None:
        """Synthesize streamed sentences one request at a time; whatever arrived meanwhile becomes the next request."""
        self._synthesizing = seq
        try:
            while seq == self._seq and self._queued.get(seq):
                batch, self._queued[seq] = self._queued[seq], []
                seg = self.speaker.open("answer", " ".join(t for t, _ in batch), turn=batch[0][1])
                self._said.setdefault(seq, []).append(seg)
                await self._stream_into(seg, seq, self._style(seg.text, "answer"))
        finally:
            if self._synthesizing == seq:
                self._synthesizing = -1
            self._queued.pop(seq, None)

    async def _synthesize_said(self, seg: Segment, seq: int, segs: list[Segment], index: int) -> None:
        ahead = index - self.config.lookahead_sentences
        while ahead >= 0 and segs[ahead].start_ms is None and not segs[ahead].interrupted and seq == self._seq:
            await self.clock.sleep_ms(20)
        if seq != self._seq:
            self.speaker.close(seg)
            return
        await self._stream_into(seg, seq, self._style(seg.text, "answer"))

    async def _filler(self, seq: int) -> None:
        after = self.config.filler_after_ms
        assert after is not None
        await self.clock.sleep_ms(after)
        while seq == self._seq and self._fillers_left:
            if not self.speaker.holding_floor and self._now - self._last_queued_ms >= after:
                text = self._fillers_left.pop(0)
                self._spoke_seq, self._last_queued_ms = seq, self._now
                self.speaker.play("filler", text, self._cache[f"filler:{text}"])
                self._event("filler", text=text)
                return
            await self.clock.sleep_ms(100)

    async def _play_prefix(self, seg: Segment, seq: int, task: asyncio.Task) -> None:
        try:
            result = (await asyncio.gather(task, return_exceptions=True))[0]
            audio = result if isinstance(result, PrefixAudio) else None
            if seq != self._seq or audio is None or self._said.get(seq):
                if audio is not None:
                    audio.cancel()
                    self._event("prefix_dropped", text=audio.text)
                return  # stale, empty, or the answer already caught up: don't hold it back
            seg.text = audio.text
            self._ack_said, self._last_queued_ms = (seq, audio.text), self._now
            self._event("prefix", text=audio.text)
            async for chunk in audio.drain():
                if seq != self._seq or seg.interrupted:
                    audio.cancel()
                    break
                self.speaker.append(seg, chunk)
        finally:
            self.speaker.close(seg)

    async def _respond(self, seq: int, text: str, voice_cues: str | None = None, *,
                       spec: Speculation | None = None, prefix: asyncio.Task | None = None,
                       opener: bool = False, continues: bool = False) -> None:
        self._last_queued_ms = self._now
        if prefix is not None:
            seg = self.speaker.open("ack", "")  # reserve the slot so the prefix plays before the answer
            self._spoke_seq = seq
            if prefix.done():
                await self._play_prefix(seg, seq, prefix)
            else:
                self._spawn(self._play_prefix(seg, seq, prefix), "prefix")
        filler = None
        if self.config.filler_after_ms is not None:
            filler = self._spawn(self._filler(seq), "filler")
        try:
            if self._truncations:
                pending, self._truncations = self._truncations, []
                await asyncio.wait(pending)  # unlike gather, a cancelled wait leaves the edits running
            if spec is not None:
                self._live_scratch = spec.scratch_id
                self._event("speculation_adopted", text=text, held=len(self._held.get(spec.scratch_id, [])))
                for kind_, payload in self._held.pop(spec.scratch_id, []):
                    self._handle_service_event(kind_, payload)
                resp = await self.service.adopt(spec)
            else:
                resp = await self.service.handle_utterance(self.session_id, text, voice_cues=voice_cues,
                                                           opener_spoken=opener, continues=continues)
        finally:
            if filler is not None:
                filler.cancel()
        if resp is None or seq != self._seq:
            self._event("response_dropped", seq=seq, stale=seq != self._seq)
            return
        status = resp.get("status", "answer")
        kind = status if status in ("answer", "question", "info") else "answer"
        spoken = resp.get("spoken_text") or resp.get("text", "")
        self._event("response", status=status, revision=resp.get("revision"), text=spoken,
                    streamed=bool(resp.get("already_spoken")), source=resp.get("source"))
        if resp.get("already_spoken") and self.config.stream_answers:
            return  # every sentence was voiced as it streamed
        self._spoke_seq = self._answered = seq
        rev = int(resp.get("revision") or 0)
        if self.config.tts_mode == "stream":
            seg = self.speaker.open(kind, spoken, turn=rev)
            await self._stream_into(seg, seq, self._style(spoken, kind))
            return
        if self.config.tts_mode == "full":
            seg = self.speaker.open(kind, spoken, turn=rev)
            style = self._style(spoken, kind)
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
        if self.config.merge_sentences and len(sentences) > 2:
            sentences = [sentences[0], " ".join(sentences[1:])]  # quick first audio, then one flowing request
        segs: list[Segment] = []
        for i, sentence in enumerate(sentences):
            ahead = i - self.config.lookahead_sentences
            while ahead >= 0 and segs[ahead].start_ms is None and not segs[ahead].interrupted:
                await self.clock.sleep_ms(20)  # don't synthesize too far ahead of what is audible
            if seq != self._seq:
                return
            seg = self.speaker.open(kind, sentence, turn=rev)
            segs.append(seg)
            await self._stream_into(seg, seq, self._style(sentence, kind))

    async def _stream_into(self, seg: Segment, seq: int, style: Style | None, cache_key: str | None = None) -> None:
        pcm, complete = bytearray(), False
        try:
            async with contextlib.aclosing(self.tts.stream(seg.text, style)) as chunks:
                async for chunk in chunks:
                    if seq != self._seq or seg.interrupted:
                        break
                    self.speaker.append(seg, chunk)
                    pcm += chunk
                else:
                    complete = True
        except TTSError as exc:
            self.errors.append(f"tts: {exc}")
        finally:
            self.speaker.close(seg)
        if cache_key and complete and pcm and len(self._cache) < 500:
            self._cache[cache_key] = bytes(pcm)


def make_config(name: str, **overrides: Any) -> CascadeConfig:
    return replace(PRESETS[name], **overrides)
