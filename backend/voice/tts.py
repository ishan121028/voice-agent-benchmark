"""Text-to-speech streams (24 kHz PCM16 mono)."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import uuid
import zlib
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.parse import urlencode

from .audio import ms_to_bytes, speech_like
from .clock import Clock

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Style:
    """Per-utterance delivery controls (mapped to Cartesia `generation_config`)."""

    speed: float | None = None  # 0.6-1.5
    emotion: str | None = None  # neutral | calm | content | sad | angry ...
    volume: float | None = None  # 0.5-2.0
    tone: str | None = None  # free-text delivery note for instruction-following TTS (OpenAI), e.g. "calm, reassuring"
    feeling: str | None = None  # the reply's predicted style for the whole turn (paralinguistics.REPLY_STYLES)
    intensity: float | None = None  # PRISM's expressive intensity for `feeling`, 0-1 (backend/core/prism.py)
    patient: bool = False  # PRISM vocalizer: slower, with short pauses, for a halting or unsure caller

    def generation_config(self) -> dict[str, Any]:
        emotion = _CARTESIA_FEELING.get(self.feeling or "", self.emotion)
        return {k: v for k, v in (("speed", self.speed), ("emotion", emotion), ("volume", self.volume))
                if v is not None}


# Cartesia's emotion labels closest to each reply style; one label for the whole reply keeps the voice steady.
_CARTESIA_FEELING = {"neutral": "neutral", "warm": "content", "upbeat": "content", "reassuring": "calm",
                     "serious": "calm", "apologetic": "sad"}


class TTSError(RuntimeError):
    pass


class TTS(Protocol):
    chars: int

    async def start(self) -> None: ...
    def stream(self, text: str, style: Style | None = None) -> AsyncIterator[bytes]: ...
    async def close(self) -> None: ...


async def synthesize_all(tts: TTS, text: str, style: Style | None = None) -> bytes:
    out = bytearray()
    async for chunk in tts.stream(text, style):
        out += chunk
    return bytes(out)


class FakeTTS:
    """Deterministic stand-in: ~16 characters per second of speech-like audio, streamed after a first-chunk delay."""

    def __init__(self, clock: Clock, *, ms_per_char: float = 62.0, first_chunk_ms: float = 180.0,
                 realtime_factor: float = 0.2, chunk_ms: float = 200.0, level_db: float = -20.0) -> None:
        self.clock = clock
        self.ms_per_char, self.first_chunk_ms = ms_per_char, first_chunk_ms
        self.realtime_factor, self.chunk_ms, self.level_db = realtime_factor, chunk_ms, level_db
        self.chars = 0
        self.requests: list[tuple[str, Style | None]] = []

    async def start(self) -> None:
        pass

    async def stream(self, text: str, style: Style | None = None) -> AsyncIterator[bytes]:
        self.chars += len(text)
        self.requests.append((text, style))
        speed = (style.speed if style and style.speed else 1.0)
        pcm = speech_like(len(text) * self.ms_per_char / speed, seed=zlib.crc32(text.encode()), level_db=self.level_db)
        await self.clock.sleep_ms(self.first_chunk_ms)
        step = ms_to_bytes(self.chunk_ms)
        for i in range(0, len(pcm), step):
            if i:
                await self.clock.sleep_ms(self.chunk_ms * self.realtime_factor)
            yield pcm[i : i + step]

    async def close(self) -> None:
        pass


class CartesiaTTS:
    """Cartesia Sonic over one multiplexed WebSocket; each utterance gets its own context."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        voice_id: str | None = None,
        model: str | None = None,
        version: str | None = None,
        url: str = "wss://api.cartesia.ai/tts/websocket",
        timeout_s: float = 15.0,
    ) -> None:
        self.api_key = api_key or os.getenv("CARTESIA_API_KEY", "")
        self.voice_id = voice_id or os.getenv("CARTESIA_VOICE_ID", "")
        self.model = model or os.getenv("CARTESIA_MODEL", "sonic-3")
        self.version = version or os.getenv("CARTESIA_VERSION", "2025-04-16")
        self.url, self.timeout_s = url, timeout_s
        self.chars = 0
        self._ws: Any = None
        self._queues: dict[str, asyncio.Queue[dict[str, Any]]] = {}
        self._recv_task: asyncio.Task | None = None
        self._lock = asyncio.Lock()

    async def start(self) -> None:
        if not self.api_key or not self.voice_id:
            raise RuntimeError("CARTESIA_API_KEY and CARTESIA_VOICE_ID must be set")
        await self._connect()

    async def _connect(self) -> None:
        from websockets.asyncio.client import connect

        query = urlencode({"cartesia_version": self.version})
        headers = {"Authorization": f"Bearer {self.api_key}", "X-API-Key": self.api_key,
                   "Cartesia-Version": self.version}
        self._ws = await connect(f"{self.url}?{query}", additional_headers=headers, max_size=None)
        self._recv_task = asyncio.create_task(self._recv_loop())

    async def _recv_loop(self) -> None:
        try:
            async for raw in self._ws:
                msg = json.loads(raw)
                q = self._queues.get(msg.get("context_id", ""))
                if q is not None:
                    q.put_nowait(msg)
                elif msg.get("type") == "error":
                    log.warning("Cartesia error without context: %s", msg)
        except Exception as exc:
            log.warning("Cartesia receive loop ended: %s", exc)
        finally:
            for q in self._queues.values():
                q.put_nowait({"type": "error", "error": "connection closed"})

    async def _send(self, payload: dict[str, Any]) -> None:
        async with self._lock:
            if self._recv_task is None or self._recv_task.done():
                await self._connect()
            await self._ws.send(json.dumps(payload))

    async def stream(self, text: str, style: Style | None = None) -> AsyncIterator[bytes]:
        ctx = uuid.uuid4().hex
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._queues[ctx] = q
        request: dict[str, Any] = {
            "model_id": self.model,
            "transcript": text,
            "voice": {"mode": "id", "id": self.voice_id},
            "output_format": {"container": "raw", "encoding": "pcm_s16le", "sample_rate": 24000},
            "language": "en",
            "context_id": ctx,
            "continue": False,
        }
        if style and style.generation_config():
            request["generation_config"] = style.generation_config()
        finished = False
        try:
            self.chars += len(text)
            await self._send(request)
            while True:
                try:
                    msg = await asyncio.wait_for(q.get(), timeout=self.timeout_s)
                except asyncio.TimeoutError as exc:
                    raise TTSError(f"no audio from Cartesia within {self.timeout_s}s") from exc
                kind = msg.get("type")
                if kind == "chunk" and msg.get("data"):
                    yield base64.b64decode(msg["data"])
                if kind == "error":
                    finished = True
                    raise TTSError(str(msg.get("error") or msg))
                if kind == "done" or msg.get("done") is True:
                    finished = True
                    return
        finally:
            self._queues.pop(ctx, None)
            if not finished and self._recv_task is not None and not self._recv_task.done():
                try:  # stop generating audio nobody will hear
                    await self._send({"context_id": ctx, "cancel": True})
                except Exception:
                    pass

    async def close(self) -> None:
        if self._recv_task is not None:
            self._recv_task.cancel()
            await asyncio.gather(self._recv_task, return_exceptions=True)
        if self._ws is not None:
            await self._ws.close()


class OpenAITTS:
    """OpenAI speech (gpt-4o-mini-tts), streamed as raw 24 kHz PCM16. An alternative to Cartesia."""

    def __init__(self, *, api_key: str | None = None, model: str | None = None, voice: str | None = None,
                 timeout_s: float = 15.0, client: Any = None) -> None:
        self.model = model or os.getenv("OPENAI_TTS_MODEL", "gpt-4o-mini-tts")
        self.voice = voice or os.getenv("OPENAI_TTS_VOICE", "marin")
        self.timeout_s = timeout_s
        self.chars = 0
        self._api_key = api_key
        self._client = client

    async def start(self) -> None:
        if self._client is None:
            from openai import AsyncOpenAI

            self._client = AsyncOpenAI(api_key=self._api_key or os.getenv("OPENAI_API_KEY"))

    # OpenAI's guidance for gpt-4o-mini-tts: describe a persona (voice, tone, emotion, pacing) rather than labels.
    PERSONA = ("Voice: a relaxed, friendly person who knows markets well, chatting with someone on the phone. "
               "Tone: natural and conversational, like talking to a friend; not a newsreader, never theatrical, "
               "salesy or sing-song. Emotion: easy and steady. A reply may arrive in a few pieces, so keep the "
               "same voice, pitch and energy from piece to piece. "
               "Pacing: natural and flowing, short pauses only between sentences. "
               "Pronunciation: say figures, percentages and dates clearly.")
    _EMOTION_NOTES = {"calm": "Keep this line even and matter-of-fact."}  # "content"/"neutral": the persona already
    # The reply's style, predicted once per turn by the model that wrote it (ParalinGPT-style serialization).
    # Same note on every line of the reply, so the feeling holds across separately synthesized sentences.
    FEELING_NOTES = {
        "warm": "Emotion for this reply: warm and friendly, a gentle smile in the voice.",
        "upbeat": "Emotion for this reply: quietly upbeat and positive, a little brighter, still composed.",
        "reassuring": "Emotion for this reply: reassuring and patient; softer and unhurried, steady and kind.",
        "serious": "Emotion for this reply: serious and measured; a little lower and slower, no smile.",
        "apologetic": "Emotion for this reply: sincerely, gently apologetic; not dramatic.",
    }

    @classmethod
    def instructions(cls, style: Style | None) -> str:
        parts = [cls.PERSONA]
        if style and style.speed is not None:
            parts.append("Pace: a touch quicker." if style.speed > 1.05 else
                         "Pace: a touch slower." if style.speed < 0.95 else "")
        if style and style.feeling and style.intensity is not None:
            # PRISM vocalizer: the checked emotion and intensity, refined by the caller's state.
            from backend.core.prism import Delivery, describe_delivery

            parts.append(describe_delivery(Delivery(style.feeling, style.intensity, style.speed or 1.0,
                                                    style.patient, "")))
        elif style and style.feeling:
            # The predicted reply style already accounts for how the caller sounded; one note, no mixed signals.
            parts.append(cls.FEELING_NOTES.get(style.feeling, ""))
        else:
            if style and style.emotion:
                parts.append(cls._EMOTION_NOTES.get(style.emotion, ""))
            if style and style.tone:
                parts.append(f"Adjust gently for the caller: {style.tone}.")
        return " ".join(p for p in parts if p)

    async def stream(self, text: str, style: Style | None = None) -> AsyncIterator[bytes]:
        if self._client is None:
            await self.start()
        self.chars += len(text)
        carry = b""
        try:
            async with self._client.audio.speech.with_streaming_response.create(
                    model=self.model, voice=self.voice, input=text, response_format="pcm",
                    instructions=self.instructions(style), timeout=self.timeout_s) as resp:
                async for chunk in resp.iter_bytes():
                    data = carry + chunk
                    cut = len(data) - len(data) % 2  # keep PCM16 samples whole across chunks
                    carry = data[cut:]
                    if cut:
                        yield data[:cut]
        except Exception as exc:  # cancellation is a BaseException and passes through
            raise TTSError(f"OpenAI TTS failed: {exc}") from exc

    async def close(self) -> None:
        if self._client is not None and hasattr(self._client, "close"):
            await self._client.close()
