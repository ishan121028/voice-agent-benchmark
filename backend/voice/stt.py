"""Speech-to-text streams.

The cascade owns turn-taking locally, so STT runs with server turn detection off: the agent sends audio
for the current user segment and explicitly commits when it wants a transcript.
"""

from __future__ import annotations

import asyncio
import base64
import collections
import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

from .audio import duration_ms, ms_to_bytes
from .clock import Clock

log = logging.getLogger(__name__)

MIN_COMMIT_MS = 100  # OpenAI rejects commits with less than 100 ms of audio


class STTStream(Protocol):
    audio_seconds: float

    async def start(self) -> None: ...
    def send(self, frame: bytes, t_ms: float) -> None: ...
    async def commit(self) -> str: ...
    def clear(self) -> None: ...
    async def close(self) -> None: ...


@dataclass(frozen=True)
class TimedText:
    start_ms: float
    end_ms: float
    text: str


@dataclass
class ScriptOracle:
    """Ground-truth transcript of what was audible in the mic, keyed by session time."""

    spans: list[TimedText] = field(default_factory=list)

    def text_for(self, t0: float, t1: float) -> str:
        # A span belongs to the window containing its midpoint, so no words are counted twice.
        picked = [s.text for s in sorted(self.spans, key=lambda s: s.start_ms)
                  if t0 <= (s.start_ms + s.end_ms) / 2 < t1]
        return " ".join(picked)


class FakeSTT:
    """Scripted STT: returns the oracle transcript for the committed audio window after a fixed latency."""

    def __init__(self, oracle: ScriptOracle, clock: Clock, *, latency_ms: float = 250.0) -> None:
        self.oracle, self.clock, self.latency_ms = oracle, clock, latency_ms
        self.audio_seconds = 0.0
        self._win: tuple[float, float] | None = None
        self.commits: list[tuple[float, float, str]] = []

    async def start(self) -> None:
        pass

    def send(self, frame: bytes, t_ms: float) -> None:
        self.audio_seconds += duration_ms(frame) / 1000
        end = t_ms + duration_ms(frame)
        self._win = (t_ms, end) if self._win is None else (self._win[0], end)

    async def commit(self) -> str:
        win, self._win = self._win, None
        if win is None or win[1] - win[0] < MIN_COMMIT_MS:
            return ""
        await self.clock.sleep_ms(self.latency_ms)
        text = self.oracle.text_for(*win)
        self.commits.append((win[0], win[1], text))
        return text

    def clear(self) -> None:
        self._win = None

    async def close(self) -> None:
        pass


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def echoes_prompt(text: str, prompt: str | None) -> bool:
    """On noise, a prompted transcriber recites its prompt ("Nvidia, AMD, Palantir..."): a run of 2+ prompt words."""
    words = _words(text)
    return bool(prompt) and len(words) >= 2 and " ".join(words) in " ".join(_words(prompt or ""))


class OpenAIRealtimeSTT:
    """OpenAI Realtime transcription session (`intent=transcription`) with manual commits."""

    def __init__(
        self,
        *,
        model: str | None = None,
        api_key: str | None = None,
        url: str = "wss://api.openai.com/v1/realtime?intent=transcription",
        language: str = "en",
        prompt: str | None = None,
        commit_timeout_s: float = 8.0,
    ) -> None:
        self.model = model or os.getenv("OPENAI_STT_MODEL", "gpt-live-transcribe")
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.url, self.language, self.commit_timeout_s = url, language, commit_timeout_s
        self.prompt = prompt
        self.audio_seconds = 0.0
        self.errors: list[dict[str, Any]] = []
        self._ws: Any = None
        self._queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        self._awaiting_commit: collections.deque[asyncio.Future[str]] = collections.deque()
        self._by_item: dict[str, asyncio.Future[str]] = {}
        self._done_items: dict[str, str] = {}
        self._uncommitted_bytes = 0
        self._tasks: list[asyncio.Task] = []

    async def start(self) -> None:
        from websockets.asyncio.client import connect

        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is not set")
        self._ws = await connect(self.url, additional_headers={"Authorization": f"Bearer {self.api_key}"},
                                 max_size=None)
        await self._ws.send(json.dumps({"type": "session.update", "session": {
            "type": "transcription",
            "audio": {"input": {
                "format": {"type": "audio/pcm", "rate": 24000},
                "transcription": {"model": self.model, "language": self.language,
                                  **({"prompt": self.prompt} if self.prompt else {})},
                "turn_detection": None,
                "noise_reduction": {"type": "near_field"},
            }},
        }}))
        await self._await_session_updated()
        self._tasks = [asyncio.create_task(self._send_loop()), asyncio.create_task(self._recv_loop())]

    async def _await_session_updated(self) -> None:
        async def wait() -> None:
            async for raw in self._ws:
                ev = json.loads(raw)
                if ev.get("type") == "session.updated":
                    return
                if ev.get("type") == "error":
                    raise RuntimeError(f"STT session.update rejected: {ev.get('error')}")
            raise RuntimeError("STT socket closed before session.updated")

        await asyncio.wait_for(wait(), timeout=15)

    def send(self, frame: bytes, t_ms: float) -> None:
        self._uncommitted_bytes += len(frame)
        self.audio_seconds += duration_ms(frame) / 1000
        self._queue.put_nowait(("audio", frame))

    async def commit(self) -> str:
        if self._uncommitted_bytes < ms_to_bytes(MIN_COMMIT_MS):
            self.clear()
            return ""
        self._uncommitted_bytes = 0
        fut: asyncio.Future[str] = asyncio.get_running_loop().create_future()
        self._queue.put_nowait(("commit", fut))
        try:
            text = (await asyncio.wait_for(asyncio.shield(fut), timeout=self.commit_timeout_s)).strip()
        except asyncio.TimeoutError:
            log.warning("STT commit timed out")
            return ""
        return "" if echoes_prompt(text, self.prompt) else text

    def clear(self) -> None:
        self._uncommitted_bytes = 0
        self._queue.put_nowait(("clear", None))

    async def _send_loop(self) -> None:
        pending = bytearray()
        while True:
            kind, payload = await self._queue.get()
            if kind == "audio":
                pending += payload
                if len(pending) < ms_to_bytes(100) and not self._queue.empty():
                    continue  # coalesce bursts; flush immediately when the queue is idle
                await self._append(pending)
                pending = bytearray()
            elif kind == "commit":
                await self._append(pending)
                pending = bytearray()
                self._awaiting_commit.append(payload)
                await self._ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
            elif kind == "clear":
                pending = bytearray()
                await self._ws.send(json.dumps({"type": "input_audio_buffer.clear"}))

    async def _append(self, pcm: bytes | bytearray) -> None:
        if pcm:
            await self._ws.send(json.dumps({"type": "input_audio_buffer.append",
                                            "audio": base64.b64encode(bytes(pcm)).decode()}))

    def _resolve(self, fut: asyncio.Future[str] | None, text: str) -> None:
        if fut is not None and not fut.done():
            fut.set_result(text)

    async def _recv_loop(self) -> None:
        try:
            async for raw in self._ws:
                self._handle(json.loads(raw))
        except Exception as exc:  # connection drop: unblock everyone waiting
            log.warning("STT receive loop ended: %s", exc)
        finally:
            for fut in [*self._awaiting_commit, *self._by_item.values()]:
                self._resolve(fut, "")

    def _handle(self, ev: dict[str, Any]) -> None:
        kind = ev.get("type", "")
        if kind == "input_audio_buffer.committed":
            item = ev.get("item_id", "")
            fut = self._awaiting_commit.popleft() if self._awaiting_commit else None
            if item in self._done_items:
                self._resolve(fut, self._done_items.pop(item))
            elif fut is not None:
                self._by_item[item] = fut
        elif kind == "conversation.item.input_audio_transcription.completed":
            item = ev.get("item_id", "")
            fut = self._by_item.pop(item, None)
            if fut is None:
                self._done_items[item] = ev.get("transcript", "")
            else:
                self._resolve(fut, ev.get("transcript", ""))
        elif kind == "conversation.item.input_audio_transcription.failed":
            self._resolve(self._by_item.pop(ev.get("item_id", ""), None), "")
        elif kind == "error":
            self.errors.append(ev.get("error", {}))
            log.warning("STT error: %s", ev.get("error"))
            err = ev.get("error") or {}
            if "commit" in str(err.get("code", "")) + str(err.get("message", "")) and self._awaiting_commit:
                self._resolve(self._awaiting_commit.popleft(), "")

    async def close(self) -> None:
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        if self._ws is not None:
            await self._ws.close()
