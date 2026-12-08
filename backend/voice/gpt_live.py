"""GPT-Live arm: native speech-to-speech turn-taking, with research delegated to the shared ResearchService.

GPT-Live owns listening, endpointing, barge-in and voice. When it decides research is needed it emits
`session.delegation.created`; we run the same grounded workflow as the cascade arms and hand the spoken
answer back with `session.commentary.append`, so every arm says the same facts and only the voice layer differs.
"""

from __future__ import annotations

import asyncio
import base64
import collections
import json
import logging
import os
import re
import uuid
from collections.abc import AsyncIterator
from typing import Any, Callable, Protocol

from backend.core.evidence import Evidence
from backend.core.llm import SYSTEM_PROMPT, ToolCall
from backend.core.policy import Rejection, validate_tool_call
from backend.core.service import ResearchService
from backend.core.tools import EvidenceListResult, FetchEvidenceResult, ResolveCompanyResult
from backend.core.trace import tool_calls
from backend.core.turns import classify_utterance

from .audio import FRAME_BYTES, FRAME_MS, SILENCE_FRAME, duration_ms, ms_to_bytes, speech_like, split_frames
from .cascade import AgentEvent
from .clock import Clock
from .playback import TextEvent
from .prosody import split_sentences
from .stt import ScriptOracle
from .vad import EnergyVAD, SpeechTracker

log = logging.getLogger(__name__)

INSTRUCTIONS = """You are a voice research assistant for US-listed public companies.
For ANY request about a company, a correction ("no, I meant ..."), or an answer to your clarifying question,
delegate to the research system. While waiting, you may say one very short acknowledgement.
When research commentary arrives, speak it faithfully: keep every company name, figure, date and caveat exactly.
Never give investment advice or price targets. Do not invent numbers.
Ignore brief listener acknowledgements such as "mm-hmm" or "right" and keep talking."""

TOOLS_INSTRUCTIONS = """You are the user's personal stock assistant: research on US-listed companies from SEC filings and
daily prices, plus their paper-trading account (pretend money).
Delegate every request about a company, prices, the user's portfolio, orders, watchlist or alerts, every correction,
and every yes or no reply to a question you asked (such as "Shall I place it?"). While waiting, you may say one very
short acknowledgement; for orders say something like "Let me set that up", never that you are placing or have
placed it. Speak the backend's result faithfully: keep every company name, figure and date exactly, and when it
ends with a question such as "Shall I place it?", ask that question word for word and wait for the answer.
Listen to how the caller sounds and let your voice fit it: calm and steady if they sound worried or frustrated,
warmer if they are excited, never chirpy about losses. Acknowledge strong feelings in a few words, then help.
Never give investment advice. Do not invent numbers. Ignore brief listener acknowledgements such as "mm-hmm"."""


def backend_instructions() -> str:
    """The cascade's system prompt, adapted for a backend whose text GPT-Live paraphrases aloud."""
    text = SYSTEM_PROMPT
    start = text.index("- On your first tool call of a turn")
    text = text[:start] + text[text.index("- When the user names a company"):]
    start = text.index("- Every sentence that contains a figure")
    end = text.index("- Only state figures")
    text = (text[:start] + "- Never include evidence IDs or square brackets; the reply is spoken.\n" + text[end:])
    return text.replace("with citations and ask", "and ask")


def tools_session_config(tools: list[dict[str, Any]], *, model: str | None = None,
                         backend_model: str | None = None, voice: str | None = None,
                         instructions: str = TOOLS_INSTRUCTIONS) -> dict[str, Any]:
    """GPT-Live with Responses delegation: its own backend model chooses the tools; this app runs them."""
    config = session_config(model=model, voice=voice, instructions=instructions)
    config["delegation"] = {"type": "responses", "responses": {
        "model": backend_model or os.getenv("GPT_LIVE_BACKEND_MODEL") or os.getenv("OPENAI_LLM_MODEL", "gpt-4.1-mini"),
        "instructions": backend_instructions(),
        "tools": [{"type": "function", "name": t["function"]["name"], "description": t["function"]["description"],
                   "parameters": t["function"]["parameters"]} for t in tools],
        "tool_choice": "auto", "parallel_tool_calls": True}}
    return config


APPEND_MAX_CHARS = 1200  # appends are capped at 500 tokens; stay well under with sentence-aligned chunks
CLOSE_TIMEOUT_S = 10.0  # wait this long for session.closed (it carries the final billed usage)


def commentary_chunks(text: str, max_chars: int = APPEND_MAX_CHARS) -> list[str]:
    chunks: list[str] = []
    for sentence in split_sentences(text) or [text]:
        while len(sentence) > max_chars:  # pathological sentence: hard split on a word boundary
            cut = sentence.rfind(" ", 0, max_chars)
            cut = cut if cut > 0 else max_chars
            chunks.append(sentence[:cut].strip())
            sentence = sentence[cut:].strip()
        if chunks and len(chunks[-1]) + 1 + len(sentence) <= max_chars:
            chunks[-1] = f"{chunks[-1]} {sentence}"
        elif sentence:
            chunks.append(sentence)
    return chunks


def session_config(*, model: str | None = None, voice: str | None = None,
                   instructions: str = INSTRUCTIONS) -> dict[str, Any]:
    return {
        "model": model or os.getenv("GPT_LIVE_MODEL", "gpt-live-1.1"),
        "instructions": instructions,
        "audio": {"format": {"type": "audio/pcm", "rate": 24000},
                  "output": {"voice": voice or os.getenv("GPT_LIVE_VOICE", "marin")}},
        "delegation": {"type": "client", "acknowledgement_delay_ms": 0},
    }


class LiveConnection(Protocol):
    async def start(self, session: dict[str, Any]) -> None: ...
    async def send(self, event: dict[str, Any]) -> None: ...
    def events(self) -> AsyncIterator[dict[str, Any]]: ...
    async def close(self) -> None: ...


class WebSocketLiveConnection:
    def __init__(self, *, url: str = "wss://api.openai.com/v1/live/sessions", api_key: str | None = None,
                 timeout_s: float = 15.0) -> None:
        self.url, self.timeout_s = url, timeout_s
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self._ws: Any = None
        self._early: list[dict[str, Any]] = []
        self._close_sent = False

    async def start(self, session: dict[str, Any]) -> None:
        from websockets.asyncio.client import connect

        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is not set")
        self._ws = await connect(self.url, additional_headers={"Authorization": f"Bearer {self.api_key}"},
                                 max_size=None)
        await self.send({"type": "session.start", "session": session})

        async def wait() -> None:
            async for raw in self._ws:
                ev = json.loads(raw)
                if ev.get("type") == "session.started":
                    return
                if ev.get("type") == "error":
                    raise RuntimeError(f"GPT-Live session.start rejected: {ev.get('error')}")
                self._early.append(ev)
            raise RuntimeError("GPT-Live socket closed before session.started")

        await asyncio.wait_for(wait(), timeout=self.timeout_s)

    async def send(self, event: dict[str, Any]) -> None:
        if event.get("type") == "session.close":
            if self._close_sent:
                return
            self._close_sent = True
        await self._ws.send(json.dumps(event))

    async def events(self) -> AsyncIterator[dict[str, Any]]:
        for ev in self._early:
            yield ev
        self._early = []
        async for raw in self._ws:
            yield json.loads(raw)

    async def close(self) -> None:
        """Release the socket. Callers wanting final usage should send session.close and await session.closed first."""
        if self._ws is not None:
            try:
                await self.send({"type": "session.close"})
            except Exception:
                pass
            await self._ws.close()


class GPTLiveAgent:
    name = "gpt_live"

    def __init__(self, conn: LiveConnection, *, service_factory: Callable[..., ResearchService], clock: Clock,
                 session_id: str = "voice", transcript_wait_ms: float = 300.0,
                 session: dict[str, Any] | None = None) -> None:
        self.conn, self.clock, self.session_id = conn, clock, session_id
        self.service = service_factory(lambda _k, _p: None)  # GPT-Live speaks its own acknowledgement
        self.transcript_wait_ms = transcript_wait_ms
        self.session = session or session_config()
        self.events: list[AgentEvent] = []
        self.errors: list[str] = []
        self.usage_seconds = 0.0
        self.input_audio_seconds = 0.0
        self.closed_reason: str | None = None
        self._text_log: list[TextEvent] = []
        self._out = bytearray()
        self.max_buffer_ms = 0.0  # large values mean audio arrives faster than real time (stale audio on barge-in)
        self._in: asyncio.Queue[bytes] = asyncio.Queue()
        self._input_text: list[str] = []
        self._consumed = 0
        self._tasks: set[asyncio.Task] = set()
        self._busy_tasks: set[asyncio.Task] = set()
        self._recv_task: asyncio.Task | None = None

    async def start(self) -> None:
        await self.conn.start(self.session)
        self._spawn(self._send_loop(), "send_loop")
        self._recv_task = self._spawn(self._recv_loop(), "recv_loop")

    async def stop(self, close_timeout_s: float = CLOSE_TIMEOUT_S) -> None:
        """Graceful close: send session.close and keep reading until session.closed reports final usage."""
        if self._recv_task is not None and not self._recv_task.done():
            try:
                await self.conn.send({"type": "session.close"})
                await asyncio.wait({self._recv_task}, timeout=close_timeout_s)
            except Exception as exc:
                self.errors.append(f"close: {exc!r}")
        await self.conn.close()
        for t in list(self._tasks):
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)

    @property
    def text_log(self) -> list[TextEvent]:
        return self._text_log

    def stats(self) -> dict[str, Any]:
        llm: dict[str, int] = collections.Counter()
        for ev in self.service.tracer.events:
            if ev["type"] == "llm_call":
                for k, v in (ev.get("usage") or {}).items():
                    if isinstance(v, int):
                        llm[k] += v
        return {
            "live_usage_seconds": round(self.usage_seconds, 2),
            "live_input_seconds": round(self.input_audio_seconds, 2),
            "live_max_buffer_ms": round(self.max_buffer_ms),
            "llm_usage": dict(llm),
            "closed_reason": self.closed_reason,
            "live_usage_confirmed": self.closed_reason is not None,
            "tool_calls": self._tool_calls(),
            "errors": list(self.errors),
            "events": [{"t_ms": e.t_ms, "kind": e.kind, **e.data} for e in self.events],
        }

    def _tool_calls(self) -> list[dict[str, Any]]:
        return tool_calls(self.service.tracer.events)

    @property
    def busy(self) -> bool:
        """True while a reply is being prepared, even if nothing is audible yet."""
        return bool(self._busy_tasks)

    def _spawn(self, coro: Any, label: str) -> asyncio.Task:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        if label in ("delegate",):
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
        self.events.append(AgentEvent(round(self.clock.now_ms(), 1), kind, data))

    # ------------------------------------------------------------------ audio I/O
    def push_input(self, frame: bytes, t_ms: float) -> None:
        self.input_audio_seconds += duration_ms(frame) / 1000
        self._in.put_nowait(frame)

    def read_output(self, t_ms: float) -> bytes:
        if len(self._out) >= FRAME_BYTES:
            frame = bytes(self._out[:FRAME_BYTES])
            del self._out[:FRAME_BYTES]
            return frame
        return SILENCE_FRAME  # keep a partial tail until the next delta completes the frame

    async def _send_loop(self) -> None:
        while True:
            chunk = bytearray(await self._in.get())
            while not self._in.empty() and len(chunk) < ms_to_bytes(100):
                chunk += self._in.get_nowait()
            await self.conn.send({"type": "session.input_audio.append",
                                  "audio": base64.b64encode(bytes(chunk)).decode()})

    async def _recv_loop(self) -> None:
        async for ev in self.conn.events():
            kind = ev.get("type", "")
            if kind == "session.output_audio.delta":
                self._out += base64.b64decode(ev.get("delta", ""))
                self.max_buffer_ms = max(self.max_buffer_ms, len(self._out) / ms_to_bytes(1))
            elif kind == "session.output_transcript.delta":
                # Stamp text with when its audio will actually be heard (after what is already buffered).
                heard_at = self.clock.now_ms() + len(self._out) / ms_to_bytes(1)
                self._text_log.append(TextEvent(round(heard_at, 1), ev.get("delta", ""), "live"))
            elif kind == "session.input_transcript.delta":
                self._input_text.append(ev.get("delta", ""))
            elif self._on_other(ev):
                pass
            elif kind == "session.delegation.created":
                deleg = ev.get("delegation") or {}
                self._event("delegation", id=deleg.get("id"), target=deleg.get("target"))
                self._spawn(self._delegate(deleg.get("id", "")), "delegate")
            elif kind == "session.usage.updated":
                self.usage_seconds = float((ev.get("usage") or {}).get("seconds", self.usage_seconds))
            elif kind == "session.closed":
                self.closed_reason = ev.get("reason") or "closed"
                usage = ev.get("usage") or {}
                self.usage_seconds = float(usage.get("seconds", self.usage_seconds))
                self._event("closed", reason=self.closed_reason)
                return
            elif kind == "error":
                self.errors.append(json.dumps(ev.get("error", ev))[:500])
                self._event("error", error=ev.get("error"))

    def _on_other(self, ev: dict[str, Any]) -> bool:
        """Subclass hook for events this arm does not handle; True means consumed."""
        return False

    def _take_input_text(self) -> str:
        text = "".join(self._input_text[self._consumed:]).strip()
        self._consumed = len(self._input_text)
        return text

    async def _delegate(self, delegation_id: str) -> None:
        await self.clock.sleep_ms(self.transcript_wait_ms)  # input transcript can trail the delegation event
        text = self._take_input_text()
        self._event("delegation_task", id=delegation_id, text=text)
        if not text:
            await self.conn.send({"type": "session.thinking.append", "event_id": _event_id("thinking"),
                                  "delegation_id": delegation_id,
                                  "content": "The request was not captured. Ask the user to repeat it briefly."})
            return
        resp = await self.service.handle_utterance(self.session_id, text)
        if resp is None:
            await self.conn.send({"type": "session.thinking.append", "event_id": _event_id("thinking"),
                                  "delegation_id": delegation_id,
                                  "content": "No new research needed; continue the conversation."})
            self._event("delegation_noop", id=delegation_id)
            return
        spoken = resp.get("spoken_text") or resp.get("text", "")
        self._event("response", status=resp.get("status"), revision=resp.get("revision"), text=spoken)
        for chunk in commentary_chunks(spoken):
            await self.conn.send({"type": "session.commentary.append", "event_id": _event_id("commentary"),
                                  "delegation_id": delegation_id,
                                  "content": chunk})  # spoken as-is; a wrapper instruction was read aloud live


class ToolRunner:
    """Validates and runs one backend's tool calls with the cascade's policy (resolve first, budget per turn,
    argument schemas, known evidence IDs). The paper account's own confirmation rules apply unchanged."""

    def __init__(self, service: ResearchService) -> None:
        self.service, self.tools = service, service.tools
        self.resolved: dict[str, dict[str, Any]] = {}
        self.evidence: dict[str, Evidence] = {}
        self.count = 0

    def begin_turn(self, text: str) -> None:
        self.count = 0
        if self.service.account is not None:
            self.service.account.begin_turn(text)

    async def run(self, call: ToolCall) -> tuple[dict[str, Any], dict[str, Any]]:
        """Returns (result for the model, trace record)."""
        checked = validate_tool_call(call, self.tools, resolved_tickers=set(self.resolved),
                                     tool_calls_this_turn=self.count, known_evidence=self.evidence)
        self.count += 1
        if isinstance(checked, Rejection):
            return ({"error": checked.code, "message": checked.message},
                    {"tool": call.name, "arguments": call.arguments, "validation": checked.code})
        try:
            result = await self.tools[call.name].run(checked, dict(self.evidence))
        except Exception as exc:
            return ({"error": "retrieval_failed", "message": str(exc)[:200]},
                    {"tool": call.name, "arguments": checked.model_dump(mode="json"), "validation": "failed"})
        if isinstance(result, ResolveCompanyResult) and result.status == "resolved":
            company = result.candidates[0].model_dump()
            self.resolved[company["ticker"]] = company
        elif isinstance(result, EvidenceListResult | FetchEvidenceResult):
            self.evidence.update({e.id: e for e in result.evidence})
        return (result.model_dump(mode="json"),
                {"tool": call.name, "arguments": checked.model_dump(mode="json"), "validation": "ok",
                 "status": getattr(result, "status", None)})


class GPTLiveToolsAgent(GPTLiveAgent):
    """GPT-Live choosing and calling the same tools natively through Responses delegation.

    Unlike the plain GPT-Live arm, nothing passes through the cascade's language model or grounding check: the
    comparison isolates how well each architecture picks tools and arguments, and how it sounds doing it."""

    name = "gpt_live_tools"

    def __init__(self, conn: LiveConnection, *, service_factory: Callable[..., ResearchService], clock: Clock,
                 session_id: str = "voice", transcript_wait_ms: float = 300.0,
                 session: dict[str, Any] | None = None) -> None:
        super().__init__(conn, service_factory=service_factory, clock=clock, session_id=session_id,
                         transcript_wait_ms=transcript_wait_ms, session=session)
        self.runner = ToolRunner(self.service)
        if session is None:
            self.session = tools_session_config([t.openai_schema() for t in self.service.tools.values()])
        self._turn_ready: dict[str, asyncio.Task] = {}
        self._pending: dict[str, list[asyncio.Task]] = collections.defaultdict(list)
        self._open: set[str] = set()  # delegations whose backend hasn't given its final answer yet

    @property
    def busy(self) -> bool:
        return super().busy or bool(self._open)

    def _tool_calls(self) -> list[dict[str, Any]]:
        return tool_calls([{"type": e.kind, **e.data} for e in self.events])

    async def _begin(self, delegation_id: str) -> None:
        await self.clock.sleep_ms(self.transcript_wait_ms)
        text = self._take_input_text()
        self.runner.begin_turn(text)
        self._event("delegation_task", id=delegation_id, text=text)

    async def _call(self, delegation_id: str, item: dict[str, Any]) -> None:
        ready = self._turn_ready.get(delegation_id)
        if ready is not None:
            await asyncio.shield(ready)
        call = ToolCall(id=item.get("call_id", ""), name=item.get("name", ""), arguments=item.get("arguments", "{}"))
        output, record = await self.runner.run(call)
        self._event("tool_proposal", delegation_id=delegation_id, **record)
        await self.conn.send({"type": "response.item.create", "event_id": _event_id("tool"),
                              "item": {"type": "function_call_output", "call_id": call.id,
                                       "output": json.dumps(output)[:20000]}})

    async def _continue(self, delegation_id: str) -> None:
        calls = self._pending.pop(delegation_id, [])
        if calls:
            await asyncio.gather(*calls, return_exceptions=True)
            await self.conn.send({"type": "response.create", "event_id": _event_id("continue")})
        else:
            self._open.discard(delegation_id)

    def _on_other(self, ev: dict[str, Any]) -> bool:
        kind = ev.get("type", "")
        if kind == "session.delegation.created":
            deleg = ev.get("delegation") or {}
            did = deleg.get("id", "")
            self._event("delegation", id=did, target=deleg.get("target"))
            self._open = {did}  # a new turn supersedes any unfinished one
            self._turn_ready[did] = self._spawn(self._begin(did), "delegate")
            return True
        if kind != "response.event":
            return False
        did, inner = ev.get("delegation_id") or "", ev.get("event") or {}
        itype = inner.get("type", "")
        if itype == "response.output_item.done" and (inner.get("item") or {}).get("type") == "function_call":
            self._pending[did].append(self._spawn(self._call(did, inner["item"]), "delegate"))
        elif itype in ("response.completed", "response.done", "response.incomplete"):
            self._spawn(self._continue(did), "delegate")
        elif itype == "response.output_text.done":
            self._event("response", text=inner.get("text", ""))
        elif itype in ("response.failed", "error"):
            self._open.discard(did)
            self.errors.append(json.dumps(inner)[:500])
        return True


def _event_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


class FakeLiveConnection:
    """Offline stand-in for the GPT-Live server, so the arm's plumbing can be tested without credits.

    It endpoints on 500 ms of silence, transcribes from the scenario oracle, delegates substantive turns,
    speaks a short acknowledgement and then the commentary at real-time pace, and yields to user speech
    longer than 400 ms. Its numbers describe this simulator only, never GPT-Live itself.
    """

    def __init__(self, oracle: ScriptOracle, clock: Clock, *, end_silence_ms: int = 500, barge_ms: int = 400,
                 ack_text: str = "Sure, one moment.", reply_latency_ms: float = 300.0) -> None:
        self.oracle, self.clock = oracle, clock
        self.end_silence_ms, self.barge_ms = end_silence_ms, barge_ms
        self.ack_text, self.reply_latency_ms = ack_text, reply_latency_ms
        self.sent: list[dict[str, Any]] = []
        self._q: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        self._vad = EnergyVAD(-40.0, echo_guard_db=10.0)
        self._tracker = SpeechTracker()
        self._t = 0.0
        self._turn_start = 0.0
        self._speaking: asyncio.Task | None = None
        self._n = 0
        self._input_s = 0.0

    async def start(self, session: dict[str, Any]) -> None:
        self.session = session
        deleg = session.get("delegation") or {}
        self._backend: dict[str, Any] | None = deleg.get("responses") if deleg.get("type") == "responses" else None
        self._messages: list[dict[str, Any]] = []
        self._outputs: dict[str, str] = {}
        self._resume = asyncio.Event()
        self._last_said = ""

    def _emit(self, ev: dict[str, Any]) -> None:
        self._q.put_nowait(ev)

    async def send(self, event: dict[str, Any]) -> None:
        self.sent.append({k: v for k, v in event.items() if k != "audio"})
        kind = event.get("type")
        if kind == "session.input_audio.append":
            self._on_audio(base64.b64decode(event["audio"]))
        elif kind == "session.commentary.append":
            self._say(str(event.get("content", "")), delay_ms=self.reply_latency_ms)
        elif kind == "response.item.create":
            item = event.get("item") or {}
            self._outputs[item.get("call_id", "")] = item.get("output", "")
        elif kind == "response.create":
            self._resume.set()
        elif kind == "session.close":
            self._emit({"type": "session.closed", "reason": "client_closed", "usage": {"seconds": self._input_s}})
            self._q.put_nowait(None)

    def _on_audio(self, pcm: bytes) -> None:
        for frame in split_frames(pcm):
            self._t += FRAME_MS
            self._input_s += FRAME_MS / 1000
            playing = self._speaking is not None and not self._speaking.done()
            # The simulator knows its own output level (-20 dBFS), standing in for server-side echo handling.
            voiced = self._vad.is_speech(frame, -20.0 if playing else None)
            tr = self._tracker
            if not tr.in_speech:
                if tr.update(voiced):
                    self._turn_start = self._t - tr.speech_ms
                continue
            tr.update(voiced)
            if playing and tr.speech_ms >= self.barge_ms:
                self._speaking.cancel()  # type: ignore[union-attr]
            if tr.silence_ms >= self.end_silence_ms:
                text = self.oracle.text_for(self._turn_start - 100, self._t)
                tr.reset()
                if text:
                    self._emit({"type": "session.input_transcript.delta", "delta": text + " ",
                                "start_ms": int(self._turn_start), "end_ms": int(self._t)})
                asked = self._last_said.rstrip().endswith("?")
                if classify_utterance(text, awaiting_answer=asked and self._backend is not None) == "substantive":
                    self._n += 1
                    target = "responses" if self._backend is not None else "client"
                    self._emit({"type": "session.delegation.created",
                                "delegation": {"id": f"del_{self._n}", "target": target, "offset_ms": int(self._t)}})
                    self._say(self.ack_text)
                    if self._backend is not None:
                        asyncio.ensure_future(self._run_backend(f"del_{self._n}", text))
        self._emit({"type": "session.usage.updated", "usage": {"seconds": round(self._input_s, 2)}})

    async def _run_backend(self, did: str, text: str) -> None:
        """Stand-in for the Responses backend: the offline rule-based model picks tools from the session's list."""
        from backend.core.llm import RuleBasedLLM

        llm = RuleBasedLLM()
        tools = [{"type": "function", "function": {"name": t["name"]}} for t in self._backend.get("tools", [])]
        self._messages.append({"role": "user", "content": text})

        def wrap(inner: dict[str, Any]) -> None:
            self._emit({"type": "response.event", "delegation_id": did, "event": inner})

        for _ in range(8):
            await self.clock.sleep_ms(self.reply_latency_ms)
            resp = await llm.complete(self._messages, tools)
            wrap({"type": "response.created"})
            if not resp.tool_calls:
                answer = re.sub(r"\s*\[[^\]]+\]", "", resp.content or "")
                self._messages.append({"role": "assistant", "content": resp.content or ""})
                wrap({"type": "response.output_text.done", "text": answer})
                wrap({"type": "response.completed"})
                self._last_said = answer
                self._say(answer)
                return
            self._messages.append({"role": "assistant", "content": None, "tool_calls": [
                {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
                for c in resp.tool_calls]})
            self._resume.clear()
            for c in resp.tool_calls:
                wrap({"type": "response.output_item.done", "item": {"type": "function_call", "call_id": c.id,
                                                                    "name": c.name, "arguments": c.arguments}})
            wrap({"type": "response.completed"})
            while not (self._resume.is_set() and all(c.id in self._outputs for c in resp.tool_calls)):
                await self.clock.sleep_ms(20)
            for c in resp.tool_calls:
                self._messages.append({"role": "tool", "tool_call_id": c.id,
                                       "content": json.dumps({"tool": c.name, **json.loads(self._outputs[c.id])})})

    def _say(self, text: str, *, delay_ms: float = 0.0) -> None:
        prev = self._speaking

        async def run() -> None:
            if prev is not None and not prev.done():
                await asyncio.gather(prev, return_exceptions=True)
            await self.clock.sleep_ms(delay_ms)
            pcm = speech_like(len(text) * 62.0, seed=len(text), level_db=-20.0)
            words = text.split()
            step = ms_to_bytes(100)
            n_chunks = max(1, -(-len(pcm) // step))
            for i in range(n_chunks):
                lo, hi = len(words) * i // n_chunks, len(words) * (i + 1) // n_chunks
                if hi > lo:
                    self._emit({"type": "session.output_transcript.delta", "delta": " ".join(words[lo:hi]) + " "})
                self._emit({"type": "session.output_audio.delta",
                            "delta": base64.b64encode(pcm[i * step:(i + 1) * step]).decode()})
                await self.clock.sleep_ms(100)

        self._speaking = asyncio.ensure_future(run())

    async def events(self) -> AsyncIterator[dict[str, Any]]:
        while True:
            ev = await self._q.get()
            if ev is None:
                return
            yield ev

    async def close(self) -> None:
        if self._speaking is not None:
            self._speaking.cancel()
        if not any(e.get("type") == "session.close" for e in self.sent):
            await self.send({"type": "session.close"})
