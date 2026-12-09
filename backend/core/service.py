"""Session-level entry point shared by every voice front end (and the text CLI)."""

from __future__ import annotations

import asyncio
import itertools
import re
from dataclasses import dataclass, field
from datetime import date
from typing import TYPE_CHECKING, Any, Callable

from langgraph.checkpoint.memory import InMemorySaver

from .jobs import JobManager, StaleJobError
from .llm import ReasoningLLM
from .market import DEFAULT_MARKET, FixtureMarket, MarketProvider
from .memory import UserMemory

if TYPE_CHECKING:
    from .broker import PaperAccount
from .tools import EvidenceProvider, build_tools
from .trace import Tracer
from .turns import classify_utterance
from .workflow import WorkflowDeps, build_workflow


def same_utterance(a: str, b: str) -> bool:
    """Transcripts that differ only in case, punctuation or spacing ask the same thing."""
    norm = lambda t: " ".join(re.findall(r"[a-z0-9$%']+", t.lower()))  # noqa: E731
    return norm(a) == norm(b)


@dataclass
class Speculation:
    """A turn run ahead of the end-of-turn decision on a scratch copy of the session (LiveKit-style
    preemptive generation). Nothing it does touches the real session until `adopt` succeeds."""

    session_id: str
    scratch_id: str
    text: str
    voice_cues: str | None
    opener_spoken: bool
    base_revision: int
    task: asyncio.Task | None = field(default=None, repr=False)

    def matches(self, text: str, voice_cues: str | None, opener_spoken: bool) -> bool:
        return (same_utterance(self.text, text) and self.voice_cues == voice_cues
                and self.opener_spoken == opener_spoken)


class ResearchService:
    def __init__(
        self,
        llm: ReasoningLLM,
        provider: EvidenceProvider,
        *,
        today: date,
        tracer: Tracer | None = None,
        checkpointer: Any = None,
        job_timeout_s: float = 5.0,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
        market: MarketProvider | None = None,
        stream: bool = False,
        memory: UserMemory | None = None,
        paralinguistic: bool = False,
        account: "PaperAccount | None" = None,
    ) -> None:
        if market is None and DEFAULT_MARKET.exists():
            market = FixtureMarket(today=today)
        self.tracer = tracer or Tracer()
        self.jobs = JobManager(self.tracer, timeout_s=job_timeout_s)
        self.account = account
        self.tools = build_tools(provider, market, memory, account)
        self.graph = build_workflow(
            WorkflowDeps(llm=llm, tools=self.tools, jobs=self.jobs, tracer=self.tracer,
                         today=today, on_event=on_event or (lambda _t, _p: None), stream=stream,
                         paralinguistic=paralinguistic, memory_prompt=memory.prompt if memory else None,
                         on_turn_start=account.begin_turn if account else None,
                         order_reply_tool=account.order_reply_tool if account else None,
                         mentions=getattr(provider, "mentions", None)),
            checkpointer=checkpointer or InMemorySaver(),
        )
        self._turns: dict[str, asyncio.Task] = {}
        self._spec_ids = itertools.count(1)
        self._last_response: dict[str, dict[str, Any]] = {}

    def awaiting_answer(self, session_id: str) -> bool:
        """The agent's last reply asked something, so a bare "yes" is an answer, not a backchannel."""
        last = self._last_response.get(session_id)
        return bool(last and (last["status"] == "question" or last.get("spoken_text", "").rstrip().endswith("?")))

    def _config(self, session_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": session_id}}

    async def handle_utterance(self, session_id: str, text: str, *, voice_cues: str | None = None,
                               opener_spoken: bool = False, continues: bool = False) -> dict[str, Any] | None:
        """Handle one finalized user utterance. Returns the response, or None if it was a backchannel
        or the turn was superseded by a newer utterance before it finished. `continues`: `text` repeats the
        previous utterance, which got no reply, plus what the user added; it replaces that one in the history."""
        kind = classify_utterance(text, awaiting_answer=self.awaiting_answer(session_id))
        revision = self.jobs.current_revision(session_id)
        self.tracer.emit("user_utterance", session_id=session_id, revision=revision, text=text, kind=kind)
        if kind != "substantive":
            return None  # never starts or invalidates work

        revision += 1
        self.jobs.advance(session_id, revision, reason="new_user_turn")
        previous = self._turns.get(session_id)
        if previous and not previous.done():
            previous.cancel()
            await asyncio.gather(previous, return_exceptions=True)

        task = asyncio.create_task(self._run_turn(session_id, revision, text, voice_cues, opener_spoken, continues))
        self._turns[session_id] = task
        try:
            return await task
        except asyncio.CancelledError:
            if self.jobs.current_revision(session_id) > revision:
                return None
            raise

    async def _run_turn(self, session_id: str, revision: int, text: str, voice_cues: str | None = None,
                        opener_spoken: bool = False, continues: bool = False) -> dict[str, Any] | None:
        try:
            out = await self.graph.ainvoke(
                {"session_id": session_id, "revision": revision, "user_text": text, "voice_cues": voice_cues,
                 "opener_spoken": opener_spoken, "continues_previous": continues}, self._config(session_id)
            )
        except StaleJobError:
            self.tracer.emit("turn_superseded", session_id=session_id, revision=revision)
            return None
        except asyncio.CancelledError:
            self.tracer.emit("turn_superseded", session_id=session_id, revision=revision)
            raise
        if self.jobs.current_revision(session_id) != revision:
            self.tracer.emit("late_response_suppressed", session_id=session_id, revision=revision)
            return None
        self._last_response[session_id] = out["response"]
        return out["response"]

    # ------------------------------------------------------------------ preemptive generation
    def speculate(self, session_id: str, text: str, *, voice_cues: str | None = None,
                  opener_spoken: bool = False) -> Speculation | None:
        """Start answering `text` before the user's turn is confirmed over. Events it emits carry the scratch
        session id, so the caller can hold them back. Returns None if the text would not start a turn."""
        if classify_utterance(text, awaiting_answer=self.awaiting_answer(session_id)) != "substantive":
            return None
        if self.account is not None and self.account.has_pending():
            return None  # a reply to an order read-back may execute a trade: never run it speculatively
        base = self.jobs.current_revision(session_id)
        spec = Speculation(session_id, f"{session_id}~spec{next(self._spec_ids)}", text, voice_cues,
                           opener_spoken, base)
        spec.task = asyncio.create_task(self._run_speculation(spec))
        self.tracer.emit("speculation_started", session_id=session_id, scratch_id=spec.scratch_id, text=text)
        return spec

    async def _run_speculation(self, spec: Speculation) -> dict[str, Any] | None:
        snapshot = await self.graph.aget_state(self._config(spec.session_id))
        if snapshot.values:
            await self.graph.aupdate_state(self._config(spec.scratch_id), dict(snapshot.values), as_node="respond")
        revision = spec.base_revision + 1
        self.jobs.advance(spec.scratch_id, revision, reason="speculation")
        return await self._run_turn(spec.scratch_id, revision, spec.text, spec.voice_cues, spec.opener_spoken)

    async def adopt(self, spec: Speculation) -> dict[str, Any] | None:
        """Make a finished-or-running speculation the real turn. The caller has checked it still matches.
        Falls back to a normal turn if the session moved on or the speculative run failed."""
        assert spec.task is not None
        if self.jobs.current_revision(spec.session_id) != spec.base_revision:
            await self.discard(spec)
            return await self.handle_utterance(spec.session_id, spec.text, voice_cues=spec.voice_cues,
                                               opener_spoken=spec.opener_spoken)
        revision = spec.base_revision + 1
        self.jobs.advance(spec.session_id, revision, reason="speculation_adopted")
        previous = self._turns.get(spec.session_id)
        if previous and not previous.done():
            previous.cancel()
            await asyncio.gather(previous, return_exceptions=True)
        self._turns[spec.session_id] = spec.task
        try:
            resp = await spec.task
        except asyncio.CancelledError:
            if self.jobs.current_revision(spec.session_id) > revision:
                return None
            raise
        except Exception as exc:  # noqa: BLE001 - a broken speculation must not lose the turn
            self.tracer.emit("speculation_failed", session_id=spec.session_id, error=repr(exc))
            resp = None
        if resp is None:
            if self.jobs.current_revision(spec.session_id) > revision:
                return None
            self.tracer.emit("speculation_fallback", session_id=spec.session_id)
            return await self._fallback_after_spec(spec)
        values = (await self.graph.aget_state(self._config(spec.scratch_id))).values
        await self.graph.aupdate_state(self._config(spec.session_id), {**values, "session_id": spec.session_id},
                                       as_node="respond")
        self._last_response[spec.session_id] = resp
        self._last_response.pop(spec.scratch_id, None)
        self.tracer.emit("speculation_adopted", session_id=spec.session_id, scratch_id=spec.scratch_id,
                         revision=revision)
        return resp

    async def _fallback_after_spec(self, spec: Speculation) -> dict[str, Any] | None:
        revision = self.jobs.current_revision(spec.session_id) + 1
        self.jobs.advance(spec.session_id, revision, reason="speculation_fallback")
        task = asyncio.create_task(self._run_turn(spec.session_id, revision, spec.text, spec.voice_cues,
                                                  spec.opener_spoken))
        self._turns[spec.session_id] = task
        return await task

    async def discard(self, spec: Speculation) -> None:
        if spec.task is not None and not spec.task.done():
            spec.task.cancel()
            await asyncio.gather(spec.task, return_exceptions=True)
        self._last_response.pop(spec.scratch_id, None)
        self.tracer.emit("speculation_discarded", session_id=spec.session_id, scratch_id=spec.scratch_id)

    async def record_playback(self, session_id: str, revision: int, played_text: str) -> None:
        """Replace an assistant reply in history with the words actually heard before an interruption."""
        snapshot = await self.graph.aget_state(self._config(session_id))
        history = list(snapshot.values.get("history", []))
        for i in range(len(history) - 1, -1, -1):
            msg = history[i]
            if msg["role"] == "assistant" and msg.get("revision") == revision:
                if played_text.strip():
                    history[i] = {**msg, "content": played_text.strip() + " …", "truncated": True}
                else:
                    history.pop(i)
                await self.graph.aupdate_state(self._config(session_id), {"history": history}, as_node="respond")
                self.tracer.emit("playback_truncated", session_id=session_id, revision=revision,
                                 played_chars=len(played_text))
                return

    async def history(self, session_id: str) -> list[dict[str, Any]]:
        snapshot = await self.graph.aget_state(self._config(session_id))
        return list(snapshot.values.get("history", []))

    async def companies(self, session_id: str) -> list[str]:
        """Names of the companies resolved this session, in the order they were first discussed."""
        snapshot = await self.graph.aget_state(self._config(session_id))
        return [c["name"] for c in (snapshot.values.get("resolved") or {}).values()]
