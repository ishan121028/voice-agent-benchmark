"""Session-level entry point shared by every voice front end (and the text CLI)."""

from __future__ import annotations

import asyncio
from datetime import date
from typing import Any, Callable

from langgraph.checkpoint.memory import InMemorySaver

from .jobs import JobManager, StaleJobError
from .llm import ReasoningLLM
from .market import DEFAULT_MARKET, FixtureMarket, MarketProvider
from .tools import EvidenceProvider, build_tools
from .trace import Tracer
from .turns import classify_utterance
from .workflow import WorkflowDeps, build_workflow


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
    ) -> None:
        if market is None and DEFAULT_MARKET.exists():
            market = FixtureMarket(today=today)
        self.tracer = tracer or Tracer()
        self.jobs = JobManager(self.tracer, timeout_s=job_timeout_s)
        self.graph = build_workflow(
            WorkflowDeps(llm=llm, tools=build_tools(provider, market), jobs=self.jobs, tracer=self.tracer, today=today,
                         on_event=on_event or (lambda _t, _p: None), stream=stream),
            checkpointer=checkpointer or InMemorySaver(),
        )
        self._turns: dict[str, asyncio.Task] = {}
        self._last_response: dict[str, dict[str, Any]] = {}

    def _config(self, session_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": session_id}}

    async def handle_utterance(self, session_id: str, text: str, *, voice_cues: str | None = None) -> dict[str, Any] | None:
        """Handle one finalized user utterance. Returns the response, or None if it was a backchannel
        or the turn was superseded by a newer utterance before it finished."""
        last = self._last_response.get(session_id)
        awaiting = bool(last and last["status"] == "question")
        kind = classify_utterance(text, awaiting_answer=awaiting)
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

        task = asyncio.create_task(self._run_turn(session_id, revision, text, voice_cues))
        self._turns[session_id] = task
        try:
            return await task
        except asyncio.CancelledError:
            if self.jobs.current_revision(session_id) > revision:
                return None
            raise

    async def _run_turn(self, session_id: str, revision: int, text: str,
                        voice_cues: str | None = None) -> dict[str, Any] | None:
        try:
            out = await self.graph.ainvoke(
                {"session_id": session_id, "revision": revision, "user_text": text, "voice_cues": voice_cues}, self._config(session_id)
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
