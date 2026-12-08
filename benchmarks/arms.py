"""Builds an agent for one arm with fake or real providers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from backend.core.evidence import Snapshot
from backend.core.llm import OpenAIChatLLM, RuleBasedLLM
from backend.core.service import ResearchService
from backend.core.tools import FixtureProvider
from backend.core.trace import Tracer
from backend.voice.cascade import CascadeAgent, DelayedLLM, make_config
from backend.voice.clock import Clock
from backend.voice.gpt_live import FakeLiveConnection, GPTLiveAgent, WebSocketLiveConnection
from backend.voice.stt import FakeSTT, OpenAIRealtimeSTT, ScriptOracle
from backend.voice.tts import CartesiaTTS, FakeTTS, OpenAITTS

from .cost import Providers

ARMS = ("baseline", "enhanced", "gpt_live")


@dataclass
class FakeTimings:
    llm_delay_ms: float = 250.0
    stt_latency_ms: float = 250.0
    tts_first_chunk_ms: float = 180.0
    tts_ms_per_char: float = 62.0


def build_agent(arm: str, *, providers: Providers, clock: Clock, oracle: ScriptOracle, snapshot: Snapshot,
                timings: FakeTimings | None = None, trace_path: str | None = None,
                overrides: dict[str, Any] | None = None, market: Any = None) -> Any:
    """`market` is a MarketProvider for share prices; None means the frozen price snapshot."""
    timings = timings or FakeTimings()

    def service_factory(on_event: Callable[[str, dict[str, Any]], None], stream: bool = False) -> ResearchService:
        provider = FixtureProvider(snapshot)
        llm = (OpenAIChatLLM() if providers.llm == "openai"
               else DelayedLLM(RuleBasedLLM(), clock, timings.llm_delay_ms))
        return ResearchService(llm, provider, today=provider.today, tracer=Tracer(trace_path),
                               on_event=on_event, job_timeout_s=15.0, market=market, stream=stream)

    if arm in ("baseline", "enhanced"):
        stt = (OpenAIRealtimeSTT() if providers.stt == "openai"
               else FakeSTT(oracle, clock, latency_ms=timings.stt_latency_ms))
        tts = (CartesiaTTS() if providers.tts == "cartesia" else OpenAITTS() if providers.tts == "openai"
               else FakeTTS(clock, first_chunk_ms=timings.tts_first_chunk_ms, ms_per_char=timings.tts_ms_per_char))
        return CascadeAgent(make_config(arm, **(overrides or {})), service_factory=service_factory, stt=stt,
                            tts=tts, clock=clock)
    if arm == "gpt_live":
        conn = WebSocketLiveConnection() if providers.live == "openai" else FakeLiveConnection(oracle, clock)
        return GPTLiveAgent(conn, service_factory=service_factory, clock=clock)
    raise ValueError(f"unknown arm {arm!r}; choose from {ARMS}")
