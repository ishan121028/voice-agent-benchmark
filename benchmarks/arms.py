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
from backend.voice.emotion import Emotion2Vec
from backend.voice.gpt_live import FakeLiveConnection, GPTLiveAgent, WebSocketLiveConnection
from backend.voice.relay import OpenAIPrefix, RuleBasedPrefix
from backend.voice.stt import FakeSTT, OpenAIRealtimeSTT, ScriptOracle
from backend.voice.tts import CartesiaTTS, FakeTTS, OpenAITTS
from backend.voice.turn_detector import SmartTurnDetector

from .cost import Providers

ARMS = ("baseline", "enhanced", "gpt_live")


_LOCAL_MODELS: dict[str, Any] = {}  # loaded once per process, shared by every agent


def _local(name: str, make: Callable[[], Any]) -> Any:
    if name not in _LOCAL_MODELS:
        model = make()
        model.load()
        _LOCAL_MODELS[name] = model
    return _LOCAL_MODELS[name]


def preload_local_models(providers: Providers) -> None:
    if providers.turn == "smart":
        _local("smart_turn", SmartTurnDetector)
    if providers.emotion == "emotion2vec":
        _local("emotion2vec", Emotion2Vec)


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
        config = make_config(arm, **(overrides or {}))
        turn = _local("smart_turn", SmartTurnDetector) if providers.turn == "smart" and config.endpoint == "semantic" else None
        emotion = (_local("emotion2vec", Emotion2Vec)
                   if providers.emotion == "emotion2vec" and config.voice_cues else None)
        prefix = None
        if config.relay_prefix:
            prefix = OpenAIPrefix() if providers.llm == "openai" else RuleBasedPrefix(clock)
        return CascadeAgent(config, service_factory=service_factory, stt=stt, tts=tts, clock=clock,
                            turn_detector=turn, emotion_model=emotion, prefix_model=prefix)
    if arm == "gpt_live":
        conn = WebSocketLiveConnection() if providers.live == "openai" else FakeLiveConnection(oracle, clock)
        return GPTLiveAgent(conn, service_factory=service_factory, clock=clock)
    raise ValueError(f"unknown arm {arm!r}; choose from {ARMS}")
