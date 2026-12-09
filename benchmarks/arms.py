"""Builds an agent for one arm with fake or real providers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from backend.core.broker import PaperAccount
from backend.core.evidence import Snapshot
from backend.core.llm import OpenAIChatLLM, RuleBasedLLM
from backend.core.market import FixtureMarket
from backend.core.service import ResearchService
from backend.core.tools import FixtureProvider
from backend.core.trace import Tracer
from backend.voice.cascade import CascadeAgent, DelayedLLM, make_config
from backend.voice.clock import Clock
from backend.voice.emotion import Emotion2Vec
from backend.voice.gpt_live import INSTRUCTIONS as LIVE_INSTRUCTIONS
from backend.voice.gpt_live import FakeLiveConnection, GPTLiveAgent, GPTLiveToolsAgent, WebSocketLiveConnection, session_config
from backend.voice.relay import OpenAIPrefix, RuleBasedPrefix
from backend.voice.stt import FakeSTT, OpenAIRealtimeSTT, ScriptOracle
from backend.voice.tts import CartesiaTTS, FakeTTS, OpenAITTS
from backend.voice.turn_detector import SmartTurnDetector

from .cost import Providers

# Company names for speech recognition: without them "Buy Nvidia" comes back as "Why in media". Names only:
# with action words in the prompt, the transcriber hears "place it" in hiss.
STT_PROMPT = "The caller talks about stocks. Names: Nvidia, AMD, Palantir, Alphabet, Tesla, Intel, Netflix."


ARMS = ("baseline", "enhanced", "gpt_live", "gpt_live_tools")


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


def build_agent(arm: str, *, providers: Providers, clock: Clock, oracle: ScriptOracle, snapshot: Snapshot | None = None,
                evidence: Any = None, timings: FakeTimings | None = None, trace_path: str | None = None,
                overrides: dict[str, Any] | None = None, market: Any = None, memory: Any = None,
                phrase_cache: dict[str, bytes] | None = None, broker: tuple[Any, int] | None = None) -> Any:
    """`market` is a MarketProvider for share prices; None means the frozen price snapshot.
    `memory` is a UserMemory: what the agent remembers about the caller across calls (None: no memory).
    `phrase_cache` is shared between cascade calls so fixed phrases (fillers, openers) are synthesized once.
    `broker` is (BrokerStore, user_id): the caller's trading account (None: no trading tools).
    `evidence` is the EvidenceProvider for SEC figures (e.g. live SECProvider); None means the frozen `snapshot`."""
    timings = timings or FakeTimings()

    def service_factory(on_event: Callable[[str, dict[str, Any]], None], stream: bool = False,
                        paralinguistic: bool = False) -> ResearchService:
        provider = evidence or FixtureProvider(snapshot)
        llm = (OpenAIChatLLM() if providers.llm == "openai"
               else DelayedLLM(RuleBasedLLM(), clock, timings.llm_delay_ms))
        account = None
        if broker is not None:
            account = PaperAccount(broker[0], broker[1], market or FixtureMarket(today=provider.today),
                                   today=provider.today)
            account.drop_stale_pending()
        return ResearchService(llm, provider, today=provider.today, tracer=Tracer(trace_path),
                               on_event=on_event, job_timeout_s=15.0, market=market, stream=stream,
                               memory=memory, paralinguistic=paralinguistic, account=account)

    if arm in ("baseline", "enhanced"):
        stt = (OpenAIRealtimeSTT(prompt=STT_PROMPT) if providers.stt == "openai"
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
                            turn_detector=turn, emotion_model=emotion, prefix_model=prefix,
                            phrase_cache=phrase_cache)
    if arm == "gpt_live":
        conn = WebSocketLiveConnection() if providers.live == "openai" else FakeLiveConnection(oracle, clock)
        session = None
        note = memory.prompt() if memory is not None else None
        if note:  # GPT-Live greets and chats itself; research (with the same memory) is delegated
            session = session_config(instructions=f"{LIVE_INSTRUCTIONS}\n{note}")
        return GPTLiveAgent(conn, service_factory=service_factory, clock=clock, session=session)
    if arm == "gpt_live_tools":
        conn = WebSocketLiveConnection() if providers.live == "openai" else FakeLiveConnection(oracle, clock)
        agent = GPTLiveToolsAgent(conn, service_factory=service_factory, clock=clock)
        note = memory.prompt() if memory is not None else None
        if note:
            agent.session["instructions"] += f"\n{note}"
        return agent
    raise ValueError(f"unknown arm {arm!r}; choose from {ARMS}")
