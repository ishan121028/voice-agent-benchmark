"""Cost accounting and a pre-run budget estimate. All prices are env-configurable; defaults are list prices
at the time of writing (checked against developers.openai.com/api/docs/pricing)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any


def _env(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class Prices:
    stt_usd_per_min: float = 0.003  # gpt-4o-mini-transcribe
    llm_usd_per_1m_in: float = 0.40  # gpt-4.1-mini
    llm_usd_per_1m_out: float = 1.60
    live_usd_per_min: float = 0.05  # gpt-live-1.1 active rate (standby is $0.02/min); billed per second
    openai_tts_usd_per_1k_chars: float = 0.015  # gpt-4o-mini-tts, ~1k chars ≈ 1 min of speech at $0.015/min
    cartesia_usd_per_1k_chars: float = 0.0  # Cartesia bills credits, not OpenAI dollars; set if you want it counted
    usd_inr: float = 88.0

    @classmethod
    def from_env(cls) -> "Prices":
        d = cls()
        return cls(
            stt_usd_per_min=_env("OPENAI_STT_USD_PER_MIN", d.stt_usd_per_min),
            llm_usd_per_1m_in=_env("OPENAI_LLM_USD_PER_1M_INPUT", d.llm_usd_per_1m_in),
            llm_usd_per_1m_out=_env("OPENAI_LLM_USD_PER_1M_OUTPUT", d.llm_usd_per_1m_out),
            live_usd_per_min=_env("GPT_LIVE_USD_PER_MIN", d.live_usd_per_min),
            openai_tts_usd_per_1k_chars=_env("OPENAI_TTS_USD_PER_1K_CHARS", d.openai_tts_usd_per_1k_chars),
            cartesia_usd_per_1k_chars=_env("CARTESIA_USD_PER_1K_CHARS", d.cartesia_usd_per_1k_chars),
            usd_inr=_env("USD_INR", d.usd_inr),
        )


@dataclass(frozen=True)
class Providers:
    """Which components hit paid APIs in this run."""

    stt: str = "fake"  # fake | openai
    tts: str = "fake"  # fake | cartesia | openai
    llm: str = "rule"  # rule | openai
    live: str = "fake"  # fake | openai
    turn: str = "text"  # text | smart  (local Smart Turn model, fused with the text rule)
    emotion: str = "none"  # none | emotion2vec  (local model)


def run_cost(stats: dict[str, Any], providers: Providers, prices: Prices) -> dict[str, float]:
    openai = 0.0
    if providers.llm == "openai":
        u = stats.get("llm_usage", {})
        openai += u.get("prompt_tokens", 0) / 1e6 * prices.llm_usd_per_1m_in
        openai += u.get("completion_tokens", 0) / 1e6 * prices.llm_usd_per_1m_out
    if "stt_audio_seconds" in stats and providers.stt == "openai":
        openai += stats["stt_audio_seconds"] / 60 * prices.stt_usd_per_min
    if "live_usage_seconds" in stats and providers.live == "openai":
        seconds = max(stats.get("live_usage_seconds", 0.0), stats.get("live_input_seconds", 0.0))
        openai += seconds / 60 * prices.live_usd_per_min
    if "tts_chars" in stats and providers.tts == "openai":
        openai += stats["tts_chars"] / 1000 * prices.openai_tts_usd_per_1k_chars
    cartesia = 0.0
    if "tts_chars" in stats and providers.tts == "cartesia":
        cartesia = stats["tts_chars"] / 1000 * prices.cartesia_usd_per_1k_chars
    return {"openai_usd": round(openai, 5), "cartesia_usd": round(cartesia, 5),
            "tts_chars": stats.get("tts_chars", 0) if providers.tts in ("cartesia", "openai") else 0}


# Conservative per-scenario assumptions for the pre-run estimate.
EST_SCENARIO_SECONDS = 60.0  # wall time a GPT-Live session stays open
EST_STT_SECONDS = 15.0  # audio streamed to STT per scenario
EST_LLM_CALLS = 8  # LLM calls per scenario (several turns, tool loop)
EST_TOKENS_IN, EST_TOKENS_OUT = 3000, 250
EST_TTS_CHARS = 700  # spoken characters per cascade scenario (live pass averaged ~470)


def estimate(arms: list[str], n_scenarios: int, reps: int, providers: Providers, prices: Prices) -> float:
    per_llm = (EST_TOKENS_IN * prices.llm_usd_per_1m_in + EST_TOKENS_OUT * prices.llm_usd_per_1m_out) / 1e6
    total = 0.0
    for arm in arms:
        one = 0.0
        if providers.llm == "openai":
            one += EST_LLM_CALLS * per_llm
        if arm == "gpt_live_tools" and providers.live == "openai" and providers.llm != "openai":
            one += EST_LLM_CALLS * per_llm  # its Responses backend
        if arm.startswith("gpt_live"):
            if providers.live == "openai":
                one += EST_SCENARIO_SECONDS / 60 * prices.live_usd_per_min
        else:
            if providers.stt == "openai":
                one += EST_STT_SECONDS / 60 * prices.stt_usd_per_min
            if providers.tts == "openai":
                one += EST_TTS_CHARS / 1000 * prices.openai_tts_usd_per_1k_chars
        total += one * n_scenarios * reps
    return round(total, 4)
