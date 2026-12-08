"""Preemptive generation, fast relay prefix, Smart Turn fusion and emotion cues. No API calls or models."""

import numpy as np
import pytest

from backend.core.llm import RuleBasedLLM
from backend.core.service import ResearchService, same_utterance
from backend.core.tools import FixtureProvider
from backend.core.trace import Tracer
from backend.voice.cues import VoiceCues
from backend.voice.emotion import Emotion
from backend.voice.endpoint import SemanticEndpoint
from backend.voice.relay import verify_prefix
from backend.voice.turn_detector import SmartTurnDetector


def _service(snapshot):
    events: list[tuple[str, dict]] = []
    provider = FixtureProvider(snapshot)
    svc = ResearchService(RuleBasedLLM(), provider, today=provider.today, tracer=Tracer(),
                          on_event=lambda t, p: events.append((t, p)))
    return svc, events


async def _history(svc, sid):
    return (await svc.graph.aget_state(svc._config(sid))).values.get("history", [])


async def test_adopted_speculation_becomes_the_real_turn(snapshot):
    svc, events = _service(snapshot)
    await svc.handle_utterance("s", "Tell me about Apple.")
    spec = svc.speculate("s", "Tell me about Nvidia")
    resp = await svc.adopt(spec)
    assert "NVIDIA" in resp["spoken_text"]
    assert {p["session_id"] for _, p in events if "session_id" in p} == {"s", spec.scratch_id}
    texts = [m["content"] for m in await _history(svc, "s") if m["role"] == "user"]
    assert texts == ["Tell me about Apple.", "Tell me about Nvidia"]
    state = (await svc.graph.aget_state(svc._config("s"))).values
    assert state["session_id"] == "s" and "NVDA" in state["resolved"]
    follow = await svc.handle_utterance("s", "Tell me about Microsoft.")  # the session carries on normally
    assert "Microsoft" in follow["spoken_text"]


async def test_discarded_speculation_leaves_no_trace(snapshot):
    svc, _ = _service(snapshot)
    await svc.handle_utterance("s", "Tell me about Apple.")
    before = await _history(svc, "s")
    spec = svc.speculate("s", "Can you tell me about")
    await svc.discard(spec)
    assert await _history(svc, "s") == before
    resp = await svc.handle_utterance("s", "Can you tell me about Advanced Micro Devices?")
    assert "Advanced Micro Devices" in resp["spoken_text"]


async def test_adopt_falls_back_when_the_session_moved_on(snapshot):
    svc, _ = _service(snapshot)
    spec = svc.speculate("s", "Tell me about Nvidia")
    await svc.handle_utterance("s", "Tell me about Apple.")
    resp = await svc.adopt(spec)
    assert "NVIDIA" in resp["spoken_text"]
    assert [m["content"] for m in await _history(svc, "s") if m["role"] == "user"][-1] == "Tell me about Nvidia"


def test_backchannel_is_not_speculated(snapshot):
    svc, _ = _service(snapshot)
    assert svc.speculate("s", "mm-hmm") is None


async def test_opener_suppresses_ack_and_leads_with_headline(snapshot):
    svc, events = _service(snapshot)
    resp = await svc.handle_utterance("s", "Tell me about Nvidia.", opener_spoken=True)
    assert "ack" not in [t for t, _ in events]
    assert resp["spoken_text"].startswith("NVIDIA's revenue")
    plain, plain_events = _service(snapshot)
    resp = await plain.handle_utterance("s", "Tell me about Nvidia.")
    assert "ack" in [t for t, _ in plain_events] and resp["spoken_text"].startswith("Here's NVIDIA")


def test_same_utterance_ignores_case_and_punctuation():
    assert same_utterance("Tell me about Nvidia", "tell me about NVIDIA.")
    assert not same_utterance("Can you tell me about", "Can you tell me about AMD?")


@pytest.mark.parametrize("raw, want", [
    ("Sure, let's look at Nvidia", "Sure, let's look at Nvidia."),
    ("  Okay, checking Apple now!  ", "Okay, checking Apple now!"),
    ("Revenue was 96 billion.", None),  # a figure: only the grounded answer may state numbers
    ("Do you mean Alphabet?", None),
    ("One moment please.", None),
    ("Selling fifty shares of Microsoft.", None),  # a spelled-out figure and a trade claimed before the broker checked
    ("Okay, bought it.", None),
    ("Okay, Microsoft.", "Okay, Microsoft."),
    ("Sure, let me take a careful look at all of the recent filings for you.", None),
    ("-", None),
    (None, None),
])
def test_verify_prefix(raw, want):
    assert verify_prefix(raw) == want


@pytest.mark.parametrize("raw, want", [
    ("Okay, Nvidia.", "Nvidia."),  # the opener already said "Okay."
    ("Right. let's check Apple", "Let's check Apple."),
    ("AMD it is.", "AMD it is."),
    ("Okay.", None),  # nothing left to add
    ("-", None),
])
def test_verify_prefix_after_an_opener(raw, want):
    assert verify_prefix(raw, after="Okay.") == want


async def test_smart_turn_is_fused_with_the_text_rule(monkeypatch):
    det = SmartTurnDetector(min_prob=0.15)
    monkeypatch.setattr(det, "probability", lambda audio: 0.05)
    audio = np.zeros(16000, dtype=np.float32)
    assert not (await det.verdict("Tell me about Nvidia.", audio)).complete  # audio says the speaker isn't done
    monkeypatch.setattr(det, "probability", lambda audio: 0.9)
    assert (await det.verdict("Tell me about Nvidia.", audio)).complete
    v = await det.verdict("Can you tell me about", audio)  # text says incomplete: no model call needed
    assert not v.complete and v.probability is None
    assert (await det.verdict("Tell me about Nvidia.", None)).complete  # no audio: text rule alone


def test_endpoint_uses_detector_verdict():
    ep = SemanticEndpoint()
    silence = ep.config.min_silence_ms if hasattr(ep, "config") else 600
    assert ep.decide(silence, "Tell me about Nvidia.") == ep.decide(silence, "Tell me about Nvidia.", True)
    assert ep.decide(silence, "Tell me about Nvidia.", False) == "wait"


def test_emotion_shapes_cues_only_when_confident():
    cues = VoiceCues()
    angry = cues.describe("Just tell me the margin.", 1500, -20.0, emotion=Emotion("angry", 0.9))
    assert "annoyed" in angry.text and angry.mood == "frustrated"
    unsure = cues.describe("Just tell me the margin.", 1500, -20.0, emotion=Emotion("angry", 0.3))
    assert "annoyed" not in (unsure.text or "")


def test_uncommitted_cues_do_not_shift_the_loudness_baseline():
    a, b = VoiceCues(), VoiceCues()
    for _ in range(3):
        a.describe("Tell me about Nvidia.", 1500, -10.0, commit=False)
    after_a = a.describe("Tell me about Nvidia.", 1500, -30.0)
    after_b = b.describe("Tell me about Nvidia.", 1500, -30.0)
    assert after_a.labels == after_b.labels


def _cached(repo: str) -> bool:
    try:
        from huggingface_hub import scan_cache_dir
        return any(r.repo_id == repo for r in scan_cache_dir().repos)
    except Exception:  # noqa: BLE001 - no hub or no cache: skip
        return False


def _speechlike(seconds: float = 1.5) -> np.ndarray:
    t = np.arange(int(16000 * seconds)) / 16000
    env = 0.5 * (1 + np.sin(2 * np.pi * 3 * t))  # syllable-rate amplitude
    return (0.2 * env * np.sin(2 * np.pi * 180 * t)).astype(np.float32)


@pytest.mark.skipif(not _cached("pipecat-ai/smart-turn-v3"), reason="Smart Turn model not downloaded")
def test_real_smart_turn_runs():
    pytest.importorskip("onnxruntime")
    p = SmartTurnDetector().probability(_speechlike())
    assert 0.0 <= p <= 1.0


@pytest.mark.skipif(not _cached("emotion2vec/emotion2vec_plus_base"), reason="emotion2vec not downloaded")
def test_real_emotion2vec_runs_on_numpy():
    pytest.importorskip("funasr")
    from backend.voice.emotion import Emotion2Vec

    model = Emotion2Vec()
    assert model.classify_sync(np.zeros(4000, dtype=np.float32)) is None  # under 0.5 s
    e = model.classify_sync(_speechlike())
    assert e is not None and e.label.isascii() and 0.0 <= e.score <= 1.0


def test_build_agent_wires_local_models_into_enhanced_only(monkeypatch, snapshot):
    from benchmarks import arms
    from benchmarks.cost import Providers
    from backend.voice.clock import VirtualClock
    from backend.voice.relay import RuleBasedPrefix
    from backend.voice.stt import ScriptOracle

    turn, emo = SmartTurnDetector(), object()
    monkeypatch.setattr(arms, "_LOCAL_MODELS", {"smart_turn": turn, "emotion2vec": emo})
    providers = Providers(turn="smart", emotion="emotion2vec")

    def build(arm):
        return arms.build_agent(arm, providers=providers, clock=VirtualClock(), oracle=ScriptOracle(),
                                snapshot=snapshot)

    enhanced, baseline = build("enhanced"), build("baseline")
    assert enhanced.turn_detector is turn and enhanced.emotion_model is emo
    assert isinstance(enhanced.prefix_model, RuleBasedPrefix)
    assert baseline.turn_detector.name == "text" and baseline.emotion_model is None and baseline.prefix_model is None
