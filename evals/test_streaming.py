"""Streaming answers, tool-call preambles and voice cues. No API calls."""

from types import SimpleNamespace as NS

import pytest

from backend.core.grounding import SentenceGate
from backend.core.llm import LLMResponse, ScriptedLLM, collect_stream, tool_call
from backend.core.service import ResearchService
from backend.core.tools import FixtureProvider
from backend.core.trace import Tracer
from backend.voice.cues import VoiceCues

NVDA_REV = "NVDA-revenue-A-2026-01-25"
NVDA_YOY = "NVDA-revenue_yoy_pct-A-2026-01-25"


def _gate(evidence):
    said: list[str] = []
    return SentenceGate(evidence, said.append), said


def test_gate_waits_for_trailing_citation_then_releases(evidence):
    gate, said = _gate(evidence)
    gate.feed("Revenue was $215.9 billion ")
    gate.feed(f"[{NVDA_REV}]. Growth")
    assert said == ["Revenue was $215.9 billion."]
    gate.feed(" was strong.")
    gate.finish()
    assert len(said) == 2 and not gate.failed


def test_gate_closes_at_first_ungrounded_sentence(evidence):
    gate, said = _gate(evidence)
    gate.feed(f"Revenue was $215.9 billion [{NVDA_REV}]. Revenue was $300 billion [{NVDA_REV}]. ")
    gate.feed(f"Revenue was $215.9 billion [{NVDA_REV}].")
    gate.finish()
    assert said == ["Revenue was $215.9 billion."] and gate.failed and gate.errors
    assert gate.spoken == [f"Revenue was $215.9 billion [{NVDA_REV}]."]


def _streaming_service(snapshot, steps):
    events: list[tuple[str, dict]] = []
    provider = FixtureProvider(snapshot)
    svc = ResearchService(ScriptedLLM(steps), provider, today=provider.today, tracer=Tracer(),
                          on_event=lambda t, p: events.append((t, p)), stream=True)
    return svc, events


async def test_streamed_answer_is_marked_spoken_and_preamble_replaces_ack(snapshot):
    svc, events = _streaming_service(snapshot, [
        LLMResponse(model="s", tool_calls=[tool_call("resolve_company", query="Nvidia")]),
        LLMResponse(model="s", content="Pulling up Nvidia's filings.",
                    tool_calls=[tool_call("fetch_evidence", ticker="NVDA")]),
        LLMResponse(model="s", content=f"Revenue was $215.9 billion [{NVDA_REV}]."),
    ])
    resp = await svc.handle_utterance("s", "How is Nvidia doing?")
    kinds = [t for t, _ in events]
    assert "ack" not in kinds
    assert [p["text"] for t, p in events if t == "say"] == ["Pulling up Nvidia's filings.", "Revenue was $215.9 billion."]
    assert resp["already_spoken"] and resp["source"] == "llm"
    assert resp["spoken_text"] == "Revenue was $215.9 billion."


async def test_stream_failing_midway_keeps_verified_prefix(snapshot):
    svc, events = _streaming_service(snapshot, [
        LLMResponse(model="s", tool_calls=[tool_call("resolve_company", query="Nvidia")]),
        LLMResponse(model="s", tool_calls=[tool_call("fetch_evidence", ticker="NVDA")]),
        LLMResponse(model="s", content=f"Revenue was $215.9 billion [{NVDA_REV}]. It was $1 trillion last year."),
    ])
    resp = await svc.handle_utterance("s", "Nvidia")
    assert resp["source"] == "llm_partial" and resp["already_spoken"]
    assert "trillion" not in resp["spoken_text"]
    assert "trillion" not in " ".join(p["text"] for t, p in events if t == "say")


async def test_collect_stream_joins_text_and_tool_fragments():
    def chunk(content=None, tools=None, usage=None):
        delta = NS(content=content, tool_calls=tools)
        return NS(model="m", usage=usage, choices=[NS(delta=delta)])

    def frag(index, id=None, name=None, args=None):
        return NS(index=index, id=id, function=NS(name=name, arguments=args))

    async def stream():
        for c in [chunk("Checking "), chunk("now."), chunk(tools=[frag(0, "c1", "fetch_evidence", '{"tic')]),
                  chunk(tools=[frag(0, args='ker": "NVDA"}')]),
                  NS(model="m", usage=NS(model_dump=lambda **_: {"total_tokens": 9}), choices=[])]:
            yield c

    seen: list[str] = []
    resp = await collect_stream(stream(), seen.append, 0.0)
    assert seen == ["Checking ", "now."] and resp.content == "Checking now."
    assert [(c.id, c.name, c.arguments) for c in resp.tool_calls] == [("c1", "fetch_evidence", '{"ticker": "NVDA"}')]
    assert resp.usage == {"total_tokens": 9} and resp.first_token_ms is not None


@pytest.mark.parametrize(("second", "expected"), [
    ("get_valuation", [('Let me see how "Apple" stacks up.', 4)]),
    ("place_order", []),  # nothing is said ahead of an order: the broker's reply comes first
])
async def test_collect_stream_hands_over_the_spoken_line_before_the_calls_finish(second, expected):
    def chunk(index, id=None, name=None, args=None):
        return NS(model="m", usage=None, choices=[NS(delta=NS(content=None, tool_calls=[
            NS(index=index, id=id, function=NS(name=name, arguments=args))]))])

    said: list[tuple[str, int]] = []
    pulled = 0

    async def stream():
        nonlocal pulled
        for c in [chunk(0, "c1", "get_valuation", '{"say": "Let me see how \\"Apple'),
                  chunk(0, args='\\" stacks up.", "tic'), chunk(0, args='ker": "AAPL"}'),
                  chunk(1, "c2", second, '{"ticker": "NVDA"}'), chunk(1, args="")]:
            pulled += 1
            yield c

    resp = await collect_stream(stream(), lambda _: None, 0.0, lambda text: said.append((text, pulled)),
                                {"place_order"})
    assert said == expected
    assert [c.name for c in resp.tool_calls] == ["get_valuation", second]


def test_voice_cues_moods():
    cues = VoiceCues()
    assert cues.describe("Tell me about Nvidia please", 2000, -30).mood == "neutral"
    assert cues.describe("No, that's not what I asked", 2000, -30).mood == "frustrated"
    loud_fast = cues.describe("do AMD instead right now please quickly ok", 1500, -20)
    assert loud_fast.mood == "frustrated" and "louder than earlier" in loud_fast.labels
    assert cues.describe("Um, maybe, I think Apple", 2000, -30).mood == "hesitant"
    assert VoiceCues().describe("Apple", 2000, None, interrupted=True).mood == "rushed"
    assert VoiceCues().describe("Apple", 2000, None).apply(None) is None
