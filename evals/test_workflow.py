"""Tier 1: deterministic tests of the research workflow, grounding, policy and job handling. No API calls."""

import asyncio
import json
from datetime import date

import pytest

from backend.core.answers import compose_summary
from backend.core.grounding import check_answer
from backend.core.jobs import JobManager, StaleJobError
from backend.core.llm import VALIDATOR_PREFIX, LLMResponse, RuleBasedLLM, ScriptedLLM, ToolCall, tool_call
from backend.core.service import ResearchService
from backend.core.tools import FixtureProvider
from backend.core.trace import Tracer
from backend.core.turns import classify_utterance

NVDA_REV = "NVDA-revenue-A-2026-01-25"
NVDA_YOY = "NVDA-revenue_yoy_pct-A-2026-01-25"


def say(text: str) -> LLMResponse:
    return LLMResponse(model="scripted", content=text)


def calls(*tool_calls: ToolCall) -> LLMResponse:
    return LLMResponse(model="scripted", tool_calls=list(tool_calls))


# --- grounding -------------------------------------------------------------------------------

@pytest.mark.parametrize("ticker", ["NVDA", "AMD", "AAPL", "MSFT", "INTC", "GOOGL", "GOOG", "TSM"])
def test_composed_summary_is_always_grounded(snapshot, ticker):
    company = snapshot.by_ticker(ticker)
    text = compose_summary(company.name, company.evidence, [])
    report = check_answer(text, {e.id: e for e in company.evidence})
    assert report.ok, report.errors
    assert "[" not in report.spoken_text


def test_correct_rounded_figure_and_date_pass(evidence):
    text = f"For the fiscal year ended January 25, 2026, revenue was $215.9 billion, up 65.5% [{NVDA_REV}] [{NVDA_YOY}]."
    assert check_answer(text, evidence).ok


@pytest.mark.parametrize("text, error", [
    (f"Revenue was $250 billion [{NVDA_REV}].", "does not match"),
    (f"Revenue was $215 billion [{NVDA_REV}].", "does not match"),  # 215.938 rounds to 216
    ("Revenue was $250 billion.", "does not match"),  # uncited figures must still match retrieved evidence
    ("Revenue was $215.9 billion [NVDA-revenue-A-2099-01-01].", "not in the retrieved evidence"),
    (f"For the year ended January 31, 2026, revenue was $215.9 billion [{NVDA_REV}].", "date"),
    (f"Revenue grew 80% [{NVDA_YOY}].", "does not match"),
    (f"In 2019 revenue was $215.9 billion [{NVDA_REV}].", "year '2019'"),
    (f"Revenue was $215.9 billion [{NVDA_REV}]. You should buy it.", "advice"),
])
def test_ungrounded_claims_are_rejected(evidence, text, error):
    report = check_answer(text, evidence)
    assert not report.ok
    assert any(error in e for e in report.errors), report.errors


def test_derived_figure_may_cite_its_source_values(evidence):
    # Prior-year revenue is a source of the YoY figure, so citing the YoY ID covers it.
    text = f"Revenue rose 65.5% from $130.5 billion [{NVDA_YOY}]."
    assert check_answer(text, evidence).ok


# --- turn classification ---------------------------------------------------------------------

@pytest.mark.parametrize("text", ["mm-hmm", "Mhm.", "uh huh", "okay, yeah", "yeah yeah yeah", "got it", "Right!"])
def test_backchannels(text):
    assert classify_utterance(text) == "backchannel"


@pytest.mark.parametrize("text", ["wait", "No, I meant AMD", "yeah but what about margins", "stop", "hold on"])
def test_interruptions_and_requests_are_substantive(text):
    assert classify_utterance(text) == "substantive"


def test_yes_answers_a_question_rather_than_backchanneling():
    assert classify_utterance("yes", awaiting_answer=True) == "substantive"
    assert classify_utterance("  ...  ") == "empty"


# --- company resolution ----------------------------------------------------------------------

async def test_resolution_cases():
    p = FixtureProvider()
    assert (await p.resolve("how's alphabet doing")).status == "ambiguous"
    assert [c.ticker for c in (await p.resolve("GOOGL please")).candidates] == ["GOOGL"]
    assert (await p.resolve("artificial intelligence stocks")).status == "not_found"
    assert (await p.resolve("compare Nvidia and AMD")).status == "ambiguous"
    assert (await p.resolve("No, I meant AMD")).candidates[0].ticker == "AMD"


async def test_ambiguous_company_asks_then_resolves(make_service):
    svc = make_service()
    first = await svc.handle_utterance("s", "Tell me about Google")
    assert first["status"] == "question" and "Class A" in first["spoken_text"]
    assert svc.provider.fetch_calls == []
    second = await svc.handle_utterance("s", "yes, class A")
    assert second["status"] == "answer"
    assert all(c["ticker"] == "GOOGL" for c in second["citations"])


# --- policy: the workflow decides what runs ---------------------------------------------------

async def test_a_known_ticker_needs_no_resolve_call_but_an_unknown_one_is_rejected(make_service):
    llm = ScriptedLLM([
        calls(tool_call("fetch_evidence", ticker="ZZZQ")),
        calls(tool_call("fetch_evidence", ticker="NVDA")),
        say(f"Revenue was $215.9 billion [{NVDA_REV}]."),
    ])
    svc = make_service(llm)
    resp = await svc.handle_utterance("s", "How is Nvidia doing?")
    proposals = svc.tracer.of_type("tool_proposal")
    assert [p["validation"] for p in proposals] == ["unresolved_ticker", "ok"]
    assert [e["ticker"] for e in svc.tracer.of_type("ticker_resolved")] == ["NVDA"]
    assert svc.provider.fetch_calls == ["NVDA"]
    assert "unresolved_ticker" in llm.calls[1][-1]["content"]
    assert resp["status"] == "answer"


@pytest.mark.parametrize("bad, code", [
    (ToolCall(id="c1", name="fetch_evidence", arguments="{not json"), "malformed_arguments"),
    (ToolCall(id="c1", name="fetch_evidence", arguments=json.dumps({"ticker": "nvda; DROP"})), "invalid_arguments"),
    (ToolCall(id="c1", name="issue_refund", arguments="{}"), "unknown_tool"),
])
async def test_bad_tool_calls_never_execute(make_service, bad, code):
    svc = make_service(ScriptedLLM([calls(bad), say("Sorry, which company did you mean?")]))
    resp = await svc.handle_utterance("s", "How is Nvidia doing?")
    assert svc.tracer.of_type("tool_proposal")[0]["validation"] == code
    assert svc.tracer.of_type("job_started") == []
    assert resp["status"] == "question"


async def test_tool_budget_is_enforced(make_service):
    flood = calls(*[tool_call("resolve_company", query="Nvidia") for _ in range(8)])
    svc = make_service(ScriptedLLM([flood, say("Which company?")]))
    await svc.handle_utterance("s", "Nvidia")
    codes = [p["validation"] for p in svc.tracer.of_type("tool_proposal")]
    assert codes.count("ok") == 6 and codes.count("tool_budget_exceeded") == 2


# --- grounding enforcement in the workflow ----------------------------------------------------

def _resolve_and_fetch():
    return [calls(tool_call("resolve_company", query="Nvidia")), calls(tool_call("fetch_evidence", ticker="NVDA"))]


async def test_ungrounded_draft_is_rewritten(make_service):
    llm = ScriptedLLM([*_resolve_and_fetch(), say(f"Revenue was $300 billion [{NVDA_REV}]."),
                       say(f"Revenue was $215.9 billion [{NVDA_REV}].")])
    svc = make_service(llm)
    resp = await svc.handle_utterance("s", "Nvidia")
    assert llm.calls[-1][-1]["content"].startswith(VALIDATOR_PREFIX)
    assert resp["source"] == "llm" and "$215.9 billion" in resp["spoken_text"]
    assert [c["id"] for c in resp["citations"]] == [NVDA_REV]


async def test_persistently_ungrounded_draft_falls_back_to_grounded_summary(make_service):
    llm = ScriptedLLM([*_resolve_and_fetch(), say("Revenue was about $1 trillion."), say("Honestly, $1 trillion.")])
    svc = make_service(llm)
    resp = await svc.handle_utterance("s", "Nvidia")
    assert resp["source"] == "fallback" and "trillion" not in resp["spoken_text"]
    assert svc.tracer.of_type("fallback_used")[0]["grounded"] is True


async def test_fallback_never_rereads_an_earlier_company(make_service):
    llm = ScriptedLLM([*_resolve_and_fetch(), say(f"Revenue was $215.9 billion [{NVDA_REV}]."),
                       say("It was $9 trillion."), say("Really, $9 trillion.")])
    svc = make_service(llm)
    await svc.handle_utterance("s", "Nvidia")
    resp = await svc.handle_utterance("s", "uh hm")  # a noise turn with no new lookup
    assert resp["source"] == "fallback" and resp["spoken_text"] == "Sorry, I didn't catch that. Could you say it again?"


async def test_missing_data_is_reported_not_invented(make_service):
    resp = await make_service().handle_utterance("s", "What about TSMC?")
    assert "couldn't find" in resp["spoken_text"]
    assert not any(ch.isdigit() for ch in resp["spoken_text"])


async def test_stale_figures_are_flagged(make_service):
    svc = make_service(today=date(2027, 12, 1))
    resp = await svc.handle_utterance("s", "How is Intel doing?")
    assert "may be out of date" in resp["spoken_text"]


# --- async jobs: retries, failures, pivots, duplicates ----------------------------------------

async def test_retry_reuses_request_id(make_service):
    svc = make_service(fail_times={"NVDA": 1})
    resp = await svc.handle_utterance("s", "Nvidia")
    fetch_jobs = [e for e in svc.tracer.of_type("job_started") if e["tool"] == "fetch_evidence"]
    failed = svc.tracer.of_type("job_attempt_failed")
    ok = [e for e in svc.tracer.of_type("job_succeeded") if e["tool"] == "fetch_evidence"]
    assert len(fetch_jobs) == 1 and failed[0]["request_id"] == ok[0]["request_id"] == fetch_jobs[0]["request_id"]
    assert ok[0]["attempts"] == 2 and resp["status"] == "answer"


async def test_retrieval_failure_offers_retry_without_numbers(make_service):
    svc = make_service(fail_times={"NVDA": 5})
    resp = await svc.handle_utterance("s", "Nvidia")
    assert "try again" in resp["spoken_text"] and not resp["citations"]
    assert svc.tracer.of_type("job_failed")[0]["attempts"] == 2


async def test_injected_delay_and_accurate_ack(snapshot):
    acks = []
    provider = FixtureProvider(snapshot, fetch_delay_s=1.5)
    svc = ResearchService(RuleBasedLLM(), provider, today=provider.today,
                          on_event=lambda k, p: acks.append((k, p["text"])))
    started = asyncio.get_running_loop().time()
    await svc.handle_utterance("s", "Nvidia")
    assert asyncio.get_running_loop().time() - started >= 1.5
    assert acks == [("ack", "Pulling up NVIDIA Corporation's SEC filings.")]


@pytest.mark.parametrize("line, expected", [
    ("Let me see how Nvidia stacks up against AMD.", "Let me see how Nvidia stacks up against AMD."),
    (None, "Comparing NVIDIA Corporation and Advanced Micro Devices, Inc."),
])
async def test_one_lead_in_covers_every_company_in_the_turn(snapshot, line, expected):
    # Several calls used to each announce their own company, so the caller only heard "...Nvidia's..." for a comparison.
    said = []
    first = {"say": line} if line else {}
    llm = ScriptedLLM([calls(tool_call("fetch_evidence", ticker="NVDA", **first), tool_call("fetch_evidence", ticker="AMD")),
                       say("Nvidia is bigger.")])
    provider = FixtureProvider(snapshot)
    svc = ResearchService(llm, provider, today=provider.today, on_event=lambda k, p: said.append((k, p["text"])))
    await svc.handle_utterance("s", "Compare Nvidia with AMD")
    assert said == [("ack", expected)]
    schemas = {t["function"]["name"]: t["function"]["parameters"] for t in llm.tools[0]}
    assert "say" in schemas["fetch_evidence"]["required"] and "say" not in schemas["calculate"]["properties"]


async def test_pivot_cancels_old_job_and_suppresses_its_answer(make_service):
    svc = make_service(fetch_delay_s=1.0)
    old = asyncio.create_task(svc.handle_utterance("s", "How is Nvidia doing?"))
    await asyncio.sleep(0.2)
    new = await svc.handle_utterance("s", "No, I meant AMD")
    assert await old is None
    assert {c["ticker"] for c in new["citations"]} == {"AMD"}
    invalidated = svc.tracer.of_type("job_invalidated")
    assert invalidated and invalidated[0]["tool"] == "fetch_evidence" and invalidated[0]["revision"] == 1
    assert [e["revision"] for e in svc.tracer.of_type("turn_response")] == [2]


async def test_backchannel_does_not_start_or_invalidate_work(make_service):
    svc = make_service(fetch_delay_s=0.3)
    turn = asyncio.create_task(svc.handle_utterance("s", "How is Nvidia doing?"))
    await asyncio.sleep(0.1)
    assert await svc.handle_utterance("s", "mm-hmm") is None
    resp = await turn
    assert resp["status"] == "answer"
    assert svc.tracer.of_type("job_invalidated") == []
    assert len(svc.tracer.of_type("job_started")) == 2  # resolve + fetch, nothing from the backchannel


async def test_uncancellable_late_result_is_suppressed():
    tracer = Tracer()
    jobs = JobManager(tracer)
    jobs.advance("s", 1, "start")

    async def stubborn():
        try:
            await asyncio.sleep(0.1)
        except asyncio.CancelledError:
            await asyncio.sleep(0.1)  # the network call cannot actually be stopped
        return "NVDA data"

    job = asyncio.create_task(jobs.run("s", 1, "fetch_evidence", {"ticker": "NVDA"}, stubborn))
    await asyncio.sleep(0.02)
    jobs.advance("s", 2, "pivot")
    with pytest.raises(StaleJobError):
        await job
    await asyncio.sleep(0.2)
    assert tracer.of_type("late_result_suppressed")
    assert not tracer.of_type("job_succeeded")


async def test_duplicate_event_executes_once_but_independent_requests_do_not_dedupe():
    tracer = Tracer()
    jobs = JobManager(tracer)
    jobs.advance("s", 1, "start")
    runs = []

    async def fetch(t):
        runs.append(t)
        await asyncio.sleep(0.05)
        return t

    a, b = await asyncio.gather(
        jobs.run("s", 1, "fetch_evidence", {"ticker": "NVDA"}, lambda: fetch("NVDA"), idempotency_key="1:call_a"),
        jobs.run("s", 1, "fetch_evidence", {"ticker": "NVDA"}, lambda: fetch("NVDA"), idempotency_key="1:call_a"),
    )
    assert a is b and runs == ["NVDA"] and tracer.of_type("duplicate_suppressed")

    c, d = await asyncio.gather(
        jobs.run("s", 1, "fetch_evidence", {"ticker": "NVDA"}, lambda: fetch("NVDA"), idempotency_key="1:call_b"),
        jobs.run("s", 1, "fetch_evidence", {"ticker": "NVDA"}, lambda: fetch("NVDA"), idempotency_key="1:call_c"),
    )
    assert c.request_id != d.request_id and len(runs) == 3


async def test_superseded_revision_cannot_start_jobs():
    jobs = JobManager(Tracer())
    jobs.advance("s", 2, "start")
    with pytest.raises(StaleJobError):
        await jobs.run("s", 1, "resolve_company", {}, lambda: asyncio.sleep(0))


async def test_provider_timeout_is_retried_then_reported():
    tracer = Tracer()
    jobs = JobManager(tracer, timeout_s=0.05, max_attempts=2, backoff_s=0)
    jobs.advance("s", 1, "start")
    with pytest.raises(Exception, match="failed after 2 attempt"):
        await jobs.run("s", 1, "fetch_evidence", {}, lambda: asyncio.sleep(1))
    assert len(tracer.of_type("job_attempt_failed")) == 2


# --- session state, playback truncation, checkpoints, traces ----------------------------------

async def test_history_keeps_only_audible_text_after_interruption(make_service):
    svc = make_service()
    resp = await svc.handle_utterance("s", "Nvidia")
    await svc.record_playback("s", resp["revision"], "Here's NVIDIA Corporation, based on")
    history = await svc.history("s")
    assert history[-1]["content"] == "Here's NVIDIA Corporation, based on …" and history[-1]["truncated"]


async def test_sqlite_checkpoint_survives_service_restart(tmp_path, snapshot):
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    db = str(tmp_path / "checkpoints.sqlite")
    provider = FixtureProvider(snapshot)
    async with AsyncSqliteSaver.from_conn_string(db) as saver:
        svc = ResearchService(RuleBasedLLM(), provider, today=provider.today, checkpointer=saver)
        await svc.handle_utterance("s", "Nvidia")
    async with AsyncSqliteSaver.from_conn_string(db) as saver:
        svc = ResearchService(RuleBasedLLM(), provider, today=provider.today, checkpointer=saver)
        state = await svc.graph.aget_state({"configurable": {"thread_id": "s"}})
        assert "NVDA" in state.values["resolved"] and state.values["phase"] == "RESPOND"
        assert len(state.values["history"]) == 2


async def test_trace_jsonl_records_decisions_and_redacts_secrets(tmp_path, make_service):
    path = tmp_path / "trace.jsonl"
    tracer = Tracer(path)
    tracer.emit("config", session_id="s", openai_api_key="sk-secret", model="m", access_token="t",
                usage={"prompt_tokens": 12, "completion_tokens": 3})
    events = [json.loads(line) for line in path.read_text().splitlines()]
    assert events[0]["openai_api_key"] == events[0]["access_token"] == "[redacted]"
    assert events[0]["usage"] == {"prompt_tokens": 12, "completion_tokens": 3}  # cost accounting needs these

    svc = make_service()
    await svc.handle_utterance("s", "Nvidia")
    types = {e["type"] for e in svc.tracer.events}
    assert {"llm_call", "tool_proposal", "job_succeeded", "grounding_check", "turn_response", "fsm_transition"} <= types
    phases = [e["to_phase"] for e in svc.tracer.of_type("fsm_transition")]
    assert phases == ["RESOLVE_COMPANY", "FETCH_EVIDENCE", "SYNTHESIZE", "RESPOND"]


@pytest.mark.parametrize("query, ticker", [("Alphabet Inc. Class A", "GOOGL"), ("alphabet class c", "GOOG")])
def test_share_class_narrows_ambiguous_company(snapshot, query, ticker):
    assert [c.ticker for c in snapshot.search(query)] == [ticker]
    assert {c.ticker for c in snapshot.search("Alphabet")} == {"GOOGL", "GOOG"}
