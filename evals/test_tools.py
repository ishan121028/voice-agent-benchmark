"""Tier 1: the comparison, calculation, definition and share-price tools. No API calls."""

import json
from datetime import date

import httpx
import pytest

from backend.core.answers import compose_comparison, compose_history, compose_quote, pick_comparable
from backend.core.evidence import ProviderError
from backend.core.grounding import check_answer
from backend.core.llm import LLMResponse, ScriptedLLM, ToolCall, tool_call
from backend.core.market import FixtureMarket, YahooMarket, history_evidence, parse_yahoo_chart, quote_evidence

TICKERS = ["NVDA", "AMD", "AAPL", "MSFT", "INTC", "GOOGL", "GOOG", "TSM"]


def say(text: str) -> LLMResponse:
    return LLMResponse(model="scripted", content=text)


def calls(*tool_calls: ToolCall) -> LLMResponse:
    return LLMResponse(model="scripted", tool_calls=list(tool_calls))


@pytest.fixture(scope="module")
def market(snapshot) -> FixtureMarket:
    return FixtureMarket(today=snapshot.snapshot_date)


def tools_used(svc) -> list[str]:
    return [p["tool"] for p in svc.tracer.of_type("tool_proposal") if p["validation"] == "ok"]


# --- composers are grounded for every company -------------------------------------------------

@pytest.mark.parametrize("ticker", TICKERS)
async def test_quote_and_history_answers_are_grounded(market, ticker):
    bars = await market.bars(ticker)
    assert bars[-1].day <= market.today
    for text, evs in [
        (compose_quote(ticker, ev := quote_evidence(ticker, bars, market.source), []), ev),
        (compose_history(ticker, ev2 := history_evidence(ticker, bars, 21, market.source), []), ev2),
    ]:
        report = check_answer(text, {e.id: e for e in evs})
        assert report.ok, (text, report.errors)


def test_comparison_answer_is_grounded(snapshot):
    from backend.core.tools import CalculateArgs, calculate

    by = {t: snapshot.by_ticker(t).evidence for t in ("NVDA", "AMD")}
    picked = pick_comparable(by, "revenue")
    a, b = picked["NVDA"], picked["AMD"]
    assert a.period_type == b.period_type == "quarter"
    ratio = calculate(CalculateArgs(operation="ratio", a=a.id, b=b.id), {a.id: a, b.id: b}).evidence[0]
    assert ratio.derived_from == [a.id, b.id] and ratio.unit == "ratio"
    text = compose_comparison("revenue", {"NVDA": "NVIDIA", "AMD": "AMD"}, picked, ratio)
    report = check_answer(text, {e.id: e for e in (a, b, ratio)})
    assert report.ok, report.errors


# --- end-to-end rule flows -------------------------------------------------------------------

async def test_comparison_resolves_each_company_then_compares_and_calculates(make_service):
    svc = make_service()
    resp = await svc.handle_utterance("s", "Compare Nvidia and AMD revenue.")
    assert tools_used(svc) == ["resolve_company", "resolve_company", "compare_companies", "calculate"]
    assert resp["status"] == "answer" and resp["source"] == "llm"
    assert {c["ticker"] for c in resp["citations"]} == {"NVDA", "AMD"}
    assert "times" in resp["spoken_text"]


async def test_comparison_with_ambiguous_company_asks_first(make_service):
    svc = make_service()
    resp = await svc.handle_utterance("s", "Compare Alphabet and Microsoft revenue.")
    assert resp["status"] == "question" and "compare_companies" not in tools_used(svc)


@pytest.mark.parametrize("text, tool, days", [
    ("What's Nvidia's share price?", "get_quote", None),
    ("How has AMD stock performed over the past month?", "get_price_history", 21),
    ("How did Apple shares move over the past year?", "get_price_history", 252),
])
async def test_price_questions_use_market_tools(make_service, text, tool, days):
    svc = make_service()
    resp = await svc.handle_utterance("s", text)
    assert tools_used(svc) == ["resolve_company", tool]
    proposal = svc.tracer.of_type("tool_proposal")[-1]
    assert proposal["arguments"].get("days") == days
    assert resp["status"] == "answer" and resp["source"] == "llm"


async def test_tsmc_has_a_price_even_without_sec_figures(make_service):
    svc = make_service()
    price = await svc.handle_utterance("s", "What's TSMC's stock price?")
    assert price["status"] == "answer" and all(c["ticker"] == "TSM" for c in price["citations"])
    overview = await svc.handle_utterance("s", "Tell me about TSMC.")
    assert "couldn't find" in overview["spoken_text"]


async def test_explain_metric_needs_no_company(make_service):
    svc = make_service()
    resp = await svc.handle_utterance("s", "What does EPS mean?")
    assert tools_used(svc) == ["explain_metric"]
    assert resp["spoken_text"].startswith("Diluted earnings per share")


async def test_overview_still_mentions_valuation_without_digits_in_the_note(make_service):
    resp = await make_service().handle_utterance("s", "Tell me about Nvidia.")
    assert resp["status"] == "answer" and "valuation" in resp["spoken_text"]


async def test_failed_comparison_draft_falls_back_to_a_comparison(make_service):
    svc = make_service(ScriptedLLM([
        calls(tool_call("resolve_company", query="Nvidia"), tool_call("resolve_company", query="AMD")),
        calls(tool_call("compare_companies", tickers=["NVDA", "AMD"], metric="revenue")),
        say("Nvidia made $500 billion, way more than AMD."), say("Trust me, $9 trillion."),
    ]))
    resp = await svc.handle_utterance("s", "Compare Nvidia and AMD revenue.")
    assert resp["source"] == "fallback" and resp["status"] == "answer"
    assert {c["ticker"] for c in resp["citations"]} == {"NVDA", "AMD"}


def test_grouped_citations_are_accepted(snapshot):
    a, b = snapshot.by_ticker("NVDA").evidence[0], snapshot.by_ticker("AMD").evidence[0]
    from backend.core.answers import fmt

    text = f"NVIDIA had {fmt(a)} and AMD had {fmt(b)} [{a.id}, {b.id}]."
    report = check_answer(text, {a.id: a, b.id: b})
    assert report.ok, report.errors
    assert report.cited_ids == [a.id, b.id] and "[" not in report.spoken_text


# --- policy on the new tools -----------------------------------------------------------------

async def test_market_tool_on_unresolved_ticker_is_rejected(make_service):
    svc = make_service(ScriptedLLM([calls(tool_call("get_quote", ticker="ZZZQ")), say("Which company?")]))
    await svc.handle_utterance("s", "price?")
    assert svc.tracer.of_type("tool_proposal")[0]["validation"] == "unresolved_ticker"
    assert svc.tracer.of_type("job_started") == []


@pytest.mark.parametrize("a, b, code", [
    ("NVDA-revenue-Q-2099-01-01", "NVDA-revenue-Q-2099-01-02", "unknown_evidence"),
    ("NVDA-revenue-A-2026-01-25", "NVDA-revenue_yoy_pct-A-2026-01-25", "unit_mismatch"),
])
async def test_calculate_only_on_retrieved_like_for_like_figures(make_service, a, b, code):
    svc = make_service(ScriptedLLM([
        calls(tool_call("resolve_company", query="Nvidia")),
        calls(tool_call("fetch_evidence", ticker="NVDA")),
        calls(tool_call("calculate", operation="ratio", a=a, b=b)),
        say("Sorry, I can't compute that."),
    ]))
    await svc.handle_utterance("s", "Nvidia")
    assert svc.tracer.of_type("tool_proposal")[-1]["validation"] == code


def test_calculate_rejects_division_by_zero(snapshot):
    from backend.core.evidence import Evidence
    from backend.core.policy import validate_tool_call
    from backend.core.tools import FixtureProvider, build_tools

    zero = Evidence(id="NVDA-revenue-Q-2026-07-26", ticker="NVDA", metric="revenue", period_type="quarter",
                    period_end=date(2026, 7, 26), value=0, unit="USD", source="test")
    other = zero.model_copy(update={"id": "NVDA-revenue-Q-2026-04-26", "value": 5})
    call = tool_call("calculate", operation="ratio", a=other.id, b=zero.id)
    result = validate_tool_call(call, build_tools(FixtureProvider(snapshot)), resolved_tickers={"NVDA"},
                                tool_calls_this_turn=0, known_evidence={zero.id: zero, other.id: other})
    assert result.code == "division_by_zero"


# --- market data sources ---------------------------------------------------------------------

def _chart(closes, ts0=1764772200):
    n = len(closes)
    return {"chart": {"result": [{
        "meta": {"gmtoffset": -18000},
        "timestamp": [ts0 + i * 86400 for i in range(n)],
        "indicators": {"quote": [{"open": closes, "high": closes, "low": closes, "close": closes,
                                  "volume": [1000] * n}]},
    }], "error": None}}


def test_parse_yahoo_chart_skips_incomplete_days_and_rejects_empty():
    bars = parse_yahoo_chart(_chart([10.0, None, 12.0]))
    assert [b.close for b in bars] == [10.0, 12.0]
    with pytest.raises(ProviderError):
        parse_yahoo_chart({"chart": {"result": None, "error": {"description": "No data found"}}})


async def test_yahoo_market_caches_and_maps_server_errors():
    hits = []

    def handler(request: httpx.Request) -> httpx.Response:
        hits.append(request.url.path)
        if "BAD" in request.url.path:
            return httpx.Response(503)
        return httpx.Response(200, json=_chart([10.0, 11.0]))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        live = YahooMarket(client=client)
        assert [b.close for b in await live.bars("NVDA")] == [10.0, 11.0]
        await live.bars("NVDA")
        assert len(hits) == 1
        with pytest.raises(ProviderError):
            await live.bars("BAD")


def test_market_fixture_is_cut_off_at_the_sec_snapshot(snapshot):
    from backend.core.market import DEFAULT_MARKET

    data = json.loads(DEFAULT_MARKET.read_text())
    assert set(data["tickers"]) == set(TICKERS)
    assert max(r[0] for rows in data["tickers"].values() for r in rows) <= snapshot.snapshot_date.isoformat()


def test_partial_dates_are_checked_against_cited_evidence():
    from datetime import date
    from backend.core.evidence import Evidence
    from backend.core.grounding import check_answer

    def ev(i, d, v):
        return Evidence(id=i, ticker="AAPL", metric="close", value=v, unit="USD", period_type="day",
                        period_start=d, period_end=d, source="fixture")
    A, B = "AAPL-close-D-2026-11-03", "AAPL-close-D-2026-12-03"
    evidence = {i: ev(i, d, v) for i, d, v in [(A, date(2026, 11, 3), 331.9), (B, date(2026, 12, 3), 346.85)]}
    ok = check_answer("Shares went from $331.90 to $346.85 between November 3 and December 3, 2026 [AAPL-close-D-2026-11-03, AAPL-close-D-2026-12-03].", evidence)
    assert ok.ok, ok.errors
    bad = check_answer("Shares went from $331.90 to $346.85 between November 4 and December 3, 2026 [AAPL-close-D-2026-11-03, AAPL-close-D-2026-12-03].", evidence)
    assert any("November 4" in e for e in bad.errors)


@pytest.mark.parametrize(("title", "ticker", "said"), [
    ("ADVANCED MICRO DEVICES INC", "AMD", "AMD"), ("INTERNATIONAL BUSINESS MACHINES CORP", "IBM", "IBM"),
    ("NVIDIA CORP", "NVDA", "Nvidia"), ("Palantir Technologies Inc.", "PLTR", "Palantir")])
def test_companies_known_by_their_initials_are_spoken_that_way(title, ticker, said):
    from backend.core.sec import spoken_name
    assert spoken_name(title, ticker) == said
