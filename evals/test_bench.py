"""Benchmark harness, metrics, cost guard and end-to-end runs of all three arms on simulated providers."""

import asyncio
import dataclasses
import itertools
import json

import pytest

from backend.voice.cascade import ENHANCED
from backend.voice.clock import VirtualClock
from backend.voice.stt import ScriptOracle
from benchmarks import run as runner
from benchmarks.arms import ARMS, build_agent
from benchmarks.cost import Prices, Providers, estimate, run_cost
from benchmarks.harness import RunRecord, TurnRecord, run_scenario
from benchmarks.metrics import aggregate, run_metrics, turn_metrics, ungrounded_numbers
from benchmarks.scenario import load_scenarios, scenario_from_dict
from benchmarks.user_audio import SyntheticVoice

FAKE = Providers()


# ---------------------------------------------------------------- scenarios
def test_all_scenarios_load_and_select():
    all_ = load_scenarios("all")
    assert len(all_) == 17 and len({s.id for s in all_}) == 17
    picked = load_scenarios("pause_mid_turn,echo_robustness")
    assert [s.id for s in picked] == ["pause_mid_turn", "echo_robustness"]
    with pytest.raises(ValueError):
        load_scenarios("does_not_exist")


# ---------------------------------------------------------------- metrics on hand-built records
def _turn(tid, start, end, *, kind="substantive", gaps=(), **expect):
    ex = {"mentions": [], "not_mentions": [], "answer_marker": None, "no_cutoff": False, "keep_talking": False,
          "stop": False, **expect}
    return TurnRecord(tid, "text", kind, "start", start, end, list(gaps), ex)


def _record(turns, active_spans, *, text_log=(), events=(), duration=10_000):
    n = duration // 20
    active = [False] * n
    for a, b in active_spans:
        for i in range(a // 20, b // 20):
            active[i] = True
    return RunRecord("s", "arm", 0, duration, list(turns), active, [False] * n, list(text_log),
                     {"events": list(events), "errors": []})


def test_latency_and_answer_time_interpolated_within_segment():
    rec = _record([_turn("q", 0, 1000, mentions=["NVIDIA"], answer_marker="revenue")], [(1500, 5000)],
                  text_log=[{"t_ms": 1500, "end_ms": 3500, "text": "Here's NVIDIA. Revenue was up.", "kind": "answer"}])
    m = turn_metrics(rec, 0)
    assert m["first_audio_ms"] == 500 and m["content_ok"]
    # "revenue" starts ~half-way through the 2 s segment: 1500 + 2000 * 16/31 - 1000
    assert 1500 < m["answer_ms"] < 1600


def test_content_checks_respect_alternatives_and_forbidden_words():
    log = [{"t_ms": 1200, "end_ms": None, "text": "AMD had revenue of $13.4 billion", "kind": "answer"}]
    rec = _record([_turn("q", 0, 1000, mentions=["Advanced Micro Devices|AMD"], not_mentions=["billion"])],
                  [(1200, 3000)], text_log=log)
    m = turn_metrics(rec, 0)
    assert not m["content_ok"] and m["forbidden"] == ["billion"] and "missing" not in m
    curly = [{"t_ms": 1200, "end_ms": None, "text": "I don\u2019t have that data.", "kind": "live"}]
    rec = _record([_turn("q", 0, 1000, mentions=["don't have"])], [(1200, 3000)], text_log=curly)
    assert turn_metrics(rec, 0)["content_ok"]


def test_false_interrupt_and_stop_latency():
    turns = [_turn("q", 0, 1000), _turn("bc", 4000, 4500, kind="backchannel", keep_talking=True)]
    kept = _record(turns, [(1500, 9000)])
    dropped = _record(turns, [(1500, 4300)])
    assert turn_metrics(kept, 1)["false_interrupt"] is False
    assert turn_metrics(dropped, 1)["false_interrupt"] is True

    stop = [_turn("q", 0, 1000), _turn("fix", 4000, 5500, stop=True)]
    m = turn_metrics(_record(stop, [(1500, 4400), (6000, 8000)]), 1)
    assert m["stop_ms"] == 400 and not m["stop_missed"]
    never = turn_metrics(_record(stop, [(1500, 10_000)]), 1)
    assert never["stop_ms"] is None and never["stop_missed"]


def test_cutoff_detection():
    t = [_turn("q", 0, 3000, gaps=[(1000, 2100)], no_cutoff=True)]
    talked = _record(t, [(1500, 2500)], text_log=[{"t_ms": 1500, "end_ms": 2500, "text": "Sorry?", "kind": "question"}])
    assert turn_metrics(talked, 0)["cutoff"] is True
    ended = _record(t, [], events=[{"t_ms": 1800, "kind": "turn_end"}])
    assert turn_metrics(ended, 0)["cutoff"] is True
    assert turn_metrics(_record(t, [(3500, 5000)]), 0)["cutoff"] is False


def test_ungrounded_numbers_and_aggregate():
    rec = _record([_turn("q", 0, 1000)], [(1200, 2000)],
                  text_log=[{"t_ms": 1200, "end_ms": 2000, "text": "Revenue was $96.2 billion, about 7 times", "kind": "answer"}],
                  events=[{"t_ms": 1100, "kind": "response", "text": "Revenue was $96.2 billion."}])
    assert ungrounded_numbers(rec) == ["7"]
    summary = aggregate([run_metrics(rec), {**run_metrics(rec), "arm": "other"}])
    assert set(summary) == {"arm", "other"} and summary["arm"]["ungrounded_numbers"] == 1


def test_spoken_and_rounded_figures_count_as_grounded():
    said = ("Revenue was thirty four point six billion, about 96 billion, EPS 2 dollars and 65 cents, "
            "for the year ending January twenty fifth, twenty twenty six, and 97 billion")
    rec = _record([_turn("q", 0, 1000)], [(1200, 2000)],
                  text_log=[{"t_ms": 1200, "end_ms": 2000, "text": said, "kind": "answer"}],
                  events=[{"t_ms": 1100, "kind": "response",
                           "text": "Revenue $34.6 billion, then $96.2 billion, EPS $2.65, year ending January 25, 2026."}])
    assert ungrounded_numbers(rec) == ["97"]


# ---------------------------------------------------------------- cost & budget
def test_cost_estimate_and_actuals():
    prices = Prices(live_usd_per_min=0.05, stt_usd_per_min=0.003)
    assert estimate(list(ARMS), 7, 3, FAKE, prices) == 0
    live = Providers(stt="openai", tts="cartesia", llm="rule", live="openai")
    assert estimate(["gpt_live"], 7, 1, live, prices) == pytest.approx(0.35)
    assert estimate(["baseline"], 1, 1, live, prices) == pytest.approx(15 / 60 * 0.003, abs=1e-4)
    c = run_cost({"live_usage_seconds": 30, "live_input_seconds": 45}, live, prices)
    assert c["openai_usd"] == pytest.approx(45 / 60 * 0.05, abs=1e-5)
    assert run_cost({"live_usage_seconds": 30}, FAKE, prices)["openai_usd"] == 0
    llm = run_cost({"llm_usage": {"prompt_tokens": 1_000_000, "completion_tokens": 0}},
                   Providers(llm="openai"), Prices(llm_usd_per_1m_in=0.4))
    assert llm["openai_usd"] == pytest.approx(0.4)


def test_prices_from_env(monkeypatch):
    monkeypatch.setenv("GPT_LIVE_USD_PER_MIN", "0.08")
    monkeypatch.setenv("USD_INR", "not-a-number")
    p = Prices.from_env()
    assert p.live_usd_per_min == 0.08 and p.usd_inr == Prices().usd_inr


def test_cli_refuses_unsafe_or_over_budget_runs(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    calls = []
    monkeypatch.setattr(runner, "run_all", lambda **kw: calls.append(kw))
    assert runner.main(["--arms", "nope"]) == 2
    assert runner.main(["--mode", "live", "--speed", "4", "--yes"]) == 2
    assert runner.main(["--mode", "live", "--audio", "synthetic", "--yes"]) == 2
    assert runner.main(["--mode", "live", "--arms", "gpt_live", "--max-usd", "0.01", "--yes"]) == 3
    monkeypatch.setattr("builtins.input", lambda _: "n")
    assert runner.main(["--mode", "live", "--arms", "gpt_live", "--scenarios", "simple_question"]) == 1
    assert calls == []  # nothing was ever started


async def test_budget_guard_stops_mid_run(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "run_cost", lambda *a, **k: {"openai_usd": 1.0, "cartesia_usd": 0.0, "tts_chars": 0})
    with pytest.raises(runner.BudgetExceeded):
        await runner.run_all(arms=["gpt_live"], scenarios=load_scenarios("missing_data,missing_data"), reps=1,
                             providers=FAKE, speed=0, audio="synthetic", out_dir=tmp_path, max_usd=0.5, wav=False,
                             log=lambda *_: None)
    assert len((tmp_path / "runs.jsonl").read_text().splitlines()) == 1
    assert "Stopped early" in (tmp_path / "report.md").read_text()


async def test_out_of_credit_provider_stops_run_and_is_not_scored(tmp_path, monkeypatch):
    real = runner.run_metrics

    def broke(rec):
        m = real(rec)
        m["errors"] = ["tts: Insufficient credits: This request requires approximately 52 credits"]
        return m

    monkeypatch.setattr(runner, "run_metrics", broke)
    with pytest.raises(runner.ProviderExhausted):
        await runner.run_all(arms=["baseline"], scenarios=load_scenarios("missing_data"), reps=2, providers=FAKE,
                             speed=0, audio="synthetic", out_dir=tmp_path, max_usd=1.0, wav=False,
                             log=lambda *_: None)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["meta"]["completed_runs"] == 0 and "out of credit" in summary["meta"]["aborted"]


# ---------------------------------------------------------------- end-to-end on simulated providers
@pytest.fixture(scope="module")
def e2e(tmp_path_factory):
    out = tmp_path_factory.mktemp("bench")
    res = asyncio.run(runner.run_all(arms=list(ARMS), scenarios=load_scenarios("all"), reps=1, providers=FAKE,
                                     speed=0, audio="synthetic", out_dir=out, max_usd=1.0, wav=True,
                                     log=lambda *_: None))
    by = {(r["scenario"], r["arm"]): r for r in res["results"]}
    turns = {(s, a, t["turn"]): t for (s, a), r in by.items() for t in r["turns"]}
    return out, res, by, turns


def test_e2e_runs_cleanly_and_writes_outputs(e2e):
    out, res, by, _ = e2e
    runs = len(load_scenarios("all")) * len(ARMS)
    assert len(by) == runs
    for r in by.values():
        assert not r["timed_out"] and r["errors"] == [] and r["ungrounded_numbers"] == []
    lines = (out / "runs.jsonl").read_text().splitlines()
    assert len(lines) == runs and all(json.loads(x)["record"]["turns"] for x in lines)
    assert json.loads((out / "summary.json").read_text())["meta"]["openai_usd"] == 0
    report = (out / "report.md").read_text()
    assert "| First audio p50 (ms) |" in report and "Offline simulation" in report
    assert len(list((out / "wav").glob("*.wav"))) == runs


def test_rescore_reproduces_saved_metrics(e2e):
    from benchmarks.rescore import rescore

    out, res, _, _ = e2e
    assert rescore(out) == res["summary"]


def test_e2e_enhanced_is_faster_than_baseline(e2e):
    _, _, _, t = e2e
    for scn in ("simple_question", "clarification"):
        tid = "q" if scn == "simple_question" else "pick"
        assert t[(scn, "enhanced", tid)]["first_audio_ms"] < t[(scn, "baseline", tid)]["first_audio_ms"]
        assert t[(scn, "enhanced", tid)]["answer_ms"] < t[(scn, "baseline", tid)]["answer_ms"]


def test_e2e_turn_taking_differences(e2e):
    _, _, _, t = e2e
    assert t[("pause_mid_turn", "baseline", "q")]["cutoff"] is True
    assert t[("pause_mid_turn", "enhanced", "q")]["cutoff"] is False
    assert t[("pause_mid_turn", "enhanced", "q")]["content_ok"]
    assert t[("backchannel_during_answer", "baseline", "bc")]["false_interrupt"] is True
    assert t[("backchannel_during_answer", "enhanced", "bc")]["false_interrupt"] is False
    assert not t[("echo_robustness", "baseline", "q")]["content_ok"]  # talks over itself, never finishes
    assert t[("echo_robustness", "enhanced", "q")]["content_ok"]


def test_e2e_every_arm_handles_correction_and_clarification(e2e):
    _, _, by, t = e2e
    for arm in ARMS:
        fix = t[("correction_interrupt", arm, "fix")]
        assert fix["content_ok"] and not fix["stop_missed"], (arm, fix)
        assert t[("clarification", arm, "q")]["content_ok"] and t[("clarification", arm, "pick")]["content_ok"]
        assert t[("missing_data", arm, "q")]["content_ok"]


def test_e2e_every_arm_calls_the_expected_tools_and_waits_for_a_yes(e2e):
    _, res, by, t = e2e
    for arm in ARMS:
        assert res["summary"][arm]["tool_recall"] == "11/11" and res["summary"][arm]["unexpected_writes"] == 0, arm
        assert t[("buy_and_confirm", arm, "order")]["content_ok"], arm  # read back, nothing bought yet
        assert t[("decline_order", arm, "no")]["content_ok"] and t[("frustrated_sell", arm, "q")]["content_ok"], arm
    calls = [c["tool"] for c in json.loads(next(
        x for x in (e2e[0] / "runs.jsonl").read_text().splitlines()
        if '"scenario": "buy_and_confirm", "arm": "gpt_live_tools"' in x))["record"]["stats"]["tool_calls"]]
    assert calls.index("place_order") < calls.index("confirm_order")


def test_tool_metrics_match_arguments_and_flag_unexpected_writes():
    from benchmarks.metrics import parse_tool_spec, tool_metrics

    assert parse_tool_spec("place_order(ticker=NVDA, side=buy, quantity=10)") == (
        "place_order", {"ticker": "NVDA", "side": "buy", "quantity": "10"})
    turns = [_turn("q", 0, 1000, tools=["place_order(ticker=NVDA, side=buy, quantity=10)", "get_portfolio"])]
    rec = _record(turns, [])
    rec.stats["tool_calls"] = [
        {"tool": "place_order", "arguments": {"ticker": "NVDA", "side": "buy", "quantity": 10.0}, "validation": "ok"},
        {"tool": "confirm_order", "arguments": {}, "validation": "ok"},
        {"tool": "get_portfolio", "arguments": "{}", "validation": "invalid_arguments"}]
    m = tool_metrics(rec)
    assert m["matched"] == 1 and m["missing"] == ["get_portfolio"] and m["rejected"] == 1
    assert m["unexpected_writes"] == ["confirm_order"] and not m["exact"]


def test_e2e_enhanced_truncates_history_on_interrupt(e2e):
    out, *_ = e2e
    rec = next(json.loads(x)["record"] for x in (out / "runs.jsonl").read_text().splitlines()
               if '"scenario": "correction_interrupt", "arm": "enhanced"' in x)
    kinds = [e["kind"] for e in rec["stats"]["events"]]
    assert "interrupt" in kinds and "history_truncated" in kinds
    assert kinds.index("history_truncated") < max(i for i, k in enumerate(kinds) if k == "response")


async def test_simulated_runs_are_deterministic(snapshot):
    scn = load_scenarios("correction_interrupt")[0]

    async def once(arm):
        clock, oracle = VirtualClock(), ScriptOracle()
        agent = build_agent(arm, providers=FAKE, clock=clock, oracle=oracle, snapshot=snapshot)
        rec = await run_scenario(scn, agent, clock=clock, oracle=oracle, voice=SyntheticVoice())
        return rec.agent_active, rec.text_log, run_metrics(rec)

    for arm in ARMS:
        assert await once(arm) == await once(arm)


async def test_trigger_timeout_is_recorded(snapshot):
    scn = scenario_from_dict({
        "id": "silent_agent_followup", "description": "follow-up waits for agent speech that never comes",
        "turns": [
            {"id": "a", "trigger": {"on": "start", "delay_ms": 200}, "segments": [{"text": "Mm-hmm."}]},
            {"id": "b", "trigger": {"on": "agent_speech_start", "delay_ms": 0, "timeout_ms": 2000},
             "segments": [{"text": "Tell me about Nvidia."}], "expect": {"mentions": ["NVIDIA"]}},
        ]})
    clock, oracle = VirtualClock(), ScriptOracle()
    agent = build_agent("enhanced", providers=FAKE, clock=clock, oracle=oracle, snapshot=snapshot)
    rec = await run_scenario(scn, agent, clock=clock, oracle=oracle, voice=SyntheticVoice())
    m = run_metrics(rec)
    assert rec.turns[1].trigger_timeout and m["turns"][1]["content_ok"] and not rec.timed_out



@pytest.mark.parametrize("arm", ["enhanced", "gpt_live"])
async def test_slow_research_after_filler_is_not_end_of_turn(snapshot, arm):
    # Live failure: filler, then ~8 s of real LLM calls; the harness ended the run during the silence.
    from benchmarks.arms import FakeTimings
    for scn in load_scenarios("simple_question,clarification"):
        clock, oracle = VirtualClock(), ScriptOracle()
        agent = build_agent(arm, providers=FAKE, clock=clock, oracle=oracle, snapshot=snapshot,
                            timings=FakeTimings(llm_delay_ms=3000))
        rec = await run_scenario(scn, agent, clock=clock, oracle=oracle, voice=SyntheticVoice())
        m = run_metrics(rec)
        assert not rec.timed_out and not m["errors"], (scn.id, m)
        assert all(t["content_ok"] for t in m["turns"]), (scn.id, m["turns"])
        assert m["turns"][-1]["answer_ms"] is not None, (scn.id, m["turns"])

# ---------------------------------------------------------------- preflight (no network)
def test_preflight_reports_missing_keys_and_inaccessible_models(monkeypatch):
    import httpx

    from benchmarks import preflight

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("GPT_LIVE_MODEL", "gpt-live-nope")
    monkeypatch.setenv("CARTESIA_API_KEY", "ck")
    monkeypatch.delenv("CARTESIA_VOICE_ID", raising=False)
    seen = []

    def handle(req):
        seen.append(str(req.url))
        if req.url.path.endswith("gpt-live-nope"):
            return httpx.Response(404, json={"error": {"message": "model not found"}})
        return httpx.Response(200, json={})

    env = {n: ok for n, ok, _ in preflight.check_env()}
    assert env == {"env OPENAI_API_KEY": True, "env CARTESIA_API_KEY": True, "env CARTESIA_VOICE_ID": False}
    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        remote = preflight.check_remote(client)
    assert [(n.split("=")[0], ok) for n, ok, _ in remote] == [
        ("OPENAI_LLM_MODEL", True), ("OPENAI_STT_MODEL", True), ("GPT_LIVE_MODEL", False)]
    assert "model not found" in remote[2][2] and not any("cartesia" in u for u in seen)


def test_load_env_strips_inline_comments_and_quotes(tmp_path, monkeypatch):
    from benchmarks.env import load_env
    f = tmp_path / ".env"
    f.write_text('A=gpt-4.1-mini            # pin it\nB="Name a@b.com" # who\nC=x#y\nexport D=\'q # not comment\'\n')
    for k in "ABCD":
        monkeypatch.setenv(k, "")  # registers restore so load_env changes do not leak
        monkeypatch.delenv(k)
    load_env(f)
    import os
    assert (os.environ["A"], os.environ["B"], os.environ["C"], os.environ["D"]) == \
        ("gpt-4.1-mini", "Name a@b.com", "x#y", "q # not comment")


def test_answer_start_requires_marker_on_previous_turn():
    base = {"id": "x", "description": "d", "turns": [
        {"id": "q", "segments": [{"text": "Tell me about Nvidia"}], "expect": {}},
        {"id": "bc", "segments": [{"text": "Mm-hmm."}], "trigger": {"on": "answer_start", "delay_ms": 500}}]}
    with pytest.raises(ValueError, match="answer_marker"):
        scenario_from_dict(base)
    base["turns"][0]["expect"]["answer_marker"] = "revenue"
    assert scenario_from_dict(base).turns[1].trigger.on == "answer_start"


def test_marker_audible_time_is_interpolated_within_segment():
    from backend.voice.playback import TextEvent
    from benchmarks.harness import _marker_audible_ms

    log = [TextEvent(1000, "Sure, one moment.", "filler", 2000),
           TextEvent(3000, "Nvidia is big. Its revenue grew.", "answer", 5000)]
    at = _marker_audible_ms(log, "revenue", 0, 10_000)
    assert 3000 < at < 5000  # mid-segment, not the segment start
    assert _marker_audible_ms(log, "revenue", 0, 3500) is None  # not yet spoken by t1
    live = [TextEvent(100, "Its ", "live"), TextEvent(400, "rev", "live"), TextEvent(600, "enue ", "live")]
    assert _marker_audible_ms(live, "revenue", 0, 10_000) == 600


def test_e2e_enhanced_speculates_and_speaks_one_unbroken_reply(e2e):
    out, _, by, _ = e2e
    recs = {(r["scenario"], r["arm"]): r["record"]
            for r in map(json.loads, (out / "runs.jsonl").read_text().splitlines())}

    def kinds(scn, arm="enhanced"):
        return [e["kind"] for e in recs[(scn, arm)]["stats"]["events"]]

    simple = kinds("simple_question")
    assert "speculation_adopted" in simple and "speculation_discarded" not in simple
    pause = kinds("pause_mid_turn")  # the probe on "Can you tell me about" must not become the answer
    assert pause.count("speculation_started") == 2 and "speculation_discarded" in pause
    assert by[("pause_mid_turn", "enhanced")]["turns"][0]["content_ok"]
    log = recs[("simple_question", "enhanced")]["text_log"]
    lead, *answer = log  # one lead-in, never a stack of canned openers, then the answer
    assert lead["kind"] == "ack" and not any(ch.isdigit() for ch in lead["text"]) and "instant_opener" not in simple
    assert answer and all(a["kind"] == "answer" for a in answer)
    for prev, nxt in itertools.pairwise(log):  # merged pieces play back to back, no silence between sentences
        assert nxt["t_ms"] - prev["end_ms"] < 100
    assert not any(k.startswith(("specul", "prefix")) for k in kinds("simple_question", "baseline"))


def test_cached_phrases_drop_tts_lead_in_silence():
    from backend.voice.audio import FRAME_BYTES, rms_db
    from backend.voice.cascade import CascadeAgent

    class PaddedTTS:  # real TTS clips open with a variable stretch of silence
        async def stream(self, text, style=None):
            yield bytes(FRAME_BYTES * 15)
            yield (b"\x00\x40" * (FRAME_BYTES // 2)) * 5

    agent = CascadeAgent.__new__(CascadeAgent)
    config = dataclasses.replace(ENHANCED, relay_prefix=True, instant_openers=("Okay.",))
    agent.config, agent.tts, agent.prefix_model, agent._cache = config, PaddedTTS(), object(), {}
    asyncio.run(agent.warm_phrases())
    clip = agent._cache["opener:Okay."]
    assert len(clip) == FRAME_BYTES * 5 and rms_db(clip[:FRAME_BYTES]) > -50


async def test_a_long_backchannel_pauses_the_answer_then_it_resumes(snapshot):
    # Live failure: a 720 ms "mhm, okay" crossed the 700 ms gate, flushed the answer and it never came back.
    scn = scenario_from_dict({"id": "long_backchannel", "description": "a backchannel longer than the gate", "turns": [
        {"id": "q", "trigger": {"on": "start", "delay_ms": 600}, "segments": [{"text": "Is Apple a buy?"}],
         "expect": {"mentions": ["Apple"], "answer_marker": "revenue"}},
        {"id": "bc", "trigger": {"on": "answer_start", "delay_ms": 1500, "timeout_ms": 45000},
         "segments": [{"text": "Mm-hmm, okay."}], "expect": {"keep_talking": True}}]})
    clock, oracle = VirtualClock(), ScriptOracle()
    agent = build_agent("enhanced", providers=FAKE, clock=clock, oracle=oracle, snapshot=snapshot)
    rec = await run_scenario(scn, agent, clock=clock, oracle=oracle, voice=SyntheticVoice())
    m = run_metrics(rec)
    assert m["turns"][0]["content_ok"] and m["turns"][1]["false_interrupt"] is False
    assert any(e.kind == "barge_in_hold" for e in agent.events)


async def test_words_the_callers_voice_could_not_hold_are_background_speech(snapshot):
    # Live failure: a TV across the room ("The weather. Stay warm, Louis.") was transcribed from 260 ms of
    # detected voice and answered as if the caller had said it.
    async def heard(text):
        return text

    agent = build_agent("enhanced", providers=FAKE, clock=VirtualClock(), oracle=ScriptOracle(), snapshot=snapshot)
    await agent._finish_turn([asyncio.ensure_future(heard("The weather. Stay warm, Louis."))], False, voiced_ms=260)
    await agent._finish_turn([asyncio.ensure_future(heard("Buy two shares of AMD."))], False, voiced_ms=1460)
    kinds = [e.data["utterance"] for e in agent.events if e.kind == "transcript"]
    assert kinds == ["empty", "substantive"]


class _RecordingSTT:
    def __init__(self):
        self.sent: list[float] = []

    def send(self, frame, t_ms):
        self.sent.append(t_ms)

    async def commit(self):
        return ""

    def clear(self):
        pass


async def test_a_short_first_word_before_the_onset_reaches_stt_once(snapshot):
    # Live failure: "Buy ... Nvidia shares" was heard as "Nvidia." because the short "buy" ended before the
    # voice onset and fell outside the pre-roll.
    from backend.voice.audio import SAMPLE_RATE, speech_like

    agent = build_agent("enhanced", providers=FAKE, clock=VirtualClock(), oracle=ScriptOracle(), snapshot=snapshot)
    agent.stt = stt = _RecordingSTT()
    frame = 20
    silence = bytes(SAMPLE_RATE * 2 * frame // 1000)

    def push(audio, start):
        for i, t in enumerate(range(start, start + len(audio) * 1000 // (SAMPLE_RATE * 2), frame)):
            agent.push_input(audio[i * len(silence):(i + 1) * len(silence)], t)

    push(silence * 25, 0)
    push(speech_like(80), 500)  # "buy": too short for an onset
    push(silence * 12, 580)
    push(speech_like(600, seed=1), 820)  # "Nvidia shares"
    assert agent._tracker.in_speech and any(500 <= t < 580 for t in stt.sent)

    agent._commit()
    sent = len(stt.sent)
    push(silence * 5, 1420)
    agent._stt_open = False
    push(speech_like(200, seed=2), 1520)  # speech resumes after a probe commit
    assert min(stt.sent[sent:]) > 1400  # the committed words are not sent again
