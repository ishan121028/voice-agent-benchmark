"""LangGraph research workflow: RESOLVE_COMPANY -> FETCH_EVIDENCE -> SYNTHESIZE -> RESPOND.

The LLM proposes tool calls and drafts answers. This graph owns state, validates every proposal,
runs tools through the JobManager, and refuses answers that are not grounded in fetched evidence.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Awaitable, Callable, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from .answers import (compose_alerts, compose_comparison, compose_from_evidence, compose_movers, compose_order,
                      compose_orders, compose_portfolio, compose_valuation, compose_watchlist, pick_comparable)
from .evidence import Evidence
from .grounding import CITATION, SentenceGate, check_answer
from .jobs import JobFailedError, JobManager
from .llm import SYSTEM_PROMPT, VALIDATOR_PREFIX, ReasoningLLM, ToolCall
from . import paralinguistics
from .policy import Rejection, validate_tool_call
from .tools import EvidenceListResult, FetchEvidenceResult, ResolveCompanyArgs, ResolveCompanyResult, ToolSpec
from .trace import Tracer

Phase = Literal["RESOLVE_COMPANY", "FETCH_EVIDENCE", "SYNTHESIZE", "RESPOND"]
MAX_LLM_CALLS_PER_TURN = 6
MAX_ANSWER_ATTEMPTS = 2


class ResearchState(TypedDict, total=False):
    session_id: str
    revision: int
    user_text: str
    phase: Phase
    history: list[dict[str, Any]]
    scratch: list[dict[str, Any]]
    resolved: dict[str, dict[str, str]]
    company: dict[str, str] | None
    evidence: dict[str, dict[str, Any]]
    stale_ids: list[str]
    llm_calls: int
    tool_calls: int
    answer_attempts: int
    response: dict[str, Any] | None
    voice_cues: str | None  # how the user sounded this turn, e.g. "speaking fast; sounds frustrated"
    preamble_spoken: bool  # a streamed tool-call preamble was voiced this turn
    opener_spoken: bool  # the voice layer speaks its own opening line (fast prefix); skip preambles and acks
    streamed: list[str] | None  # sentences of the latest draft already voiced (streaming only)
    stream_failed: bool  # the latest draft had a sentence that failed grounding mid-stream
    attributes: dict[str, str] | None  # serialized paralinguistic prediction for this turn: {user, reply}
    continues_previous: bool  # this utterance completes the previous one, which got no reply: replace it
    named: list[str]  # "Tesla is TSLA" for companies named in this utterance


ACCOUNT_COMPOSERS: dict[str, Callable[[dict, str], str]] = {
    "place_order": lambda r, n: compose_order(r, n),
    "confirm_order": lambda r, n: compose_order(r, n),
    "cancel_order": lambda r, n: compose_order(r, n),
    "list_orders": lambda r, n: compose_orders(r),
    "get_portfolio": lambda r, n: compose_portfolio(r),
    "get_watchlist": lambda r, n: compose_watchlist(r),
    "update_watchlist": lambda r, n: compose_watchlist(r),
    "set_price_alert": lambda r, n: compose_alerts(r, n),
    "get_valuation": lambda r, n: compose_valuation(n, r),
    "get_market_movers": lambda r, n: compose_movers(r),
}

@dataclass
class WorkflowDeps:
    llm: ReasoningLLM
    tools: dict[str, ToolSpec]
    jobs: JobManager
    tracer: Tracer
    today: date
    on_event: Callable[[str, dict[str, Any]], None] = field(default=lambda _t, _p: None)
    # Stream drafts sentence by sentence through a grounding gate, emitting ("say", {revision, text}) events.
    stream: bool = False
    # ParalinGPT-style tags: the model predicts the user's state and its reply style before each message.
    paralinguistic: bool = False
    memory_prompt: Callable[[], str | None] | None = None  # long-term memory about the user, recalled every turn
    on_turn_start: Callable[[str], None] | None = None  # e.g. the paper account tracks turns to own order confirmation
    # A plain yes or no to a pending order goes straight to confirm_order / cancel_order: a trade should not hinge
    # on the model reading a one-word reply right, and it saves an LLM round trip.
    order_reply_tool: Callable[[str], str | None] | None = None
    # Companies named outright in the utterance, linked before the model runs so it can skip resolve_company.
    mentions: Callable[[str], Awaitable[list[Any]]] | None = None


ORDER_TOOLS = ("place_order", "confirm_order", "cancel_order")
_TICKER_ARG = re.compile(r"^[A-Z][A-Z.\-]{0,5}$")


def _tickers_in(arguments: str) -> list[str]:
    try:
        raw = json.loads(arguments or "{}")
    except json.JSONDecodeError:
        return []
    if not isinstance(raw, dict):
        return []
    found = [raw.get("ticker"), *(raw.get("tickers") or [])]
    return [t for t in found if isinstance(t, str) and _TICKER_ARG.match(t)]


SAY_ARG = "say"
_SAY = {"type": "string", "description": (
    "The few words you say to the caller while this runs, like a person on the phone, at most eight words and "
    "addressing them as \"you\" (\"Let me see how Apple stacks up against Nvidia.\", \"Sure, let's see how Tesla's "
    "doing.\", \"Okay, pulling up your watchlist.\"). When you make several calls, the first one's line covers the "
    "whole request and names every company in it. No figures or jargon, and vary it from turn to turn.")}


def _with_spoken_line(spec: Any) -> dict[str, Any]:
    """Vapi-style spoken preamble as a required argument: gpt-4.1-mini almost never writes text next to its tool
    calls, so a line asked for in the prompt was never said and the caller heard a fixed template instead."""
    schema = spec.openai_schema()
    if spec.ack and spec.name not in ORDER_TOOLS:  # order tools keep a fixed line: nothing is said before the broker
        params = schema["function"]["parameters"]
        params["properties"] = {SAY_ARG: _SAY, **params.get("properties", {})}
        params["required"] = [SAY_ARG, *params.get("required", [])]
    return schema


def _spoken_line(arguments: str) -> str:
    try:
        raw = json.loads(arguments or "{}")
    except json.JSONDecodeError:
        return ""
    return _clean_say(raw.get(SAY_ARG) if isinstance(raw, dict) else None)


def _clean_say(text: Any) -> str:
    if not isinstance(text, str):
        return ""
    text = " ".join(text.split())
    # Figures are only said once grounded in evidence, and a long line is no longer a quick lead-in.
    return "" if not text or re.search(r"\d", text) or len(text.split()) > 14 else text


def build_workflow(deps: WorkflowDeps, checkpointer: Any = None):
    tracer, jobs = deps.tracer, deps.jobs
    tool_schemas = [_with_spoken_line(t) for t in deps.tools.values()]

    def emit(state: ResearchState, type_: str, **fields: Any) -> None:
        tracer.emit(type_, session_id=state["session_id"], revision=state["revision"], **fields)

    def transition(state: ResearchState, to: Phase) -> Phase:
        if state.get("phase") != to:
            emit(state, "fsm_transition", from_phase=state.get("phase"), to_phase=to)
        return to

    async def start_turn(state: ResearchState) -> dict[str, Any]:
        emit(state, "turn_started", user_text=state["user_text"])
        if deps.on_turn_start is not None:
            deps.on_turn_start(state["user_text"])
        history = list(state.get("history", []))
        if state.get("continues_previous") and history and history[-1]["role"] == "user":
            history.pop()  # the user_text already includes it
        history.append({"role": "user", "content": state["user_text"], "revision": state["revision"]})
        resolved = dict(state.get("resolved", {}))
        named: list[str] = []
        if deps.mentions is not None:
            try:
                found = await deps.mentions(state["user_text"])
            except Exception:  # noqa: BLE001 - linking is a shortcut; resolve_company still works without it
                found = []
            for c in found:
                resolved.setdefault(c.ticker, c.model_dump())
                named.append(f"{c.name} is {c.ticker}")
            if named:
                emit(state, "companies_named", named=named)
        return {"named": named,
            "history": history, "scratch": [], "llm_calls": 0, "tool_calls": 0, "answer_attempts": 0,
            "response": None, "phase": transition({**state, "phase": None}, "RESOLVE_COMPANY"),
            "resolved": resolved, "evidence": state.get("evidence", {}),
            "stale_ids": state.get("stale_ids", []), "company": state.get("company"),
            "voice_cues": state.get("voice_cues"), "preamble_spoken": bool(state.get("opener_spoken")),
            "opener_spoken": bool(state.get("opener_spoken")), "streamed": None, "stream_failed": False,
            "attributes": None,
        }

    def history_content(m: dict[str, Any]) -> str:
        """Earlier replies keep their paralinguistic tag, so the model conditions on the dialogue's attributes."""
        attrs = m.get("attributes")
        if deps.paralinguistic and attrs and m["role"] == "assistant":
            return f"{paralinguistics.Attributes(**attrs).tag()} {m['content']}"
        return m["content"]

    def context_message(state: ResearchState) -> dict[str, str]:
        resolved = ", ".join(f"{t} ({c['name']})" for t, c in state["resolved"].items()) or "none"
        content = f"Today's date: {deps.today.isoformat()}. Companies resolved this session: {resolved}."
        if state.get("named"):
            content += f" Named in this message: {'; '.join(state['named'])}; use these tickers directly."
        if state.get("voice_cues"):
            content += f" How the user sounded this turn: {state['voice_cues']}."
        if state.get("opener_spoken"):
            content += (" A short opening line has already been spoken to the user this turn: call tools without"
                        " a preamble and start the answer directly with the headline.")
        memory = deps.memory_prompt() if deps.memory_prompt else None
        if memory:
            content += " " + memory
        return {"role": "system", "content": content}

    async def reason(state: ResearchState) -> Command:
        if state["llm_calls"] >= MAX_LLM_CALLS_PER_TURN:
            emit(state, "llm_budget_exceeded", llm_calls=state["llm_calls"])
            return Command(goto="fallback")
        direct = deps.order_reply_tool(state["user_text"]) if deps.order_reply_tool and not state["scratch"] else None
        if direct in deps.tools:
            emit(state, "direct_order_reply", tool=direct)
            call = {"id": f"direct-{state['revision']}", "type": "function", "function": {"name": direct, "arguments": "{}"}}
            return Command(goto="tools", update={"scratch": [{"role": "assistant", "content": None, "tool_calls": [call]}]})
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            *([{"role": "system", "content": paralinguistics.PROMPT}] if deps.paralinguistic else []),
            context_message(state),
            *({"role": m["role"], "content": history_content(m)} for m in state["history"]),
            *state["scratch"],
        ]
        seen: list[paralinguistics.Attributes] = []

        def on_attributes(attrs: paralinguistics.Attributes) -> None:
            seen.append(attrs)
            deps.on_event("tone", {"session_id": state["session_id"], "revision": state["revision"],
                                   "user": attrs.user, "reply": attrs.reply, "intensity": attrs.intensity})

        gate = None
        # A retry after a rejected draft is not streamed: the user already heard any preamble from the first try.
        if deps.stream and not state["answer_attempts"]:
            known = {k: Evidence.model_validate(v) for k, v in state["evidence"].items()}
            gate = SentenceGate(known, lambda text: deps.on_event("say", {"session_id": state["session_id"], "revision": state["revision"], "text": text}))
            feed = gate.feed
            stripper = None
            if deps.paralinguistic:
                stripper = paralinguistics.TagStripper(gate.feed, on_attributes)
                feed = stripper.feed
            early: list[str] = []

            def on_say(text: str) -> None:
                # The lead-in plays the moment the model has written it, not after every tool call is generated.
                line = _clean_say(text)
                if line and not state.get("preamble_spoken"):
                    early.append(line)
                    deps.on_event("ack", {"session_id": state["session_id"], "revision": state["revision"],
                                          "text": line})

            if getattr(deps.llm, "streams_say", False):
                resp = await deps.llm.complete(messages, tool_schemas, on_text=feed, on_say=on_say,
                                               say_veto=ORDER_TOOLS)
            elif getattr(deps.llm, "streams", False):
                resp = await deps.llm.complete(messages, tool_schemas, on_text=feed)
            else:
                resp = await deps.llm.complete(messages, tool_schemas)
                feed(resp.content or "")
            if stripper is not None:
                stripper.finish()
            # A held-back tool-call preamble is dropped when an opener was already spoken, and before order tools:
            # "Cancelling that now" must not be said before the broker has answered.
            if not (resp.tool_calls and (state.get("opener_spoken")
                                         or any(c.name in ORDER_TOOLS for c in resp.tool_calls))):
                gate.finish()
        else:
            resp = await deps.llm.complete(messages, tool_schemas)
        attrs = None
        if deps.paralinguistic:
            attrs, resp.content = paralinguistics.parse(resp.content)
            if attrs is not None and not seen:
                on_attributes(attrs)
            attrs = seen[-1] if seen else attrs
        emit(state, "llm_call", model=resp.model, latency_ms=round(resp.latency_ms, 1), usage=resp.usage,
             first_token_ms=None if resp.first_token_ms is None else round(resp.first_token_ms, 1),
             streamed=None if gate is None else len(gate.spoken),
             tool_calls=[{"name": c.name, "arguments": c.arguments} for c in resp.tool_calls], draft=resp.content)
        assistant: dict[str, Any] = {"role": "assistant", "content": resp.content}
        if resp.tool_calls:
            assistant["tool_calls"] = [
                {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
                for c in resp.tool_calls
            ]
        update: dict[str, Any] = {"scratch": [*state["scratch"], assistant], "llm_calls": state["llm_calls"] + 1}
        if attrs is not None:
            update["attributes"] = {"user": attrs.user, "reply": attrs.reply, "intensity": attrs.intensity}
            emit(state, "paralinguistics", user=attrs.user, reply=attrs.reply)
        if gate is None and deps.stream:
            update["streamed"] = None
        if gate is not None:
            if resp.tool_calls:
                update["preamble_spoken"] = state.get("preamble_spoken", False) or bool(gate.spoken or early)
            else:
                update["streamed"], update["stream_failed"] = gate.spoken, gate.failed
        if resp.tool_calls:
            return Command(goto="tools", update=update)
        if not (resp.content or "").strip():
            return Command(goto="fallback", update=update)
        return Command(goto="check_answer", update=update)

    async def tools(state: ResearchState) -> Command:
        calls = [ToolCall(id=c["id"], name=c["function"]["name"], arguments=c["function"]["arguments"])
                 for c in state["scratch"][-1]["tool_calls"]]
        resolved = dict(state["resolved"])
        evidence = dict(state["evidence"])
        stale_ids = list(state["stale_ids"])
        company, phase, count = state.get("company"), state["phase"], state["tool_calls"]
        scratch = list(state["scratch"])
        for call in calls:
            for ticker in _tickers_in(call.arguments):
                if ticker not in resolved and "resolve_company" in deps.tools:
                    found = await _resolve_exact(ticker)
                    if found is not None:
                        resolved[ticker] = found
                        company = found
                        emit(state, "ticker_resolved", ticker=ticker, name=found["name"])
        ack = None if state.get("preamble_spoken") else _ack_for(calls, resolved)
        if ack:
            deps.on_event("ack", {"session_id": state["session_id"], "revision": state["revision"], "text": ack})

        for call in calls:
            known = {k: Evidence.model_validate(v) for k, v in evidence.items()}
            checked = validate_tool_call(call, deps.tools, resolved_tickers=set(resolved), tool_calls_this_turn=count,
                                         known_evidence=known)
            count += 1
            if isinstance(checked, Rejection):
                emit(state, "tool_proposal", tool=call.name, arguments=call.arguments, validation=checked.code,
                     message=checked.message)
                content: dict[str, Any] = {"tool": call.name, "error": checked.code, "message": checked.message}
                scratch.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(content)})
                continue
            emit(state, "tool_proposal", tool=call.name, arguments=checked.model_dump(), validation="ok")
            spec = deps.tools[call.name]
            try:
                job = await jobs.run(
                    state["session_id"], state["revision"], call.name, checked.model_dump(mode="json"),
                    lambda spec=spec, args=checked, known=known: spec.run(args, known),
                    idempotency_key=f"{state['revision']}:{call.id}",
                )
            except JobFailedError as exc:
                content = {"tool": call.name, "error": "retrieval_failed", "message": str(exc),
                           "request_id": exc.job.request_id}
                scratch.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(content)})
                continue

            result = job.result
            if isinstance(result, ResolveCompanyResult) and result.status == "resolved":
                company = result.candidates[0].model_dump()
                resolved[company["ticker"]] = company
                phase = transition({**state, "phase": phase}, "FETCH_EVIDENCE")
            elif isinstance(result, EvidenceListResult | FetchEvidenceResult):
                evidence.update({e.id: e.model_dump(mode="json") for e in result.evidence})
                stale_ids = sorted(set(stale_ids) | set(result.stale))
                phase = transition({**state, "phase": phase}, "SYNTHESIZE")
            content = {"tool": call.name, "request_id": job.request_id, **result.model_dump(mode="json")}
            scratch.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(content)})

        update = {"scratch": scratch, "resolved": resolved, "evidence": evidence, "stale_ids": stale_ids,
                  "company": company, "phase": phase, "tool_calls": count,
                  "preamble_spoken": bool(state.get("preamble_spoken") or ack)}
        reply = order_reply({**state, **update}, len(calls))
        if reply is not None:
            return Command(goto="respond", update={**update, "response": reply})
        return Command(goto="reason", update=update)

    def _ack_for(calls: list[Any], resolved: dict[str, Any]) -> str:
        """One lead-in per turn, covering every call: the model's own line, else the first tool's template."""
        acking = [c for c in calls if c.name in deps.tools and deps.tools[c.name].ack]
        if not acking:
            return ""
        if not any(c.name in ORDER_TOOLS for c in calls):
            line = next((t for t in map(_spoken_line, (c.arguments for c in acking)) if t), "")
            if line:
                return line
        names = list(dict.fromkeys(resolved[t]["name"].rstrip(".") for c in acking for t in _tickers_in(c.arguments)
                                   if t in resolved))
        template = deps.tools[acking[0].name].ack or ""
        if "{" not in template:
            return template
        if len(names) > 1:
            return f"Comparing {' and '.join(names)}."
        return template.format(name=names[0], names=names[0]) if names else ""

    async def _resolve_exact(ticker: str) -> dict[str, Any] | None:
        try:
            result = await deps.tools["resolve_company"].run(ResolveCompanyArgs(query=ticker), {})
        except Exception:  # noqa: BLE001 - the validator then asks the model to resolve it
            return None
        if isinstance(result, ResolveCompanyResult) and result.status == "resolved" \
                and result.candidates[0].ticker == ticker:
            return result.candidates[0].model_dump()
        return None

    def order_reply(state: ResearchState, n_calls: int) -> dict[str, Any] | None:
        """Place, confirm and cancel replies are read back from a fixed template, not a second LLM call: faster,
        and the user hears exactly what will trade. Anything else (errors, several tools) goes back to the model."""
        msgs = [json.loads(m["content"]) for m in state["scratch"][-n_calls:] if m.get("role") == "tool"]
        acted = [r for r in msgs if r.get("tool") != "resolve_company"]
        if len(acted) != 1 or acted[0].get("tool") not in ORDER_TOOLS or "error" in acted[0]:
            return None
        account = account_fallback(state)
        if account is None:
            return None
        text, known = account
        report = check_answer(text, known)
        if not report.ok:
            return None
        emit(state, "template_reply", tool=acted[0]["tool"])
        return {"text": text, "spoken_text": report.spoken_text, "cited_ids": report.cited_ids, "source": "template"}

    def check_draft(state: ResearchState) -> Command:
        draft = state["scratch"][-1]["content"]
        known = {k: Evidence.model_validate(v) for k, v in state["evidence"].items()}
        streamed = state.get("streamed")
        if streamed is not None and (not state.get("stream_failed") or any(CITATION.search(x) for x in streamed)):
            # Already voiced. If grounding failed mid-stream, the answer ends at the last verified sentence.
            text = " ".join(streamed)
            report = check_answer(text, known)
            partial = bool(state.get("stream_failed"))
            emit(state, "grounding_check", ok=report.ok, errors=report.errors, cited_ids=report.cited_ids,
                 streamed=True, truncated=partial)
            return Command(goto="respond", update={"response": {
                "text": text, "spoken_text": report.spoken_text, "cited_ids": report.cited_ids,
                "source": "llm_partial" if partial else "llm", "already_spoken": True,
            }})
        report = check_answer(draft, known)
        emit(state, "grounding_check", ok=report.ok, errors=report.errors, cited_ids=report.cited_ids)
        if report.ok:
            return Command(goto="respond", update={"response": {
                "text": draft, "spoken_text": report.spoken_text, "cited_ids": report.cited_ids, "source": "llm",
            }})
        attempts = state["answer_attempts"] + 1
        if attempts >= MAX_ANSWER_ATTEMPTS:
            return Command(goto="fallback", update={"answer_attempts": attempts})
        feedback = {"role": "user", "content": f"{VALIDATOR_PREFIX} Your answer failed grounding checks: "
                    + "; ".join(report.errors) + ". Rewrite it following the grounding rules: end every sentence that has a "
                    "figure or date with the evidence ID(s) it came from, copied exactly from the tool results, e.g. "
                    "\"It closed at $150.57 on December 3, 2026 [NVDA-close-D-2026-12-03].\" The user never hears "
                    "this check, so don't apologize."}
        if streamed:
            feedback["content"] += (f" They already heard: \"{' '.join(streamed)}\". Continue straight on from there "
                                    "without repeating it.")
        return Command(goto="reason", update={"answer_attempts": attempts, "scratch": [*state["scratch"], feedback]})

    def account_fallback(state: ResearchState) -> tuple[str, dict[str, Evidence]] | None:
        """A grounded template reply for the turn's latest trading, account or market tool, if it was one."""
        company = state.get("company")
        for m in reversed(state["scratch"]):
            if m.get("role") != "tool":
                continue
            result = json.loads(m["content"])
            tool = result.get("tool")
            if tool == "resolve_company":
                continue
            if tool not in ACCOUNT_COMPOSERS or "error" in result:
                return None
            ticker = (result.get("order") or {}).get("ticker") or result.get("ticker")
            name = (state["resolved"].get(ticker, {}).get("name") if ticker else None) or (
                company["name"] if company else ticker or "that company")
            text = ACCOUNT_COMPOSERS[tool](result, name)
            known = {e.id: e for e in (Evidence.model_validate(x) for x in result.get("evidence", []))}
            return text, known
        return None

    def fallback(state: ResearchState) -> dict[str, Any]:
        company = state.get("company")
        account = account_fallback(state)
        if account is not None:
            text, known = account
            report = check_answer(text, known)
            emit(state, "fallback_used", grounded=report.ok)
            return {"response": {"text": text, "spoken_text": report.spoken_text, "cited_ids": report.cited_ids,
                                 "source": "fallback"}}
        this_turn = list(dict.fromkeys(e["id"] for m in state["scratch"] if m.get("role") == "tool"
                                       for e in json.loads(m["content"]).get("evidence", [])))
        turn_ev = [Evidence.model_validate(state["evidence"][i]) for i in this_turn if i in state["evidence"]]
        compared = {e.ticker for e in turn_ev if not e.derived_from}
        if len(compared) >= 2:
            # A comparison: answer about every company fetched this turn, not just the last one resolved.
            metric = next(e.metric for e in turn_ev if not e.derived_from)
            by_ticker = {t: [e for e in turn_ev if e.ticker == t and not e.derived_from] for t in sorted(compared)}
            picked = pick_comparable(by_ticker, metric)
            names = {t: state["resolved"].get(t, {}).get("name", t) for t in by_ticker}
            usable = {e.id for e in picked.values() if e}
            ratio = next((e for e in turn_ev if e.unit == "ratio" and set(e.derived_from) <= usable), None)
            text = compose_comparison(metric, names, picked, ratio)
            known = {e.id: e for e in turn_ev}
        else:
            # Only what was fetched for this question; never re-read an earlier company's figures.
            ticker_ev = [e for e in turn_ev if company and e.ticker == company["ticker"]]
            if ticker_ev:
                text = compose_from_evidence(company["name"], ticker_ev, state["stale_ids"])
            else:
                text = "Sorry, I didn't catch that. Could you say it again?"
            known = {e.id: e for e in ticker_ev}
        report = check_answer(text, known)
        emit(state, "fallback_used", grounded=report.ok)
        return {"response": {"text": text, "spoken_text": report.spoken_text, "cited_ids": report.cited_ids,
                             "source": "fallback"}}

    def respond(state: ResearchState) -> dict[str, Any]:
        resp = dict(state["response"] or {})
        resp["status"] = "answer" if resp["cited_ids"] else "question" if resp["spoken_text"].rstrip().endswith("?") else "info"
        resp["citations"] = [state["evidence"][i] for i in resp["cited_ids"] if i in state["evidence"]]
        resp["revision"] = state["revision"]
        emit(state, "turn_response", status=resp["status"], source=resp["source"], spoken_text=resp["spoken_text"],
             cited_ids=resp["cited_ids"], llm_calls=state["llm_calls"], tool_calls=state["tool_calls"])
        entry = {"role": "assistant", "content": resp["spoken_text"], "revision": state["revision"]}
        if state.get("attributes"):
            resp["tone"] = entry["attributes"] = state["attributes"]
        history = [*state["history"], entry]
        return {"response": resp, "history": history, "phase": transition(state, "RESPOND")}

    graph = StateGraph(ResearchState)
    graph.add_node("start_turn", start_turn)
    graph.add_node("reason", reason, destinations=("tools", "check_answer", "fallback"))
    graph.add_node("tools", tools, destinations=("reason", "respond"))
    graph.add_node("check_answer", check_draft, destinations=("respond", "reason", "fallback"))
    graph.add_node("fallback", fallback)
    graph.add_node("respond", respond)
    graph.add_edge(START, "start_turn")
    graph.add_edge("start_turn", "reason")
    graph.add_edge("fallback", "respond")
    graph.add_edge("respond", END)
    return graph.compile(checkpointer=checkpointer)
