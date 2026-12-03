"""Reasoning-LLM adapters. The LLM proposes tool calls and drafts answers; it never executes tools."""

from __future__ import annotations

import json
import os
import time
import uuid
from typing import Any, Callable, Protocol

from pydantic import BaseModel, Field

from .answers import compose_summary
from .evidence import Evidence

VALIDATOR_PREFIX = "[validator]"

SYSTEM_PROMPT = """You are a voice research assistant for US-listed public companies. Your words are spoken aloud.

Workflow for each request:
1. Call resolve_company with the company the user named. If the result is ambiguous or not found, ask one short clarifying question and stop.
2. Call fetch_evidence for the resolved ticker.
3. Answer in at most 90 words of plain, conversational sentences. No lists, markdown or symbols other than $ and %.

Grounding rules:
- Every sentence that contains a figure or a date must end with the exact evidence ID(s) in square brackets, e.g. "Revenue was $215.9 billion [NVDA-revenue-A-2026-01-25]."
- Only state figures and dates that appear in the evidence. Round money to one decimal place in billions or millions. Write dates like "January 25, 2026". Spell out other counts in words.
- If evidence is stale or missing, say so plainly. Never estimate or fill in numbers. You have no share price data.
- Separate sourced facts from opinion: introduce your view with "My read:". Give the strongest point on each side and what would change your view.
- Never tell the user to buy, sell or hold anything.
- If a tool reports a retrieval failure, say what is missing and offer to retry."""


class ToolCall(BaseModel):
    id: str
    name: str
    arguments: str  # raw JSON from the model; validated by policy before execution


class LLMResponse(BaseModel):
    model: str
    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: dict[str, int] = Field(default_factory=dict)
    latency_ms: float = 0.0


class ReasoningLLM(Protocol):
    model: str

    async def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse: ...


def tool_call(name: str, **arguments: Any) -> ToolCall:
    return ToolCall(id=f"call_{uuid.uuid4().hex[:8]}", name=name, arguments=json.dumps(arguments))


class ScriptedLLM:
    """Replays canned responses (or callables over the message list) for adversarial tests."""

    model = "scripted"

    def __init__(self, steps: list[LLMResponse | Callable[[list[dict[str, Any]]], LLMResponse]]) -> None:
        self.steps = list(steps)
        self.calls: list[list[dict[str, Any]]] = []

    async def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse:
        self.calls.append(messages)
        if not self.steps:
            raise RuntimeError("ScriptedLLM ran out of steps")
        step = self.steps.pop(0)
        return step(messages) if callable(step) else step


class RuleBasedLLM:
    """Deterministic offline stand-in so the full pipeline runs without spending API credits."""

    model = "rule-based-v1"

    async def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse:
        turn_start = max(
            i for i, m in enumerate(messages)
            if m["role"] == "user" and not str(m.get("content", "")).startswith(VALIDATOR_PREFIX)
        )
        user_text = messages[turn_start]["content"]
        results = [json.loads(m["content"]) for m in messages[turn_start:] if m["role"] == "tool"]
        resolved = next((r for r in results if r.get("tool") == "resolve_company"), None)
        fetched = next((r for r in results if r.get("tool") == "fetch_evidence"), None)

        def say(text: str) -> LLMResponse:
            return LLMResponse(model=self.model, content=text)

        if resolved is None:
            return LLMResponse(model=self.model, tool_calls=[tool_call("resolve_company", query=user_text)])
        if "error" in resolved:
            return say("Sorry, I couldn't look that company up. Which company did you mean?")
        candidates = resolved["candidates"]
        if resolved["status"] == "not_found":
            return say("I couldn't match that to a US-listed company. Which company would you like me to look at?")
        if resolved["status"] == "ambiguous":
            options = " or ".join(f"{c['name']}, ticker {' '.join(c['ticker'])}" for c in candidates)
            return say(f"Just to check, did you mean {options}?")
        company = candidates[0]
        if fetched is None:
            return LLMResponse(model=self.model, tool_calls=[tool_call("fetch_evidence", ticker=company["ticker"])])
        if "error" in fetched:
            return say(f"I couldn't retrieve {company['name']}'s filings just now. Would you like me to try again?")
        evidence = [Evidence.model_validate(e) for e in fetched["evidence"]]
        return say(compose_summary(company["name"], evidence, fetched.get("stale", [])))


class OpenAIChatLLM:
    """OpenAI Chat Completions with tool calling. Model ID is configurable and recorded on every call."""

    def __init__(self, model: str | None = None, *, timeout_s: float = 20.0) -> None:
        from openai import AsyncOpenAI

        self.model = model or os.environ.get("OPENAI_LLM_MODEL", "gpt-4.1-mini")
        self.client = AsyncOpenAI(timeout=timeout_s, max_retries=1)

    async def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse:
        started = time.perf_counter()
        resp = await self.client.chat.completions.create(model=self.model, messages=messages, tools=tools)
        msg = resp.choices[0].message
        usage = resp.usage.model_dump(exclude_none=True) if resp.usage else {}
        return LLMResponse(
            model=resp.model,
            content=msg.content,
            tool_calls=[
                ToolCall(id=c.id, name=c.function.name, arguments=c.function.arguments)
                for c in (msg.tool_calls or [])
                if c.type == "function"
            ],
            usage={k: v for k, v in usage.items() if isinstance(v, int)},
            latency_ms=(time.perf_counter() - started) * 1000,
        )
