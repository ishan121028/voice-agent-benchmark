"""Validation of LLM-proposed tool calls. The workflow, not the model, decides what runs."""

from __future__ import annotations

import json

from pydantic import BaseModel, ValidationError

from .llm import ToolCall
from .evidence import Evidence
from .tools import CalculateArgs, ToolSpec

MAX_TOOL_CALLS_PER_TURN = 6


class Rejection(BaseModel):
    code: str
    message: str


def validate_tool_call(
    call: ToolCall,
    tools: dict[str, ToolSpec],
    *,
    resolved_tickers: set[str],
    tool_calls_this_turn: int,
    known_evidence: dict[str, Evidence] | None = None,
) -> BaseModel | Rejection:
    if tool_calls_this_turn >= MAX_TOOL_CALLS_PER_TURN:
        return Rejection(code="tool_budget_exceeded", message="Too many tool calls this turn; answer with what you have.")
    spec = tools.get(call.name)
    if spec is None:
        return Rejection(code="unknown_tool", message=f"Unknown tool {call.name!r}. Available: {sorted(tools)}.")
    try:
        raw = json.loads(call.arguments or "{}")
    except json.JSONDecodeError as exc:
        return Rejection(code="malformed_arguments", message=f"Arguments are not valid JSON: {exc.msg}.")
    try:
        args = spec.args_model.model_validate(raw)
    except ValidationError as exc:
        details = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
        return Rejection(code="invalid_arguments", message=details)
    tickers = [*getattr(args, "tickers", []), *([args.ticker] if hasattr(args, "ticker") else [])]
    unresolved = [t for t in tickers if t not in resolved_tickers]
    if unresolved:
        return Rejection(
            code="unresolved_ticker",
            message=f"{', '.join(unresolved)} is not a listed ticker I could confirm; call resolve_company with the company name.",
        )
    if isinstance(args, CalculateArgs):
        known = known_evidence or {}
        unknown = [i for i in (args.a, args.b) if i not in known]
        if unknown:
            return Rejection(code="unknown_evidence",
                             message=f"{', '.join(unknown)} was not retrieved this session; use IDs from tool results.")
        a, b = known[args.a], known[args.b]
        if a.unit != b.unit:
            return Rejection(code="unit_mismatch",
                             message=f"{a.id} is in {a.unit} but {b.id} is in {b.unit}; only like units can be combined.")
        if args.operation != "difference" and b.value == 0:
            return Rejection(code="division_by_zero", message=f"{b.id} is zero.")
    return args
