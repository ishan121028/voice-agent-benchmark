"""Validation of LLM-proposed tool calls. The workflow, not the model, decides what runs."""

from __future__ import annotations

import json

from pydantic import BaseModel, ValidationError

from .llm import ToolCall
from .tools import FetchEvidenceArgs, ToolSpec

MAX_TOOL_CALLS_PER_TURN = 4


class Rejection(BaseModel):
    code: str
    message: str


def validate_tool_call(
    call: ToolCall,
    tools: dict[str, ToolSpec],
    *,
    resolved_tickers: set[str],
    tool_calls_this_turn: int,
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
    if isinstance(args, FetchEvidenceArgs) and args.ticker not in resolved_tickers:
        return Rejection(
            code="unresolved_ticker",
            message=f"{args.ticker} has not been resolved this session; call resolve_company first.",
        )
    return args
