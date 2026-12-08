"""Structured JSONL trace of observable decisions and outcomes (never chain-of-thought)."""

from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path
from typing import Any

_SECRET_KEY = re.compile(r"(api[_-]?key|authorization|token(?!s)|secret|password|cookie)", re.I)  # "*_tokens" are usage counts
_MAX_STR = 2000


def redact(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: "[redacted]" if _SECRET_KEY.search(str(k)) else redact(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact(v) for v in value]
    if isinstance(value, str) and len(value) > _MAX_STR:
        return value[:_MAX_STR] + "…[truncated]"
    return value


class Tracer:
    """Appends one JSON object per event. Keeps events in memory too, for tests and the metrics socket."""

    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path) if path else None
        self.events: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, type_: str, *, session_id: str, revision: int | None = None, **fields: Any) -> dict[str, Any]:
        event = redact({"ts": time.time(), "type": type_, "session_id": session_id, "revision": revision, **fields})
        with self._lock:
            self.events.append(event)
            if self.path:
                with self.path.open("a") as fh:
                    fh.write(json.dumps(event, default=str) + "\n")
        return event

    def of_type(self, type_: str) -> list[dict[str, Any]]:
        return [e for e in self.events if e["type"] == type_]


def tool_calls(events: list[dict]) -> list[dict]:
    """Validated tool proposals from a trace, deduplicated: a speculative run that repeats the same call on the
    same arguments counts once."""
    out, seen = [], set()
    for ev in events:
        if ev.get("type") != "tool_proposal":
            continue
        args = ev.get("arguments")
        key = (ev.get("tool"), json.dumps(args, sort_keys=True) if not isinstance(args, str) else args,
               ev.get("validation"))
        if key not in seen:
            seen.add(key)
            out.append({"tool": ev.get("tool"), "arguments": args, "validation": ev.get("validation")})
    return out
