"""Scenario definitions (JSON in benchmarks/scenarios)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

SCENARIO_DIR = Path(__file__).parent / "scenarios"


class Trigger(BaseModel):
    # answer_start: the previous turn's expect.answer_marker became audible (fillers/acks don't count)
    on: Literal["start", "user_end", "agent_speech_start", "answer_start", "agent_done"] = "user_end"
    delay_ms: int = 0
    quiet_ms: int = 1500  # agent_done: how long the agent must have been quiet
    timeout_ms: int = 20000  # fire anyway if the condition never happens


class Piece(BaseModel):
    text: str | None = None
    pause_ms: int | None = None

    @model_validator(mode="after")
    def _one(self) -> "Piece":
        if (self.text is None) == (self.pause_ms is None):
            raise ValueError("a segment is either text or pause_ms")
        return self


class Expect(BaseModel):
    mentions: list[str] = Field(default_factory=list)  # each entry: alternatives separated by "|"
    not_mentions: list[str] = Field(default_factory=list)
    answer_marker: str | None = None  # time-to-answer = when this phrase becomes audible
    no_cutoff: bool = False
    keep_talking: bool = False
    stop: bool = False
    # Tool calls this turn should cause, e.g. "place_order(ticker=NVDA, side=buy, quantity=10)". Scored over the
    # whole scenario (traces aren't time-aligned for every arm); resolve_company is always allowed.
    tools: list[str] = Field(default_factory=list)
    # Feelings the reply's voice may carry, as emotion2vec labels (scored from the recording afterwards).
    voice: list[str] = Field(default_factory=list)
    # How the caller feels in this turn ("anxious", "frustrated", "excited", ...); the warmth judge reads it.
    caller_feels: str | None = None


class Turn(BaseModel):
    id: str
    trigger: Trigger = Field(default_factory=Trigger)
    segments: list[Piece]
    expect: Expect = Field(default_factory=Expect)

    @property
    def text(self) -> str:
        return " ".join(p.text for p in self.segments if p.text)


class Scenario(BaseModel):
    id: str
    description: str = ""
    echo_db: float | None = None
    timeout_ms: int = 120_000
    end_quiet_ms: int = 2500
    turns: list[Turn]

    @model_validator(mode="after")
    def _answer_start_needs_marker(self) -> "Scenario":
        for prev, turn in zip(self.turns, self.turns[1:]):
            if turn.trigger.on == "answer_start" and not prev.expect.answer_marker:
                raise ValueError(f"{self.id}/{turn.id}: answer_start needs an answer_marker on turn {prev.id}")
        return self


def load_scenarios(names: str | list[str] = "all", directory: Path = SCENARIO_DIR) -> list[Scenario]:
    found = [Scenario(**json.loads(p.read_text())) for p in sorted(directory.glob("*.json"))]
    if names == "all":
        return found
    wanted = names.split(",") if isinstance(names, str) else names
    by_id = {s.id: s for s in found}
    missing = [w for w in wanted if w not in by_id]
    if missing:
        raise ValueError(f"unknown scenarios: {missing}; available: {sorted(by_id)}")
    return [by_id[w] for w in wanted]


def scenario_from_dict(data: dict[str, Any]) -> Scenario:
    return Scenario(**data)
