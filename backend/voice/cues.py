"""Paralinguistic cues: what the transcript loses on the way to the LLM (research doc, section 5).

Cheap, local and deterministic: speaking rate over voiced time, loudness against the user's own earlier turns,
whether they cut the agent off, and wording that signals frustration or hesitation. The result is a short
description for the LLM context and a delivery tone for TTS. A learned model such as emotion2vec could replace
`describe` later without changing its callers.
"""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass, field, replace
from typing import Literal

from .tts import Style

Mood = Literal["neutral", "frustrated", "rushed", "hesitant"]

_WORDS = re.compile(r"[A-Za-z][A-Za-z']*")
_FRUSTRATED = re.compile(
    r"\b(?:that's (?:not|wrong)|that is (?:not|wrong)|i (?:already )?(?:said|asked)|not what i asked|"
    r"come on|seriously|ugh|you're not listening|listen to me|for the (?:second|third) time)\b", re.I)
_HEDGES = re.compile(r"\b(?:um+|uh+|er+|hmm+|i think|maybe|not sure|i guess|kind of|sort of)\b", re.I)

FAST_WPS = 4.2  # words per second of voiced audio; pauses are excluded, so this runs higher than overall rate
SLOW_WPS = 2.0
LOUD_DB = 6.0

TONES: dict[Mood, str | None] = {
    "neutral": None,
    "frustrated": "calm, steady and reassuring, without forced cheerfulness",
    "rushed": "brisk and efficient, slightly quicker",
    "hesitant": "warm, patient and encouraging",
}
EMOTIONS: dict[Mood, str | None] = {"neutral": None, "frustrated": "calm", "rushed": None, "hesitant": "content"}


@dataclass
class Cues:
    labels: list[str] = field(default_factory=list)
    mood: Mood = "neutral"

    @property
    def text(self) -> str | None:
        return "; ".join(self.labels) or None

    def apply(self, style: Style | None) -> Style | None:
        """Layer the mood's delivery tone onto a per-sentence style."""
        tone, emotion = TONES[self.mood], EMOTIONS[self.mood]
        if tone is None:
            return style
        style = style or Style()
        return replace(style, tone=tone, emotion=style.emotion if style.emotion not in (None, "neutral") else emotion)


class VoiceCues:
    """Per-session cue extractor; keeps the user's loudness baseline across turns."""

    def __init__(self) -> None:
        self._levels: list[float] = []

    def describe(self, text: str, voiced_ms: float, mean_db: float | None, *, interrupted: bool = False) -> Cues:
        labels: list[str] = []
        words = len(_WORDS.findall(text))
        wps = words / (voiced_ms / 1000) if voiced_ms >= 800 and words >= 3 else None
        fast = wps is not None and wps >= FAST_WPS
        slow = wps is not None and wps <= SLOW_WPS
        loud = False
        if mean_db is not None:
            if self._levels:
                delta = mean_db - statistics.median(self._levels)
                loud = delta >= LOUD_DB
                if loud:
                    labels.append("louder than earlier")
                elif delta <= -LOUD_DB:
                    labels.append("quieter than earlier")
            self._levels.append(mean_db)
        if fast:
            labels.append("speaking fast")
        elif slow:
            labels.append("speaking slowly")
        if interrupted:
            labels.append("interrupted you")
        frustrated = bool(_FRUSTRATED.search(text)) or (loud and (fast or interrupted))
        hesitant = len(_HEDGES.findall(text)) >= 2 or (slow and bool(_HEDGES.search(text)))
        if frustrated:
            labels.append("sounds frustrated")
            mood: Mood = "frustrated"
        elif fast or interrupted:
            mood = "rushed"
        elif hesitant:
            labels.append("sounds hesitant")
            mood = "hesitant"
        else:
            mood = "neutral"
        return Cues(labels, mood)


@dataclass
class TurnLevel:
    """Running loudness of the voiced frames in one user turn."""

    total_db: float = 0.0
    frames: int = 0

    def add(self, db: float) -> None:
        self.total_db += db
        self.frames += 1

    @property
    def mean_db(self) -> float | None:
        return self.total_db / self.frames if self.frames else None
