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

from backend.core import prism

from .emotion import Emotion
from .tts import Style

Mood = Literal["neutral", "frustrated", "rushed", "hesitant"]

_WORDS = re.compile(r"[A-Za-z][A-Za-z']*")
_FRUSTRATED = re.compile(
    r"\b(?:that's (?:not|wrong)|that is (?:not|wrong)|i (?:already )?(?:said|asked)|not what i asked|"
    r"come on|seriously|ugh|you're not listening|listen to me|for the (?:second|third) time|"
    r"(?:falling|dropping|sinking|down) again)\b", re.I)
_WORRIED = re.compile(r"\b(?:worried|nervous|scared|anxious|panic\w*|freaking out|losing (?:so much )?money|"
                      r"lost (?:a lot|so much)|down (?:a lot|big)|tanking|crash\w*)\b", re.I)
_EXCITED = re.compile(r"\b(?:wow|whoa|amazing|incredible|insane|went crazy|crazy day|huge day|so excited|"
                      r"can't believe|unbelievable)\b", re.I)
_HEDGES = re.compile(r"\b(?:um+|uh+|er+|hmm+|i think|maybe|not sure|i guess|kind of|sort of)\b", re.I)

FAST_WPS = 4.2  # words per second of voiced audio; pauses are excluded, so this runs higher than overall rate
SLOW_WPS = 2.0
LOUD_DB = 6.0
EMOTION_MIN_SCORE = 0.6  # emotion2vec is confident on clear cases; below this its label is noise

TONES: dict[Mood, str | None] = {
    "neutral": None,
    "frustrated": "calm, steady and reassuring, without forced cheerfulness",
    "rushed": "brisk and efficient, slightly quicker",
    "hesitant": "warm, patient and encouraging",
}
EMOTIONS: dict[Mood, str | None] = {"neutral": None, "frustrated": "calm", "rushed": None, "hesitant": "content"}


def worded_feeling(text: str) -> str | None:
    """The feeling the caller's words state outright: frustrated, worried or excited."""
    return ("frustrated" if _FRUSTRATED.search(text) else "worried" if _WORRIED.search(text)
            else "excited" if _EXCITED.search(text) else None)


@dataclass
class Cues:
    labels: list[str] = field(default_factory=list)
    mood: Mood = "neutral"
    state: prism.ParalinguisticState | None = None  # PRISM perceiver output
    summary: str | None = None  # PRISM prosody-to-language description; replaces the label list for the LLM

    @property
    def text(self) -> str | None:
        return self.summary or "; ".join(self.labels) or None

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

    def describe(self, text: str, voiced_ms: float, mean_db: float | None, *, interrupted: bool = False,
                 emotion: Emotion | None = None, commit: bool = True, span_ms: float | None = None,
                 std_db: float | None = None, prism_mode: bool = False) -> Cues:
        """`commit=False` peeks without adding this turn to the loudness baseline (used for speculation).

        With `prism_mode`, also builds PRISM's structured perceiver state and its one-sentence description."""
        baseline = statistics.median(self._levels) if self._levels and mean_db is not None else None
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
            if commit:
                self._levels.append(mean_db)
        if fast:
            labels.append("speaking fast")
        elif slow:
            labels.append("speaking slowly")
        if interrupted:
            labels.append("interrupted you")
        heard = emotion.label if emotion is not None and emotion.score >= EMOTION_MIN_SCORE else None
        if heard in ("angry", "disgusted"):
            labels.append("voice sounds annoyed")
        elif heard in ("sad", "fearful"):
            labels.append("voice sounds uneasy")
        elif heard == "happy":
            labels.append("voice sounds upbeat")
        frustrated = (bool(_FRUSTRATED.search(text)) or (loud and (fast or interrupted))
                      or heard in ("angry", "disgusted"))
        hesitant = (len(_HEDGES.findall(text)) >= 2 or (slow and bool(_HEDGES.search(text)))
                    or heard in ("sad", "fearful"))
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
        if not prism_mode:
            return Cues(labels, mood)
        worded = worded_feeling(text) or ("hesitant" if len(_HEDGES.findall(text)) >= 2 else None)
        state = prism.perceive(
            text, voiced_ms=voiced_ms, span_ms=span_ms, energy_db=mean_db, energy_std_db=std_db,
            loudness_delta_db=None if baseline is None else mean_db - baseline,  # type: ignore[operator]
            emotion=emotion.label if emotion is not None else None,
            confidence=emotion.score if emotion is not None else None, interrupted=interrupted, worded=worded)
        if worded == "worried" and mood == "neutral":
            mood = "hesitant"  # the closest legacy delivery tone: warm and patient
        return Cues(labels, mood, state, prism.describe(state))


@dataclass
class TurnLevel:
    """Running loudness of the voiced frames in one user turn."""

    total_db: float = 0.0
    total_sq: float = 0.0
    frames: int = 0

    def add(self, db: float) -> None:
        self.total_db += db
        self.total_sq += db * db
        self.frames += 1

    @property
    def std_db(self) -> float | None:
        if self.frames < 2:
            return None
        mean = self.total_db / self.frames
        return max(self.total_sq / self.frames - mean * mean, 0.0) ** 0.5

    @property
    def mean_db(self) -> float | None:
        return self.total_db / self.frames if self.frames else None
