"""Text shaping for speech: sentence chunking and prosody styles (research items 3 and 5)."""

from __future__ import annotations

import re

from .tts import Style

_ABBREV = re.compile(r"\b(?:Inc|Corp|Co|Ltd|Mr|Mrs|Ms|Dr|St|vs|etc|No|U\.S|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.$")
_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'$])")


def split_sentences(text: str, *, min_chars: int = 25) -> list[str]:
    """Split on sentence boundaries, not after common abbreviations, merging very short fragments."""
    pieces: list[str] = []
    for part in _BOUNDARY.split(text.strip()):
        if pieces and _ABBREV.search(pieces[-1]):
            pieces[-1] = f"{pieces[-1]} {part}"
        else:
            pieces.append(part)
    merged: list[str] = []
    for p in pieces:
        if merged and len(merged[-1]) < min_chars:
            merged[-1] = f"{merged[-1]} {p}"
        else:
            merged.append(p)
    return [m for m in merged if m.strip()]


_FIGURE = re.compile(r"\d")
_HEDGE = re.compile(r"\b(couldn't|can't|cannot|don't have|won't|unavailable|missing|sorry)\b", re.I)


def style_for(sentence: str, kind: str) -> Style:
    """Map what a sentence *does* to how it should sound."""
    if kind in ("ack", "filler"):
        return Style(speed=1.05, emotion="content")
    if kind == "question":
        return Style(speed=1.0, emotion="neutral")
    if sentence.lstrip().lower().startswith("my read"):
        return Style(speed=1.0, emotion="calm")
    if _HEDGE.search(sentence):
        return Style(speed=0.95, emotion="calm")
    if _FIGURE.search(sentence):
        return Style(speed=0.92)  # slow down slightly for numbers
    return Style()


_WORD = re.compile(r"[a-z0-9]+")
_STOP = {"here", "with", "that", "this", "from", "your", "about", "based", "just", "some", "will", "have"}


def _content_words(text: str) -> set[str]:
    words = (w.removesuffix("s") if len(w) > 4 else w for w in _WORD.findall(text.lower().replace("'s", "")))
    return {w for w in words if len(w) > 3 and w not in _STOP}


def restates(sentence: str, already_said: str, *, threshold: float = 0.6) -> bool:
    """True when most content words of `sentence` were already spoken (e.g. an answer preface after an ack)."""
    words = _content_words(sentence)
    return bool(words) and len(words & _content_words(already_said)) / len(words) >= threshold
