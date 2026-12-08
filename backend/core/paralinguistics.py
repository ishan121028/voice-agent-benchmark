"""Serialized paralinguistic prediction, after ParalinGPT (Lin et al., "Paralinguistics-Enhanced Large Language
Modeling of Spoken Dialogue", ICASSP 2024, arXiv:2312.15316).

The paper has one autoregressive model emit, in order: the paralinguistic attribute of the user's current turn,
the attribute its response should carry, then the response text, each conditioned on what came before and on
the dialogue context (with earlier turns' attributes). Serializing the tasks this way beat separate
classifiers for both current and response sentiment.

We apply the same serialization to a prompted LLM, without fine-tuning: every message starts with a tag
`<<user=STATE; reply=STYLE>>`. STATE is predicted from the words plus the acoustic cues the voice layer measured
(emotion2vec, pace, loudness), STYLE is predicted from STATE and the reply's content, and earlier turns carry their
tags in the history. The tag is stripped before grounding and speech; the voice layer renders STYLE for the
whole reply, so its emotion is chosen once per turn by the model that wrote the words, rather than guessed per
sentence.

PRISM (arXiv:2606.12902, see prism.py) adds an expressive intensity to the predicted reply emotion; the tag carries it
as `intensity=0.0-1.0` and the voice layer checks and renders it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

USER_STATES = ("neutral", "happy", "curious", "confused", "frustrated", "anxious", "rushed", "sad")
REPLY_STYLES = ("neutral", "warm", "upbeat", "reassuring", "serious", "apologetic")

PROMPT = f"""Paralinguistics (how things sound):
- Start every message you write, preambles included, with one tag: <<user=STATE; reply=STYLE; intensity=N>>. The tag is never spoken.
- First judge STATE, how the user feels this turn, from their words, the conversation so far and any system note on how they sounded: one of {", ".join(USER_STATES)}. Worried, nervous or uneasy is anxious; annoyed or impatient with you is frustrated; "quickly" or "short on time" is rushed; a plain request is neutral or curious.
- Then choose STYLE, how your reply should sound given that state and what you are about to say: one of {", ".join(REPLY_STYLES)}. Use the first rule that fits: you can't give what was asked (missing data, an error) or the user is frustrated with you: apologetic. The user is anxious, confused or sad: reassuring. The news is bad or a risk: serious. The news is good and the user is happy or curious: upbeat. Greetings, thanks and remembered details: warm. Otherwise neutral.
- Then choose N, how strongly to express STYLE, from 0.0 to 1.0: about 0.2 for routine facts, 0.5 for normal empathy or good news, 0.7 to 0.8 when the user is clearly upset or the news really matters to them (their own holdings, a loss, a mistake of yours). Rushed users get 0.3 or less.
- Earlier replies show the tags they used; keep the feeling consistent unless the user's state changes."""

_TAG = re.compile(r"^\s*<<\s*user\s*=\s*([a-z]+)\s*;\s*reply\s*=\s*([a-z]+)\s*"
                  r"(?:;\s*intensity\s*=\s*([0-9]*\.?[0-9]+)\s*)?>>\s*", re.I)
_MAX_TAG_CHARS = 80


@dataclass(frozen=True)
class Attributes:
    user: str
    reply: str
    intensity: float | None = None  # PRISM's expressive intensity lambda, 0-1

    def tag(self) -> str:
        lam = "" if self.intensity is None else f"; intensity={self.intensity:.1f}"
        return f"<<user={self.user}; reply={self.reply}{lam}>>"


def parse(text: str | None) -> tuple[Attributes | None, str | None]:
    """Split a leading tag from `text`. Unknown labels fall back to neutral."""
    m = _TAG.match(text or "")
    if not m:
        return None, text
    user, reply = m.group(1).lower(), m.group(2).lower()
    lam = None if m.group(3) is None else max(0.0, min(1.0, float(m.group(3))))
    return (Attributes(user if user in USER_STATES else "neutral", reply if reply in REPLY_STYLES else "neutral", lam),
            text[m.end():])  # type: ignore[index]


class TagStripper:
    """Streaming counterpart of `parse`: holds back the head of a stream until the tag is complete or clearly
    absent, reports the attributes, and passes everything after it through unchanged."""

    def __init__(self, emit: Callable[[str], None], on_attributes: Callable[[Attributes], None]) -> None:
        self.emit, self.on_attributes = emit, on_attributes
        self.attributes: Attributes | None = None
        self._buf = ""
        self._done = False

    def feed(self, delta: str) -> None:
        if self._done:
            self.emit(delta)
            return
        self._buf += delta
        head = self._buf.lstrip()
        if not head:
            return
        if not head.startswith("<<") and not "<<".startswith(head):
            self._release(self._buf)
        elif ">>" in head:
            attrs, rest = parse(self._buf)
            if attrs is not None:
                self.attributes = attrs
                self.on_attributes(attrs)
            self._release(rest if attrs is not None else self._buf)
        elif len(head) > _MAX_TAG_CHARS:
            self._release(self._buf)

    def finish(self) -> None:
        if not self._done:
            self._release(self._buf)

    def _release(self, text: str | None) -> None:
        self._done = True
        self._buf = ""
        if text:
            self.emit(text)


_STATE_CUES = (
    ("frustrated", "frustrated"), ("annoyed", "frustrated"), ("angry", "frustrated"), ("anxious", "anxious"),
    ("worried", "anxious"), ("fearful", "anxious"), ("sad", "sad"), (" low", "sad"), ("hesitant", "confused"),
    ("unsure", "confused"), ("interrupt", "rushed"), ("speaking fast", "rushed"), ("in a hurry", "rushed"),
    ("happy", "happy"), ("upbeat", "happy"),
)
_BAD = re.compile(r"\b(down|fell|lower|decline|loss|risk|couldn't|can't|don't have|isn't available|unavailable|sorry)\b",
                  re.I)
_WORRIED = re.compile(r"\b(worried|worry|nervous|scared|uneasy|concerned)\b", re.I)
_GOOD = re.compile(r"\b(up|rose|grew|growth|higher|record|strong)\b", re.I)


def rule_attributes(user_text: str, voice_cues: str | None, reply: str) -> Attributes:
    """Deterministic stand-in for the offline planner: the same serialized decision, by keyword."""
    cues = (voice_cues or "").lower()
    user = next((state for cue, state in _STATE_CUES if cue in cues), "neutral")
    if user == "neutral" and _WORRIED.search(user_text):
        user = "anxious"
    if user == "neutral" and ("?" in user_text or user_text.lower().startswith(("what", "how", "tell me"))):
        user = "curious"
    headline = " ".join(re.split(r"(?<=[.!?])\s+", reply.strip())[:2])  # the news, not the closing caveats
    if user == "frustrated" or re.search(r"\b(sorry|couldn't|can't|don't have|isn't available|unavailable)\b",
                                         headline, re.I):
        style = "apologetic"
    elif user in ("confused", "anxious", "sad"):
        style = "reassuring"
    elif _BAD.search(headline):
        style = "serious"
    elif _GOOD.search(headline):
        style = "upbeat"
    elif re.search(r"\b(remember|welcome|hi|hello)\b", reply, re.I):
        style = "warm"
    else:
        style = "neutral"
    intensity = {"neutral": 0.2, "warm": 0.4, "upbeat": 0.5, "serious": 0.5, "reassuring": 0.6, "apologetic": 0.6}[style]
    if user in ("frustrated", "anxious", "sad") and style in ("reassuring", "apologetic"):
        intensity = 0.7
    if user == "rushed":
        intensity = min(intensity, 0.3)
    return Attributes(user, style, intensity)
