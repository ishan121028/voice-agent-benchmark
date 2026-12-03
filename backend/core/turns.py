"""Text-level classification of a finalized user utterance for turn-taking decisions."""

from __future__ import annotations

import re
from typing import Literal

UtteranceKind = Literal["empty", "backchannel", "substantive"]

_BACKCHANNELS = {
    "mm hmm", "mhm", "mm", "hmm", "uh huh", "yeah", "yep", "yes", "ok", "okay", "right", "sure",
    "got it", "i see", "cool", "nice", "great", "alright", "all right", "go on", "makes sense", "true",
}
_MAX_WORDS = 4


def _normalize(text: str) -> str:
    text = re.sub(r"[^a-z' ]+", " ", text.lower().replace("-", " "))
    return re.sub(r"\s+", " ", text).strip()


def classify_utterance(text: str, *, awaiting_answer: bool = False) -> UtteranceKind:
    """A backchannel is a short acknowledgement made only of continuers ("mm-hmm", "okay, yeah").

    When the agent has just asked a question, even "yes" is an answer, so nothing is a backchannel.
    """
    norm = _normalize(text)
    if not norm:
        return "empty"
    if awaiting_answer or len(norm.split()) > _MAX_WORDS:
        return "substantive"
    remaining = f" {norm} "
    phrases = sorted(_BACKCHANNELS, key=len, reverse=True)
    while True:
        before = remaining
        for phrase in phrases:
            remaining = remaining.replace(f" {phrase} ", " ")
        if remaining == before:
            break
    return "backchannel" if not remaining.strip() else "substantive"
