"""End-of-turn policies.

`SilenceEndpoint` is the classic fixed-timeout cascade. `SemanticEndpoint` probes the transcript after
a short pause and ends the turn early only if the words look finished; otherwise it waits longer
(adaptive silence, as in LiveKit's EOU model or Pipecat smart-turn, here with a transparent text rule).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal, Protocol

Decision = Literal["end", "probe", "wait"]

# Words that almost never end a finished request.
_DANGLING = {
    "a", "an", "the", "and", "or", "but", "so", "because", "of", "for", "to", "with", "about", "on", "in",
    "at", "from", "by", "like", "than", "is", "are", "was", "were", "be", "my", "your", "their", "its", "our",
    "um", "uh", "er", "erm", "hmm", "what", "which", "who", "how", "when", "where", "me", "tell", "show",
    "give", "can", "could", "would", "should", "will", "do", "does", "did", "if", "that", "this", "these",
    "those", "i", "we", "you", "it's", "i'm", "let's", "versus", "vs", "maybe", "also", "then", "just",
}
_FILLER_ONLY = re.compile(r"^(?:um+|uh+|er+|erm|hmm+|so|well|like)$")


def looks_complete(text: str) -> bool:
    """Heuristic: does this transcript read like a finished turn?"""
    t = text.strip()
    if not t:
        return False
    if t.endswith(("...", "…", ",", "-", "—")):
        return False
    words = re.findall(r"[a-z0-9$%'.]+", t.lower())
    if not words:
        return False
    last = words[-1].strip(".")
    if _FILLER_ONLY.match(last):
        return False
    if t.endswith("?"):
        return True
    if last in ("a", "b", "c") and len(words) > 1 and words[-2] in _LABEL_NOUNS:
        return True  # "class A", "series B"
    return last not in _DANGLING


_LABEL_NOUNS = {"class", "series", "type", "grade", "plan", "option", "share", "shares"}


class EndpointPolicy(Protocol):
    probe_silence_ms: int | None

    def decide(self, silence_ms: int, transcript: str | None, complete: bool | None = None) -> Decision: ...


@dataclass
class SilenceEndpoint:
    silence_ms: int = 800
    probe_silence_ms: int | None = None

    def decide(self, silence_ms: int, transcript: str | None, complete: bool | None = None) -> Decision:
        return "end" if silence_ms >= self.silence_ms else "wait"


@dataclass
class SemanticEndpoint:
    probe_silence_ms: int | None = 250
    max_silence_ms: int = 1500

    def decide(self, silence_ms: int, transcript: str | None, complete: bool | None = None) -> Decision:
        """`transcript` is None until the probe returns. `complete` is a turn detector's verdict on it;
        without one, the word rule decides."""
        if silence_ms >= self.max_silence_ms:
            return "end"
        assert self.probe_silence_ms is not None
        if silence_ms < self.probe_silence_ms:
            return "wait"
        if transcript is None:
            return "probe"
        return "end" if (looks_complete(transcript) if complete is None else complete) else "wait"
