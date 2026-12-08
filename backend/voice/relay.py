"""Fast spoken prefix while the cascade works (after RelayS2S, arXiv 2603.23346).

RelayS2S lets a small, fast model start speaking a short opening while the slower, smarter pipeline prepares
the substance; a verifier decides whether the prefix is safe to commit, and the slow path continues from it.
Here the fast path is a small non-reasoning text model (gpt-4o-mini by default, `OPENAI_PREFIX_MODEL`) whose
few words are synthesized during the endpoint probe, so they can play the instant the turn ends. The verifier is a rule: no figures (digits or words), no claimed trades, no questions, no
canned stalling phrases, at most eight words. The slow path is told an opener was spoken (`opener_spoken`)
and skips its own preamble; the cascade drops an answer sentence that merely restates the prefix.
"""

from __future__ import annotations

import os
import re
import zlib
from collections import deque
from typing import Any, Protocol

from .clock import Clock

MAX_WORDS = 8
_BANNED = re.compile(r"one moment|please hold|great question|hold on|bear with me|let me think", re.I)
_NUMBER_WORD = re.compile(r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|\w+teen|twenty|thirty|"
                          r"forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|billion|percent)\b", re.I)
_CLAIMS_ACTION = re.compile(r"\b(?:buying|selling|placing|placed|cancell?ing|cancell?ed|bought|sold|done|executed|"
                            r"filled|set up|added|removed)\b", re.I)

PREFIX_PROMPT = """You are the voice of a spoken company-research assistant. The user just finished speaking. \
Write only the first few words you would say out loud (at most seven words) to acknowledge them naturally while \
the full answer is prepared, e.g. "Okay, Nvidia." "Right, Apple's margins." "Let's see how Intel's doing." \
"Mm, AMD instead, got it." Vary the opening word from turn to turn. \
Reflect what they asked and name the company if they named one. If they say how they feel, meet \
that feeling in a few plain words: worried, e.g. "Let's take a calm look."; annoyed, e.g. "Fair enough, let's \
sort it."; excited, e.g. "Big day, let's see what moved." Match their feeling, don't overdo it. No numbers, facts, opinions or questions, and \
never promise what the answer will be. For a trade or account request, acknowledge it ("Okay, Microsoft.") \
but never say it is being bought, sold, placed or cancelled — that is checked first. Never say "one moment", "great question", "hold on" or "please hold". \
If the message is small talk, thanks, or a short reply to a question you asked, output exactly: -"""


_ACK_WORD = re.compile(r"^(?:okay|ok|right|sure|alright|all right|got it|mm+|i hear you|oh,? wow|wow)\b[,.!]?\s*",
                      re.I)

AFTER_OPENER = ('\nYou have already said "{after}" out loud. Write only the words that follow it, and do not '
                'start with another acknowledgement such as okay, right, sure, alright, "I hear you" or "wow".')


def verify_prefix(text: str | None, *, after: str | None = None) -> str | None:
    """The commit check: return a speakable prefix, or None to stay silent. With `after` (an opener already
    spoken), a leading acknowledgement word is dropped so it isn't said twice."""
    t = (text or "").strip().strip('"').strip()
    if after and t != "-":
        t = _ACK_WORD.sub("", t).strip()
        t = t[:1].upper() + t[1:]
    if not t or t == "-" or re.search(r"\d", t) or "?" in t or _BANNED.search(t) or _NUMBER_WORD.search(t) \
            or _CLAIMS_ACTION.search(t):
        return None
    if len(t.split()) > MAX_WORDS:
        return None
    return t if t[-1] in ".!" else t + "."


class PrefixModel(Protocol):
    usage: dict[str, int]
    model: str

    async def prefix(self, text: str, *, last_agent: str | None = None, after: str | None = None) -> str | None:
        ...


class OpenAIPrefix:
    def __init__(self, model: str | None = None, *, timeout_s: float = 2.0) -> None:
        from openai import AsyncOpenAI

        self.model = model or os.environ.get("OPENAI_PREFIX_MODEL", "gpt-4o-mini")
        self.client = AsyncOpenAI(timeout=timeout_s, max_retries=0)
        self.usage: dict[str, int] = {}
        self.recent: deque[str] = deque(maxlen=3)

    async def prefix(self, text: str, *, last_agent: str | None = None, after: str | None = None) -> str | None:
        system = PREFIX_PROMPT + (AFTER_OPENER.format(after=after) if after else "")
        if self.recent:
            system += "\nYou recently said: " + " | ".join(self.recent) + " Start differently this time."
        messages: list[dict[str, Any]] = [{"role": "system", "content": system}]
        if last_agent:
            messages.append({"role": "assistant", "content": last_agent})
        messages.append({"role": "user", "content": text})
        resp = await self.client.chat.completions.create(model=self.model, messages=messages, max_tokens=20,
                                                         temperature=0.8)
        if resp.usage:
            for k, v in resp.usage.model_dump(exclude_none=True).items():
                if isinstance(v, int):
                    self.usage[k] = self.usage.get(k, 0) + v
        out = verify_prefix(resp.choices[0].message.content, after=after)
        if out:
            self.recent.append(out)
        return out


class RuleBasedPrefix:
    """Offline stand-in with a fixed delay on the session clock. Varied, but not context-aware."""

    model = "rule-prefix"
    OPENERS = ("Sure, let's take a look.", "Okay, let's see.", "Right, looking into that.", "Okay, pulling that up.",
               "Okay, on it.")

    def __init__(self, clock: Clock, delay_ms: float = 150.0) -> None:
        self.clock, self.delay_ms = clock, delay_ms
        self.usage: dict[str, int] = {}

    async def prefix(self, text: str, *, last_agent: str | None = None, after: str | None = None) -> str | None:
        await self.clock.sleep_ms(self.delay_ms)
        if last_agent and last_agent.rstrip().endswith("?"):
            return None  # answering our question: get straight to it
        return verify_prefix(self.OPENERS[zlib.crc32(text.encode()) % len(self.OPENERS)], after=after)
