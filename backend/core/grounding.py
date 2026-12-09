"""Checks that a drafted answer only states figures and dates backed by cited evidence."""

from __future__ import annotations

import re
from datetime import date
from typing import Callable

from pydantic import BaseModel, Field

from .evidence import Evidence

_ID = r"[A-Z][A-Z0-9.\-]*-[a-z0-9_]+-[AQIDW]-\d{4}-\d{2}-\d{2}"
EVIDENCE_ID = re.compile(_ID)
# One or more IDs per bracket: "[A]" or "[A, B]" (models often group them).
CITATION = re.compile(rf"\s*\[\s*{_ID}(?:\s*[,;]?\s*{_ID})*\s*\]")
_DESCRIPTOR = re.compile(r"\b52[- ]week\b", re.I)  # "52-week high" names a window, it is not a figure
_MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
_DATE = re.compile(rf"\b({_MONTHS})\s+(\d{{1,2}}),?\s+(\d{{4}})\b|\b(\d{{4}})-(\d{{2}})-(\d{{2}})\b")
# "November 3" with no year (e.g. "between November 3 and December 3, 2026").
_PARTIAL_DATE = re.compile(rf"\b({_MONTHS})\s+(\d{{1,2}})\b(?!,?\s+\d{{4}})")
_NUMBER = re.compile(
    r"(?<![A-Za-z0-9.])(\$)?(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?"
    r"(?:\s*(%|percent|trillion|billion|million|thousand|cents?)\b|(%))?"
)
_SCALE = {"trillion": 1e12, "billion": 1e9, "million": 1e6, "thousand": 1e3}
_ADVICE = re.compile(
    r"\byou should (?:buy|sell|hold|invest|short)\b|\bI (?:recommend|suggest) (?:buying|selling|holding|shorting)\b"
    r"|\b(?:strong )?(?:buy|sell) (?:rating|recommendation)\b|\bput your money\b",
    re.I,
)


class GroundingReport(BaseModel):
    ok: bool
    errors: list[str] = Field(default_factory=list)
    cited_ids: list[str] = Field(default_factory=list)
    spoken_text: str = ""


def strip_citations(text: str) -> str:
    return re.sub(r"\s+([.,;:!?])", r"\1", CITATION.sub("", text)).strip()


_SENTENCE = re.compile(r".+?(?:[.!?](?:\s*\[[^\]]+\])*(?=\s+[A-Z]|\s*$)|$)", re.S)


def _sentences(text: str) -> list[str]:
    # A sentence ends at punctuation (plus any trailing citations) followed by a capital or the end.
    return [m.group(0).strip() for m in _SENTENCE.finditer(text.strip()) if m.group(0).strip()]


def _evidence_dates(ev: Evidence) -> set[date]:
    return {d for d in (ev.period_start, ev.period_end, ev.filed) if d}


def _close(spoken: float, actual: float, half_step: float) -> bool:
    """True if the spoken figure is the actual value rounded to the precision it was stated at."""
    # Signs are carried by words ("a loss of"), so compare magnitudes.
    return abs(abs(spoken) - abs(actual)) <= half_step * (1 + 1e-9) + 1e-12


def check_answer(text: str, evidence: dict[str, Evidence]) -> GroundingReport:
    errors: list[str] = []
    cited_all: list[str] = []

    if _ADVICE.search(text):
        errors.append("personalized buy/sell/hold advice is not allowed")

    for sentence in _sentences(text):
        cited_ids = [i for m in CITATION.finditer(sentence) for i in EVIDENCE_ID.findall(m.group())]
        cited_all.extend(cited_ids)
        unknown = [i for i in cited_ids if i not in evidence]
        errors.extend(f"citation {i} is not in the retrieved evidence" for i in unknown)
        cited = [evidence[i] for i in cited_ids if i in evidence]
        # Derived figures (growth, margins) may also be stated with their source values.
        sources = cited + [evidence[s] for e in cited for s in e.derived_from if s in evidence]
        if not cited_ids:
            # An uncited figure still has to match something retrieved this session: spoken replies often
            # restate a figure without its ID, and that is fine as long as nothing is invented.
            sources = list(evidence.values())
        body = CITATION.sub("", sentence)

        for m in _DATE.finditer(body):
            try:
                if m.group(1):
                    month = _MONTHS.split("|").index(m.group(1)) + 1
                    said = date(int(m.group(3)), month, int(m.group(2)))
                else:
                    said = date(int(m.group(4)), int(m.group(5)), int(m.group(6)))
            except ValueError:
                errors.append(f"invalid date '{m.group(0)}'")
                continue
            if not any(said in _evidence_dates(e) for e in sources):
                errors.append(f"date '{m.group(0)}' is not supported by cited evidence in: {body.strip()!r}")
        body = _DATE.sub(" ", body)
        for m in _PARTIAL_DATE.finditer(body):
            month, day = _MONTHS.split("|").index(m.group(1)) + 1, int(m.group(2))
            if not any((d.month, d.day) == (month, day) for e in sources for d in _evidence_dates(e)):
                errors.append(f"date '{m.group(0)}' is not supported by cited evidence in: {body.strip()!r}")
        body = _DESCRIPTOR.sub(" ", _PARTIAL_DATE.sub(" ", body))

        for m in _NUMBER.finditer(body):
            dollar, whole, frac, unit, pct = m.groups()
            unit = (unit or pct or "").lower()
            value = float(whole.replace(",", "") + (frac or ""))
            is_percent = unit in ("%", "percent")
            scale = 0.01 if unit.startswith("cent") else _SCALE.get(unit, 1)
            value *= scale
            half_step = 0.5 * 10 ** -(len(frac) - 1 if frac else 0) * scale
            if not (dollar or unit) and 1900 <= value <= 2100:
                if not any(int(value) in {d.year for d in _evidence_dates(e)} for e in sources):
                    errors.append(f"year '{m.group(0).strip()}' is not supported by cited evidence")
                continue
            pool = [e for e in sources if (e.unit == "percent") == is_percent]
            if not pool:
                errors.append(f"figure '{m.group(0).strip()}' has no citation in: {body.strip()!r}")
            elif not any(_close(value, e.value, half_step) for e in pool):
                errors.append(f"figure '{m.group(0).strip()}' does not match cited evidence {[e.id for e in pool]}")

    return GroundingReport(
        ok=not errors,
        errors=errors,
        cited_ids=list(dict.fromkeys(cited_all)),
        spoken_text=strip_citations(text),
    )


class SentenceGate:
    """Releases a streamed answer one grounded sentence at a time.

    A sentence is released only once the next one has begun (so trailing citations are attached) or the stream
    ends. Each released sentence is checked on its own; the first failure closes the gate for the rest of the
    stream, so nothing unverified is ever spoken. `spoken` keeps the raw (cited) text of what was released.
    """

    def __init__(self, evidence: dict[str, Evidence], say: Callable[[str], None]) -> None:
        self.evidence, self.say = evidence, say
        self.spoken: list[str] = []
        self.failed = False
        self.errors: list[str] = []
        self._buffer = ""

    def feed(self, delta: str) -> None:
        self._buffer += delta
        parts = _sentences(self._buffer)
        if len(parts) < 2:
            return
        for sentence in parts[:-1]:
            self._release(sentence)
        # Keep the unfinished tail verbatim, including its leading whitespace position.
        self._buffer = self._buffer[self._buffer.rindex(parts[-1]):]

    def finish(self) -> None:
        for sentence in _sentences(self._buffer):
            self._release(sentence)
        self._buffer = ""

    def _release(self, sentence: str) -> None:
        if self.failed:
            return
        report = check_answer(sentence, self.evidence)
        if not report.ok:
            self.failed, self.errors = True, report.errors
            return
        self.spoken.append(sentence)
        if report.spoken_text:
            self.say(report.spoken_text)
