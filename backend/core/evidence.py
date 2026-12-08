"""Evidence records and the frozen-fixture company directory."""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

DEFAULT_SNAPSHOT = Path(__file__).resolve().parents[2] / "evals" / "fixtures" / "evidence" / "sec_snapshot.json"

PeriodType = Literal["annual", "quarter", "instant", "day", "window"]  # day/window: share-price data

# Beyond these ages the figure is still reported, but flagged as stale.
MAX_AGE_DAYS: dict[str, int] = {"annual": 15 * 30, "quarter": 6 * 30, "instant": 6 * 30, "day": 5, "window": 5}


class ProviderError(RuntimeError):
    """Retryable retrieval failure (timeout, 5xx, rate limit)."""



def _share_class(text: str) -> str | None:
    m = re.search(r"\bclass ([a-z])\b", text, re.I)
    return m.group(1).lower() if m else None

class Evidence(BaseModel):
    id: str
    ticker: str
    metric: str
    period_type: PeriodType
    period_start: date | None = None
    period_end: date
    value: float
    unit: str
    source: str
    url: str | None = None
    filed: date | None = None
    derived_from: list[str] = Field(default_factory=list)

    def is_stale(self, today: date) -> bool:
        return (today - self.period_end).days > MAX_AGE_DAYS[self.period_type]

    def label(self) -> str:
        span = {"annual": "fiscal year ended", "quarter": "quarter ended", "instant": "as of", "day": "trading day",
                "window": "period ended"}[self.period_type]
        return f"{self.metric} ({span} {self.period_end.isoformat()})"


class Company(BaseModel):
    ticker: str
    cik: int
    name: str
    aliases: list[str] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)

    def match_terms(self) -> list[str]:
        return [self.ticker.lower(), self.name.lower(), *(a.lower() for a in self.aliases)]


class Snapshot(BaseModel):
    snapshot_date: date
    source: str
    companies: list[Company]

    @classmethod
    def load(cls, path: Path | str = DEFAULT_SNAPSHOT) -> "Snapshot":
        return cls.model_validate(json.loads(Path(path).read_text()))

    def by_ticker(self, ticker: str) -> Company | None:
        return next((c for c in self.companies if c.ticker == ticker.upper()), None)

    def search(self, query: str) -> list[Company]:
        """Companies whose ticker, name or alias appears as a whole phrase in the query."""
        text = query.lower()
        hits = []
        for company in self.companies:
            for term in company.match_terms():
                if re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", text):
                    hits.append(company)
                    break
        # Among share classes of one issuer, an exact ticker ("GOOGL") beats the shared alias ("Alphabet").
        if len({c.cik for c in hits}) == 1:
            exact = [c for c in hits if re.search(rf"(?<![A-Za-z0-9]){re.escape(c.ticker)}(?![A-Za-z0-9])", query, re.I)]
            return exact or [c for c in hits if _share_class(c.name) and _share_class(c.name) == _share_class(query)] or hits
        return hits
