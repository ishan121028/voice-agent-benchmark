"""Typed research tools and the evidence provider they run against."""

from __future__ import annotations

import asyncio
from datetime import date
from typing import Any, Awaitable, Callable, Literal, Protocol

from pydantic import BaseModel, Field

from .evidence import Evidence, Snapshot

Metric = Literal[
    "revenue", "revenue_yoy_pct", "net_income", "operating_income", "gross_profit",
    "eps_diluted", "cash", "gross_margin_pct", "operating_margin_pct",
]
ALL_METRICS: tuple[str, ...] = Metric.__args__  # type: ignore[attr-defined]


class ProviderError(RuntimeError):
    """Retryable retrieval failure (timeout, 5xx, rate limit)."""


class ResolveCompanyArgs(BaseModel):
    query: str = Field(min_length=1, max_length=120, description="Company name or ticker as the user said it.")


class CompanyCandidate(BaseModel):
    ticker: str
    name: str


class ResolveCompanyResult(BaseModel):
    status: Literal["resolved", "ambiguous", "not_found"]
    candidates: list[CompanyCandidate]


class FetchEvidenceArgs(BaseModel):
    ticker: str = Field(pattern=r"^[A-Z][A-Z.\-]{0,5}$", description="Ticker returned by resolve_company.")
    metrics: list[Metric] | None = Field(default=None, description="Metrics to fetch; omit for all.")


class FetchEvidenceResult(BaseModel):
    ticker: str
    as_of: date
    evidence: list[Evidence]
    missing: list[str]
    stale: list[str] = Field(description="IDs of evidence older than its freshness window.")


class EvidenceProvider(Protocol):
    async def resolve(self, query: str) -> ResolveCompanyResult: ...
    async def fetch(self, ticker: str, metrics: list[str] | None) -> FetchEvidenceResult: ...


class FixtureProvider:
    """Serves the frozen SEC snapshot, with injectable delay and failures for tests."""

    def __init__(
        self,
        snapshot: Snapshot | None = None,
        *,
        today: date | None = None,
        fetch_delay_s: float = 0.0,
        fail_times: dict[str, int] | None = None,
    ) -> None:
        self.snapshot = snapshot or Snapshot.load()
        self.today = today or self.snapshot.snapshot_date
        self.fetch_delay_s = fetch_delay_s
        self.fail_times = dict(fail_times or {})
        self.fetch_calls: list[str] = []

    async def resolve(self, query: str) -> ResolveCompanyResult:
        hits = self.snapshot.search(query)
        status = "not_found" if not hits else "resolved" if len(hits) == 1 else "ambiguous"
        return ResolveCompanyResult(
            status=status, candidates=[CompanyCandidate(ticker=c.ticker, name=c.name) for c in hits]
        )

    async def fetch(self, ticker: str, metrics: list[str] | None) -> FetchEvidenceResult:
        self.fetch_calls.append(ticker)
        if self.fetch_delay_s:
            await asyncio.sleep(self.fetch_delay_s)
        if self.fail_times.get(ticker, 0) > 0:
            self.fail_times[ticker] -= 1
            raise ProviderError(f"upstream timeout fetching {ticker}")
        company = self.snapshot.by_ticker(ticker)
        wanted = list(metrics or ALL_METRICS)
        evidence = [e for e in (company.evidence if company else []) if e.metric in wanted]
        found = {e.metric for e in evidence}
        return FetchEvidenceResult(
            ticker=ticker,
            as_of=self.today,
            evidence=evidence,
            missing=[m for m in wanted if m not in found],
            stale=[e.id for e in evidence if e.is_stale(self.today)],
        )


class ToolSpec(BaseModel):
    name: str
    description: str
    args_model: type[BaseModel]
    run: Callable[[BaseModel], Awaitable[BaseModel]]

    model_config = {"arbitrary_types_allowed": True}

    def openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.args_model.model_json_schema(),
            },
        }


def build_tools(provider: EvidenceProvider) -> dict[str, ToolSpec]:
    async def resolve(args: ResolveCompanyArgs) -> ResolveCompanyResult:
        return await provider.resolve(args.query)

    async def fetch(args: FetchEvidenceArgs) -> FetchEvidenceResult:
        return await provider.fetch(args.ticker, args.metrics)

    specs = [
        ToolSpec(
            name="resolve_company",
            description="Resolve a spoken company name or ticker to a listed US company. Call before fetch_evidence.",
            args_model=ResolveCompanyArgs,
            run=resolve,
        ),
        ToolSpec(
            name="fetch_evidence",
            description="Fetch dated financial figures from SEC filings for a resolved ticker.",
            args_model=FetchEvidenceArgs,
            run=fetch,
        ),
    ]
    return {s.name: s for s in specs}
