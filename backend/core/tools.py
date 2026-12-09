"""Typed research tools and the evidence provider they run against."""

from __future__ import annotations

import asyncio
import hashlib
from datetime import date
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Literal, Protocol

from pydantic import BaseModel, Field, model_validator

from .evidence import Evidence, ProviderError, Snapshot

if TYPE_CHECKING:
    from .broker import PaperAccount
    from .market import MarketProvider
    from .memory import UserMemory

Metric = Literal[
    "revenue", "revenue_yoy_pct", "net_income", "operating_income", "gross_profit",
    "eps_diluted", "cash", "gross_margin_pct", "operating_margin_pct",
]
ALL_METRICS: tuple[str, ...] = Metric.__args__  # type: ignore[attr-defined]
TICKER = r"^[A-Z][A-Z.\-]{0,5}$"
EVIDENCE_ID = r"^[A-Z][A-Z0-9.\-]*-[a-z0-9_]+-[AQIDW]-\d{4}-\d{2}-\d{2}$"

METRIC_DEFINITIONS: dict[str, str] = {
    "revenue": "Revenue is the money a company brings in from selling its products and services, before any costs.",
    "revenue_yoy_pct": "Year-over-year revenue growth compares revenue for a period with the same period a year earlier.",
    "net_income": "Net income is the profit left after every cost, interest payment and tax. It is the bottom line.",
    "operating_income": "Operating income is profit from the core business: revenue minus the cost of sales and operating "
                        "expenses, before interest and taxes.",
    "gross_profit": "Gross profit is revenue minus the direct cost of making what was sold.",
    "eps_diluted": "Diluted earnings per share is net income divided by the share count, including shares that options "
                   "and convertibles could create.",
    "cash": "Cash and cash equivalents is the money a company holds, plus very short-term, very safe investments.",
    "gross_margin_pct": "Gross margin is gross profit as a share of revenue. It shows how much of each sale is left "
                        "after the direct cost of making it.",
    "operating_margin_pct": "Operating margin is operating income as a share of revenue. It shows how much of each sale "
                            "the core business keeps as profit.",
    "share_price": "The share price is what one share last traded for. The daily change compares the closing price "
                   "with the previous day's close.",
    "volume": "Volume is the number of shares that changed hands during a trading day.",
    "price_to_earnings": "The price-to-earnings ratio is the share price divided by earnings per share. It shows how "
                         "much investors pay for each dollar of profit.",
}
ExplainableMetric = Literal[tuple(METRIC_DEFINITIONS)]  # type: ignore[valid-type]


class ResolveCompanyArgs(BaseModel):
    query: str = Field(min_length=1, max_length=120, description="Company name or ticker as the user said it.")


class RememberArgs(BaseModel):
    note: str = Field(min_length=2, max_length=200, description="The note, in the third person.")


class RememberResult(BaseModel):
    saved: str


class ForgetArgs(BaseModel):
    about: str = Field(min_length=2, max_length=80, description="Words from the note to delete, e.g. 'Apple'.")


class ForgetResult(BaseModel):
    removed: list[str]


class CompanyCandidate(BaseModel):
    ticker: str
    name: str


class ResolveCompanyResult(BaseModel):
    status: Literal["resolved", "ambiguous", "not_found"]
    candidates: list[CompanyCandidate]


class FetchEvidenceArgs(BaseModel):
    ticker: str = Field(pattern=TICKER, description="Ticker symbol, e.g. NVDA.")
    metrics: list[Metric] | None = Field(default=None, description="Metrics to fetch; omit for all.")


class FetchEvidenceResult(BaseModel):
    ticker: str
    as_of: date
    evidence: list[Evidence]
    missing: list[str]
    stale: list[str] = Field(description="IDs of evidence older than its freshness window.")


class CompareCompaniesArgs(BaseModel):
    tickers: list[str] = Field(min_length=2, max_length=4, description="Ticker symbols, e.g. [\"NVDA\", \"AMD\"].")
    metric: Metric = Field(description="The one metric to compare.")

    @model_validator(mode="after")
    def _check(self) -> "CompareCompaniesArgs":
        import re
        bad = [t for t in self.tickers if not re.match(TICKER, t)]
        if bad:
            raise ValueError(f"invalid tickers {bad}")
        if len(set(self.tickers)) != len(self.tickers):
            raise ValueError("tickers must be different")
        return self


class EvidenceListResult(BaseModel):
    """Any tool result that carries citable figures."""
    evidence: list[Evidence]
    missing: list[str] = Field(default_factory=list)
    stale: list[str] = Field(default_factory=list, description="IDs of evidence older than its freshness window.")


class CompareCompaniesResult(EvidenceListResult):
    metric: str
    as_of: date


class CalculateArgs(BaseModel):
    operation: Literal["ratio", "difference", "percent_change"] = Field(
        description="ratio = a / b; difference = a - b; percent_change = (a - b) / |b| as a percent.")
    a: str = Field(pattern=EVIDENCE_ID, description="Evidence ID of the first figure.")
    b: str = Field(pattern=EVIDENCE_ID, description="Evidence ID of the second figure.")


class CalculateResult(EvidenceListResult):
    expression: str


class ExplainMetricArgs(BaseModel):
    metric: ExplainableMetric = Field(description="The financial term to define.")


class ExplainMetricResult(BaseModel):
    metric: str
    definition: str


class GetQuoteArgs(BaseModel):
    ticker: str = Field(pattern=TICKER, description="Ticker symbol, e.g. NVDA.")


class QuoteResult(EvidenceListResult):
    ticker: str
    source: str


class GetPriceHistoryArgs(BaseModel):
    ticker: str = Field(pattern=TICKER, description="Ticker symbol, e.g. NVDA.")
    days: int = Field(ge=2, le=252, description="Trading days to look back: 5 is a week, 21 a month, 252 a year.")


class PriceHistoryResult(EvidenceListResult):
    ticker: str
    days: int
    source: str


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


ToolContext = dict[str, Evidence]  # evidence already retrieved this session, by ID


class ToolSpec(BaseModel):
    name: str
    description: str
    args_model: type[BaseModel]
    run: Callable[[BaseModel, ToolContext], Awaitable[BaseModel]]
    ack: str | None = None  # spoken while the tool runs; {name}/{names} are filled in by the workflow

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


class ToolInputError(ValueError):
    """The call was well-formed but cannot be computed (e.g. dividing by zero). Not retried."""


def _calc_id(op: str, a: Evidence, b: Evidence) -> str:
    h = hashlib.sha1(f"{op}|{a.id}|{b.id}".encode()).hexdigest()[:6]
    letter = {"annual": "A", "quarter": "Q", "instant": "I", "day": "D", "window": "W"}[a.period_type]
    return f"{a.ticker}-{op}_{h}-{letter}-{a.period_end.isoformat()}"


def calculate(args: CalculateArgs, known: ToolContext) -> CalculateResult:
    a, b = known[args.a], known[args.b]
    if args.operation in ("ratio", "percent_change") and b.value == 0:
        raise ToolInputError(f"{b.id} is zero, so a {args.operation} is undefined.")
    if args.operation == "ratio":
        value, unit, expr = a.value / b.value, "ratio", f"{a.id} / {b.id}"
    elif args.operation == "difference":
        value, unit, expr = a.value - b.value, a.unit, f"{a.id} - {b.id}"
    else:
        value, unit, expr = (a.value - b.value) / abs(b.value) * 100, "percent", f"({a.id} - {b.id}) / |{b.id}|"
    ev = Evidence(id=_calc_id(args.operation, a, b), ticker=a.ticker, metric=args.operation, period_type=a.period_type,
                  period_start=a.period_start, period_end=a.period_end, value=round(value, 6), unit=unit,
                  source=f"calculated: {expr}", derived_from=[a.id, b.id])
    return CalculateResult(evidence=[ev], expression=expr)


def build_tools(provider: EvidenceProvider, market: "MarketProvider | None" = None,
                memory: "UserMemory | None" = None, account: "PaperAccount | None" = None) -> dict[str, ToolSpec]:
    from .market import history_evidence, quote_evidence

    async def resolve(args: ResolveCompanyArgs, _: ToolContext) -> ResolveCompanyResult:
        return await provider.resolve(args.query)

    async def fetch(args: FetchEvidenceArgs, _: ToolContext) -> FetchEvidenceResult:
        return await provider.fetch(args.ticker, args.metrics)

    async def compare(args: CompareCompaniesArgs, _: ToolContext) -> CompareCompaniesResult:
        results = await asyncio.gather(*(provider.fetch(t, [args.metric]) for t in args.tickers))
        return CompareCompaniesResult(
            metric=args.metric, as_of=results[0].as_of,
            evidence=[e for r in results for e in r.evidence],
            missing=[r.ticker for r in results if not r.evidence],
            stale=[i for r in results for i in r.stale],
        )

    async def calc(args: CalculateArgs, known: ToolContext) -> CalculateResult:
        return calculate(args, known)

    async def explain(args: ExplainMetricArgs, _: ToolContext) -> ExplainMetricResult:
        return ExplainMetricResult(metric=args.metric, definition=METRIC_DEFINITIONS[args.metric])

    specs = [
        ToolSpec(
            name="resolve_company",
            description="Resolve a spoken company name or ticker to a listed US company. Needed only when you "
                        "are not sure of the ticker.",
            args_model=ResolveCompanyArgs,
            run=resolve,
        ),
        ToolSpec(
            name="fetch_evidence",
            description="Fetch dated financial figures from SEC filings for a ticker.",
            args_model=FetchEvidenceArgs,
            run=fetch,
            ack="Pulling up {name}'s SEC filings.",
        ),
        ToolSpec(
            name="compare_companies",
            description="Fetch one SEC metric for two to four tickers, to compare them.",
            args_model=CompareCompaniesArgs,
            run=compare,
            ack="Comparing {names}.",
        ),
        ToolSpec(
            name="calculate",
            description="Compute a ratio, difference or percent change between two figures you already retrieved, "
                        "by evidence ID. Returns a new citable evidence ID. Use it instead of doing arithmetic.",
            args_model=CalculateArgs,
            run=calc,
        ),
        ToolSpec(
            name="explain_metric",
            description="Plain-language definition of a financial term. No company needed.",
            args_model=ExplainMetricArgs,
            run=explain,
        ),
    ]

    if market is not None:
        async def quote(args: GetQuoteArgs, _: ToolContext) -> QuoteResult:
            bars = await market.bars(args.ticker)
            return QuoteResult(ticker=args.ticker, source=market.source,
                               evidence=quote_evidence(args.ticker, bars, market.source),
                               missing=[] if bars else ["price"])

        async def history(args: GetPriceHistoryArgs, _: ToolContext) -> PriceHistoryResult:
            bars = await market.bars(args.ticker)
            ev = history_evidence(args.ticker, bars, args.days, market.source)
            return PriceHistoryResult(ticker=args.ticker, days=args.days, source=market.source, evidence=ev,
                                      missing=[] if ev else ["price_history"])

        specs += [
            ToolSpec(
                name="get_quote",
                description="Latest daily share price for a ticker: close, change from the previous close "
                            "in dollars and percent, volume, the day's high and low, and the 52-week high and low.",
                args_model=GetQuoteArgs,
                run=quote,
                ack="Checking {name}'s share price.",
            ),
            ToolSpec(
                name="get_price_history",
                description="Share-price performance over the last N trading days for a ticker: starting and "
                            "ending close, percent return, high, low and average daily volume.",
                args_model=GetPriceHistoryArgs,
                run=history,
                ack="Checking how {name}'s shares have moved.",
            ),
        ]
        specs += _market_extras(provider, market)
    if account is not None:
        specs += _account_tools(account)
    if memory is not None:
        async def remember(args: RememberArgs, _: ToolContext) -> RememberResult:
            return RememberResult(saved=memory.remember(args.note).text)

        async def forget(args: ForgetArgs, _: ToolContext) -> ForgetResult:
            return ForgetResult(removed=memory.forget(args.about))

        specs += [
            ToolSpec(
                name="remember",
                description="Save a short note about the user for future calls: their name, companies they own or "
                            "follow, or how they like answers. Use when they share something lasting or ask you to "
                            "remember it. Write it in the third person, e.g. 'Owns AMD and Apple shares'.",
                args_model=RememberArgs,
                run=remember,
            ),
            ToolSpec(
                name="forget",
                description="Delete saved notes about the user that contain these words, when they ask you to forget "
                            "something.",
                args_model=ForgetArgs,
                run=forget,
            ),
        ]
    return {s.name: s for s in specs}


def _market_extras(provider: EvidenceProvider, market: "MarketProvider") -> list[ToolSpec]:
    from .broker import MoversArgs, MoversResult, ValuationArgs, ValuationResult, movers, valuation

    async def value(args: ValuationArgs, _: ToolContext) -> ValuationResult:
        fetched = await provider.fetch(args.ticker, ["eps_diluted"])
        annual = sorted((e for e in fetched.evidence if e.period_type == "annual"), key=lambda e: e.period_end)
        return await valuation(args.ticker, market, annual[-1] if annual else None)

    async def move(args: MoversArgs, _: ToolContext) -> MoversResult:
        snapshot = getattr(provider, "snapshot", None)
        if hasattr(provider, "universe"):
            tickers = await provider.universe()
        else:
            tickers = [c.ticker for c in snapshot.companies] if snapshot is not None else []
        return await movers(tickers, market, args.limit)

    return [
        ToolSpec(name="get_valuation", args_model=ValuationArgs, run=value, ack="Working out {name}'s valuation.",
                 description="Price-to-earnings ratio for a ticker: latest close divided by annual diluted "
                             "earnings per share from SEC filings."),
        ToolSpec(name="get_market_movers", args_model=MoversArgs, run=move, ack="Checking the biggest movers.",
                 description="Biggest gainers and losers on the latest trading day among the largest US-listed companies, with "
                             "each close and percent change."),
    ]


def _account_tools(account: "PaperAccount") -> list[ToolSpec]:
    from .broker import AlertArgs, NoArgs, OrderRefArgs, PlaceOrderArgs, WatchlistArgs

    async def portfolio(_a: NoArgs, _: ToolContext):
        return await account.portfolio()

    async def place(args: PlaceOrderArgs, _: ToolContext):
        return await account.place(args)

    async def confirm(args: OrderRefArgs, _: ToolContext):
        return await account.confirm(args)

    async def cancel(args: OrderRefArgs, _: ToolContext):
        return await account.cancel(args)

    async def orders(_a: NoArgs, _: ToolContext):
        return await account.orders()

    async def watchlist(_a: NoArgs, _: ToolContext):
        return await account.watchlist()

    async def update_watchlist(args: WatchlistArgs, _: ToolContext):
        return await account.update_watchlist(args)

    async def set_alert(args: AlertArgs, _: ToolContext):
        return await account.set_alert(args)

    async def alerts(_a: NoArgs, _: ToolContext):
        return await account.alerts()

    return [
        ToolSpec(name="get_portfolio", args_model=NoArgs, run=portfolio, ack="Pulling up your portfolio.",
                 description="The user's account: cash, each holding's shares, value, average cost and gain, and "
                             "the account total."),
        ToolSpec(name="place_order", args_model=PlaceOrderArgs, run=place, ack="Setting up that order.",
                 description="Propose a buy or sell order for a ticker, at market or at a limit price. Nothing "
                             "trades yet: read back the order and estimated cost, then ask the user to confirm."),
        ToolSpec(name="confirm_order", args_model=OrderRefArgs, run=confirm, ack="Placing your order.",
                 description="Execute the pending order after the user said yes to it in their latest turn. Never in "
                             "the same turn as place_order."),
        ToolSpec(name="cancel_order", args_model=OrderRefArgs, run=cancel,
                 description="Cancel the pending or open order (or a given order ID)."),
        ToolSpec(name="list_orders", args_model=NoArgs, run=orders,
                 description="The user's recent orders and their status."),
        ToolSpec(name="get_watchlist", args_model=NoArgs, run=watchlist, ack="Pulling up your watchlist.",
                 description="The user's watchlist, with each ticker's latest close and daily percent change."),
        ToolSpec(name="update_watchlist", args_model=WatchlistArgs, run=update_watchlist, ack="Updating your watchlist.",
                 description="Add a ticker to the user's watchlist, or remove it."),
        ToolSpec(name="set_price_alert", args_model=AlertArgs, run=set_alert, ack="Setting up that alert.",
                 description="Alert the user when a ticker closes above or below a price."),
        ToolSpec(name="list_alerts", args_model=NoArgs, run=alerts,
                 description="The user's price alerts and whether the latest close has triggered them."),
    ]
