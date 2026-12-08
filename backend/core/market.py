"""Daily share-price data (OHLCV bars) and the citable evidence derived from it.

The benchmark uses a frozen snapshot (evals/fixtures/market/daily_bars.json) so runs are reproducible;
the demo can use live bars from Yahoo Finance's public chart endpoint instead (`--market live`).
Every figure a tool returns is an Evidence record, so the grounding check covers prices exactly like filings.
"""

from __future__ import annotations

import asyncio
import json
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Protocol

import httpx
from pydantic import BaseModel

from .evidence import Evidence, ProviderError

DEFAULT_MARKET = Path(__file__).resolve().parents[2] / "evals" / "fixtures" / "market" / "daily_bars.json"
YAHOO_CHART = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
YAHOO_SOURCE = "Yahoo Finance daily bars"
TRADING_DAYS_PER_YEAR = 252


class Bar(BaseModel):
    day: date
    open: float
    high: float
    low: float
    close: float
    volume: int


def parse_yahoo_chart(payload: dict[str, Any]) -> list[Bar]:
    """Daily bars from a Yahoo chart response, oldest first, skipping days with missing fields."""
    result = (payload.get("chart") or {}).get("result") or []
    if not result:
        err = (payload.get("chart") or {}).get("error") or {}
        raise ProviderError(f"no price data: {err.get('description') or 'empty response'}")
    r = result[0]
    offset = int(r.get("meta", {}).get("gmtoffset", 0))
    q = (r.get("indicators", {}).get("quote") or [{}])[0]
    bars = []
    for i, ts in enumerate(r.get("timestamp") or []):
        row = [q.get(k, [None] * (i + 1))[i] for k in ("open", "high", "low", "close", "volume")]
        if any(v is None for v in row):
            continue
        day = datetime.fromtimestamp(ts + offset, tz=timezone.utc).date()
        bars.append(Bar(day=day, open=round(row[0], 4), high=round(row[1], 4), low=round(row[2], 4),
                        close=round(row[3], 4), volume=int(row[4])))
    return bars


class MarketProvider(Protocol):
    source: str

    async def bars(self, ticker: str) -> list[Bar]: ...


class FixtureMarket:
    """Frozen daily bars, cut off at `today` so a benchmark never sees prices from its own future."""

    def __init__(self, path: Path | str = DEFAULT_MARKET, *, today: date | None = None) -> None:
        data = json.loads(Path(path).read_text())
        self.source = data["source"]
        self.today = today
        self._bars = {t: [Bar(day=r[0], open=r[1], high=r[2], low=r[3], close=r[4], volume=r[5]) for r in rows]
                      for t, rows in data["tickers"].items()}

    async def bars(self, ticker: str) -> list[Bar]:
        rows = self._bars.get(ticker, [])
        return [b for b in rows if self.today is None or b.day <= self.today]


class YahooMarket:
    """Live daily bars (about one year), cached briefly so one turn doesn't refetch."""

    source = YAHOO_SOURCE

    def __init__(self, *, ttl_s: float = 60.0, timeout_s: float = 4.0, client: httpx.AsyncClient | None = None) -> None:
        self.ttl_s, self.timeout_s, self._client = ttl_s, timeout_s, client
        self._cache: dict[str, tuple[float, list[Bar]]] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    async def bars(self, ticker: str) -> list[Bar]:
        async with self._locks.setdefault(ticker, asyncio.Lock()):
            hit = self._cache.get(ticker)
            if hit and time.monotonic() - hit[0] < self.ttl_s:
                return hit[1]
            client = self._client or httpx.AsyncClient(timeout=self.timeout_s, headers={"User-Agent": "Mozilla/5.0"})
            try:
                resp = await client.get(YAHOO_CHART.format(symbol=ticker.replace(".", "-")),
                                        params={"range": "1y", "interval": "1d"})
                if resp.status_code >= 500 or resp.status_code == 429:
                    raise ProviderError(f"price service returned {resp.status_code}")
                bars = parse_yahoo_chart(resp.json())
            except httpx.HTTPError as exc:
                raise ProviderError(f"price service unreachable: {exc!r}") from exc
            finally:
                if self._client is None:
                    await client.aclose()
            self._cache[ticker] = (time.monotonic(), bars)
            return bars


# --- evidence derived from bars ------------------------------------------------------------------

def _ev(ticker: str, metric: str, kind: str, end: date, value: float, unit: str, source: str,
        start: date | None = None, derived_from: list[str] | None = None) -> Evidence:
    letter = {"day": "D", "window": "W"}[kind]
    return Evidence(id=f"{ticker}-{metric}-{letter}-{end.isoformat()}", ticker=ticker, metric=metric,
                    period_type=kind, period_start=start, period_end=end, value=value, unit=unit, source=source,
                    derived_from=derived_from or [])


def quote_evidence(ticker: str, bars: list[Bar], source: str) -> list[Evidence]:
    """Latest session: close, change vs previous close, volume, day range, and the 52-week range."""
    if not bars:
        return []
    last = bars[-1]
    close = _ev(ticker, "close", "day", last.day, last.close, "USD/share", source)
    out = [close,
           _ev(ticker, "volume", "day", last.day, last.volume, "shares", source),
           _ev(ticker, "day_high", "day", last.day, last.high, "USD/share", source),
           _ev(ticker, "day_low", "day", last.day, last.low, "USD/share", source)]
    if len(bars) >= 2:
        prev = bars[-2]
        prev_ev = _ev(ticker, "close", "day", prev.day, prev.close, "USD/share", source)
        out += [prev_ev,
                _ev(ticker, "change", "day", last.day, round(last.close - prev.close, 4), "USD/share", "derived",
                    derived_from=[close.id, prev_ev.id]),
                _ev(ticker, "change_pct", "day", last.day, round((last.close / prev.close - 1) * 100, 2), "percent",
                    "derived", derived_from=[close.id, prev_ev.id])]
    year = bars[-TRADING_DAYS_PER_YEAR:]
    if len(year) >= 20:
        out += [_ev(ticker, "high_52w", "window", last.day, max(b.high for b in year), "USD/share", source, year[0].day),
                _ev(ticker, "low_52w", "window", last.day, min(b.low for b in year), "USD/share", source, year[0].day)]
    return out


def history_evidence(ticker: str, bars: list[Bar], days: int, source: str) -> list[Evidence]:
    """Performance over the last `days` trading sessions: start/end close, return, range and average volume."""
    window = bars[-(days + 1):]  # include the close before the window so the return spans `days` sessions
    if len(window) < 2:
        return []
    first, last = window[0], window[-1]
    span = window[1:]
    start = _ev(ticker, "close", "day", first.day, first.close, "USD/share", source)
    end = _ev(ticker, "close", "day", last.day, last.close, "USD/share", source)
    n = len(span)
    return [start, end,
            _ev(ticker, f"return_{n}d", "window", last.day, round((last.close / first.close - 1) * 100, 2), "percent",
                "derived", first.day, [start.id, end.id]),
            _ev(ticker, f"high_{n}d", "window", last.day, max(b.high for b in span), "USD/share", source, first.day),
            _ev(ticker, f"low_{n}d", "window", last.day, min(b.low for b in span), "USD/share", source, first.day),
            _ev(ticker, f"avg_volume_{n}d", "window", last.day, round(sum(b.volume for b in span) / n), "shares",
                source, first.day)]


def snapshot_rows(bars: list[Bar]) -> list[list[Any]]:
    return [[b.day.isoformat(), b.open, b.high, b.low, b.close, b.volume] for b in bars]


def cutoff(bars: list[Bar], today: date) -> list[Bar]:
    return [b for b in bars if b.day <= today and b.day > today - timedelta(days=400)]
