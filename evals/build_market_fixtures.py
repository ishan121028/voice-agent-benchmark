"""Freeze about a year of daily share prices into a reproducible market snapshot.

Usage: uv run python -m evals.build_market_fixtures
Writes evals/fixtures/market/daily_bars.json, cut off at the SEC snapshot date so the
benchmark never sees prices from after its own "today". Re-run only to refresh fixtures.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import httpx

from backend.core.market import DEFAULT_MARKET, YAHOO_CHART, YAHOO_SOURCE, cutoff, parse_yahoo_chart, snapshot_rows

SEC = Path(__file__).parent / "fixtures" / "evidence" / "sec_snapshot.json"
TICKERS = ["NVDA", "AMD", "AAPL", "MSFT", "INTC", "GOOGL", "GOOG", "TSM"]


def main(out: Path = DEFAULT_MARKET) -> None:
    today = date.fromisoformat(json.loads(SEC.read_text())["snapshot_date"])
    tickers = {}
    with httpx.Client(timeout=15, headers={"User-Agent": "Mozilla/5.0"}) as client:
        for t in TICKERS:
            resp = client.get(YAHOO_CHART.format(symbol=t), params={"range": "2y", "interval": "1d"})
            resp.raise_for_status()
            bars = cutoff(parse_yahoo_chart(resp.json()), today)
            if not bars:
                raise SystemExit(f"no bars for {t} up to {today}")
            tickers[t] = snapshot_rows(bars)
            print(f"{t}: {len(bars)} bars, {bars[0].day} to {bars[-1].day}, last close {bars[-1].close}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"source": f"{YAHOO_SOURCE} (frozen {today.isoformat()})", "snapshot_date":
                               today.isoformat(), "tickers": tickers}, separators=(",", ":")) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
