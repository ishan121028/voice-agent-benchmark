"""Freeze SEC EDGAR XBRL facts into a reproducible evidence snapshot.

Usage: uv run python -m evals.build_evidence_fixtures
Writes evals/fixtures/evidence/sec_snapshot.json. Re-run only when you intend to
refresh the benchmark fixtures; committed snapshots keep runs comparable.
"""

from __future__ import annotations

import json
import os
import time
from datetime import date, timedelta
from pathlib import Path

import httpx

OUT = Path(__file__).parent / "fixtures" / "evidence" / "sec_snapshot.json"
USER_AGENT = os.environ.get("SEC_USER_AGENT", "Voice Agent Benchmark admin@example.org")

COMPANIES = [
    {"ticker": "NVDA", "cik": 1045810, "name": "NVIDIA Corporation", "aliases": ["nvidia"]},
    {"ticker": "AMD", "cik": 2488, "name": "Advanced Micro Devices, Inc.", "aliases": ["advanced micro devices"]},
    {"ticker": "AAPL", "cik": 320193, "name": "Apple Inc.", "aliases": ["apple"]},
    {"ticker": "MSFT", "cik": 789019, "name": "Microsoft Corporation", "aliases": ["microsoft"]},
    {"ticker": "INTC", "cik": 50863, "name": "Intel Corporation", "aliases": ["intel"]},
    # Two share classes of one issuer: "Alphabet"/"Google" is deliberately ambiguous.
    {"ticker": "GOOGL", "cik": 1652044, "name": "Alphabet Inc. Class A", "aliases": ["alphabet", "google", "class a"]},
    {"ticker": "GOOG", "cik": 1652044, "name": "Alphabet Inc. Class C", "aliases": ["alphabet", "google", "class c"]},
    # Files IFRS 20-Fs, so it has no us-gaap facts: a natural "missing data" case.
    {"ticker": "TSM", "cik": 1046179, "name": "Taiwan Semiconductor Manufacturing Company Limited", "aliases": ["tsmc", "taiwan semiconductor"]},
]

DURATION_METRICS = {
    "revenue": ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet"],
    "net_income": ["NetIncomeLoss"],
    "operating_income": ["OperatingIncomeLoss"],
    "gross_profit": ["GrossProfit"],
    "eps_diluted": ["EarningsPerShareDiluted"],
}
INSTANT_METRICS = {"cash": ["CashAndCashEquivalentsAtCarryingValue"]}
FORMS = {"10-K", "10-Q", "10-K/A", "10-Q/A"}


def _entries(facts: dict, concepts: list[str]) -> list[dict]:
    gaap = facts.get("facts", {}).get("us-gaap", {})
    out = []
    for concept in concepts:
        for unit, rows in gaap.get(concept, {}).get("units", {}).items():
            for row in rows:
                if row.get("form") in FORMS:
                    out.append({**row, "unit": unit, "concept": concept})
    return out


def _period_type(row: dict) -> str | None:
    if "start" not in row:
        return "instant"
    days = (date.fromisoformat(row["end"]) - date.fromisoformat(row["start"])).days
    if 350 <= days <= 380:
        return "annual"
    if 80 <= days <= 100:
        return "quarter"
    return None


def _latest_by_end(rows: list[dict]) -> dict[str, dict]:
    """One row per period end, preferring the most recently filed value."""
    by_end: dict[str, dict] = {}
    for row in sorted(rows, key=lambda r: r["filed"]):
        by_end[row["end"]] = row
    return by_end


def _evidence(ticker: str, cik: int, metric: str, ptype: str, row: dict) -> dict:
    accn = row["accn"].replace("-", "")
    return {
        "id": f"{ticker}-{metric}-{ptype[0].upper()}-{row['end']}",
        "ticker": ticker,
        "metric": metric,
        "period_type": ptype,
        "period_start": row.get("start"),
        "period_end": row["end"],
        "value": row["val"],
        "unit": "USD/share" if row["unit"] == "USD/shares" else row["unit"],
        "source": f"SEC {row['form']} ({row['concept']})",
        "url": f"https://www.sec.gov/Archives/edgar/data/{cik}/{accn}/",
        "filed": row["filed"],
        "derived_from": [],
    }


def _year_ago(by_end: dict[str, dict], end: str) -> dict | None:
    target = date.fromisoformat(end) - timedelta(days=365)
    for e, row in by_end.items():
        if abs((date.fromisoformat(e) - target).days) <= 15:
            return row
    return None


def build_company(company: dict, facts: dict) -> list[dict]:
    ticker, cik = company["ticker"], company["cik"]
    evidence: list[dict] = []
    latest: dict[tuple[str, str], dict] = {}

    for metric, concepts in DURATION_METRICS.items():
        rows = _entries(facts, concepts)
        for ptype in ("annual", "quarter"):
            by_end = _latest_by_end([r for r in rows if _period_type(r) == ptype])
            if not by_end:
                continue
            end = max(by_end)
            ev = _evidence(ticker, cik, metric, ptype, by_end[end])
            evidence.append(ev)
            latest[(metric, ptype)] = ev
            if metric == "revenue" and (prior := _year_ago(by_end, end)):
                prior_ev = _evidence(ticker, cik, metric, ptype, prior)
                evidence.append(prior_ev)
                evidence.append({
                    **ev,
                    "id": f"{ticker}-revenue_yoy_pct-{ptype[0].upper()}-{end}",
                    "metric": "revenue_yoy_pct",
                    "value": round((ev["value"] / prior_ev["value"] - 1) * 100, 1),
                    "unit": "percent",
                    "source": "derived",
                    "derived_from": [ev["id"], prior_ev["id"]],
                })

    for metric, concepts in INSTANT_METRICS.items():
        by_end = _latest_by_end([r for r in _entries(facts, concepts) if _period_type(r) == "instant"])
        if by_end:
            evidence.append(_evidence(ticker, cik, metric, "instant", by_end[max(by_end)]))

    for numerator, name in (("gross_profit", "gross_margin_pct"), ("operating_income", "operating_margin_pct")):
        for ptype in ("annual", "quarter"):
            num, rev = latest.get((numerator, ptype)), latest.get(("revenue", ptype))
            if num and rev and num["period_end"] == rev["period_end"] and rev["value"]:
                evidence.append({
                    **num,
                    "id": f"{ticker}-{name}-{ptype[0].upper()}-{num['period_end']}",
                    "metric": name,
                    "value": round(num["value"] / rev["value"] * 100, 1),
                    "unit": "percent",
                    "source": "derived",
                    "derived_from": [num["id"], rev["id"]],
                })
    return evidence


def main() -> None:
    companies = []
    cache: dict[int, dict] = {}
    with httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=30) as client:
        for company in COMPANIES:
            cik = company["cik"]
            if cik not in cache:
                resp = client.get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json")
                resp.raise_for_status()
                cache[cik] = resp.json()
                time.sleep(0.2)  # stay well under SEC's 10 req/s fair-access limit
            evidence = build_company(company, cache[cik])
            companies.append({**company, "evidence": evidence})
            print(f"{company['ticker']:6} {len(evidence):3} evidence items")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "snapshot_date": date.today().isoformat(),
        "source": "SEC EDGAR XBRL companyfacts API",
        "companies": companies,
    }, indent=1))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
