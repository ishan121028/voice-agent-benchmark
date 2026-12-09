"""Freeze SEC EDGAR XBRL facts into a reproducible evidence snapshot.

Usage: uv run python -m evals.build_evidence_fixtures
Writes evals/fixtures/evidence/sec_snapshot.json. Re-run only when you intend to
refresh the benchmark fixtures; committed snapshots keep runs comparable.
"""

from __future__ import annotations

import json
import os
import time
from datetime import date
from pathlib import Path

import httpx

from backend.core.sec import FACTS_URL, build_company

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

def main() -> None:
    companies = []
    cache: dict[int, dict] = {}
    with httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=30) as client:
        for company in COMPANIES:
            cik = company["cik"]
            if cik not in cache:
                resp = client.get(FACTS_URL.format(cik=cik))
                resp.raise_for_status()
                cache[cik] = resp.json()
                time.sleep(0.2)  # stay well under SEC's 10 req/s fair-access limit
            evidence = build_company(company["ticker"], cik, cache[cik])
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
