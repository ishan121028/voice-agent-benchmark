"""Live SEC EDGAR data for any US-listed company: lookup from SEC's ticker list, figures from XBRL companyfacts."""

from __future__ import annotations

import asyncio
import difflib
import os
import re
import time
from dataclasses import dataclass
from datetime import date, timedelta

import httpx

from .evidence import Evidence, ProviderError
from .tools import (
    ALL_METRICS,
    CompanyCandidate,
    FetchEvidenceResult,
    ResolveCompanyResult,
)

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"

DURATION_METRICS = {
    "revenue": ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet"],
    "net_income": ["NetIncomeLoss"],
    "operating_income": ["OperatingIncomeLoss"],
    "gross_profit": ["GrossProfit"],
    "eps_diluted": ["EarningsPerShareDiluted"],
}
INSTANT_METRICS = {"cash": ["CashAndCashEquivalentsAtCarryingValue"]}
FORMS = {"10-K", "10-Q", "10-K/A", "10-Q/A"}

# Brand names that aren't the registrant's name.
ALIASES = {"google": "GOOGL", "alphabet": "GOOGL", "facebook": "META", "instagram": "META", "whatsapp": "META",
           "tsmc": "TSM", "taiwan semiconductor": "TSM", "berkshire": "BRK-B", "jp morgan": "JPM", "chase": "JPM",
           "coke": "KO", "coca cola": "KO", "pepsi": "PEP", "walmart": "WMT", "disney": "DIS", "youtube": "GOOGL",
           "aws": "AMZN", "tik tok": "", "openai": ""}
_SUFFIX = re.compile(r"\b(inc|incorporated|corp|corporation|co|company|companies|ltd|limited|plc|holdings?|group|"
                     r"nv|sa|ag|se|the|class [a-z]|com|de)\b")


def _norm(name: str) -> str:
    text = re.sub(r"/[a-z]{2,3}/?", " ", name.lower())  # "/DE/" state of incorporation
    text = re.sub(r"'s\b", "", text)
    text = re.sub(r"[^a-z0-9 ]+", " ", text.replace("&", " and "))
    return " ".join(_SUFFIX.sub(" ", text).split())


# ------------------------------------------------------------------ companyfacts -> evidence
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


def build_company(ticker: str, cik: int, facts: dict) -> list[dict]:
    """The latest annual and quarterly figures (plus growth and margins) from a companyfacts document."""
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
                if prior_ev["value"]:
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


# ------------------------------------------------------------------ provider
_TITLE_SUFFIX = re.compile(r"(?:[\s,]+(?:inc|incorporated|corp|corporation|co|company|ltd|limited|plc|sa|nv|ag|se|lp|llc|"
                     r"holdings?|group|com|the|/[a-z]+/?|\.)\.?)+$", re.IGNORECASE)
_KEEP_CAPS = {"AMD", "IBM", "AT&T", "JPMORGAN", "3M", "UPS", "HP", "PG&E", "CSX", "AES", "ASML", "AMC", "CVS"}


_OPENERS = {"what", "how", "tell", "buy", "sell", "show", "give", "compare", "check", "is", "are", "can", "could",
            "should", "would", "do", "does", "and", "also", "okay", "ok", "yes", "yeah", "no", "so", "hey", "please",
            "get", "add", "remove", "set", "cancel", "place", "put", "let", "my", "what's", "how's", "which", "any",
            "the", "about", "watch", "alert", "target", "block", "match", "best", "general", "first", "united"}


_GENERIC_TAIL = {"technologies", "technology", "platforms", "wholesale", "motor", "systems", "software", "brands",
                 "therapeutics", "pharmaceuticals", "entertainment", "networks", "communications", "enterprises",
                 "industries", "labs", "solutions", "interactive", "worldwide", "international"}
_GENERIC_HEAD = {"general", "american", "united", "international", "first", "national", "advanced", "applied",
                 "texas", "digital"}


def spoken_name(title: str, ticker: str = "") -> str:
    """How a person says an SEC company title: "NVIDIA CORP" -> "Nvidia", "AMAZON COM INC" -> "Amazon", and
    "ADVANCED MICRO DEVICES INC" (AMD) -> "AMD" when the ticker is the name's initials."""
    name = _TITLE_SUFFIX.sub("", title.strip()).strip(" ,.&") or title
    if name.isupper():
        name = " ".join(w if w in _KEEP_CAPS else w.title() for w in name.split())
    words = name.split()
    if len(words) > 1 and ticker and "".join(w[0] for w in words).upper() == ticker.upper():
        return ticker.upper()
    if len(words) > 1 and words[-1].lower() in _GENERIC_TAIL and words[0].lower() not in _GENERIC_HEAD:
        name = " ".join(words[:-1])  # "Palantir Technologies" -> "Palantir", "Costco Wholesale" -> "Costco"
    return name.replace("JPMORGAN", "JPMorgan")


@dataclass(frozen=True)
class Listing:
    ticker: str
    cik: int
    name: str
    norm: str
    rank: int  # SEC lists roughly by size; earlier wins a tie


class SECProvider:
    """EvidenceProvider backed by SEC EDGAR, fetched live (cached briefly)."""

    def __init__(self, *, user_agent: str | None = None, timeout_s: float = 8.0, facts_ttl_s: float = 6 * 3600,
                 client: httpx.AsyncClient | None = None) -> None:
        self.user_agent = user_agent or os.getenv("SEC_USER_AGENT", "Voice Agent admin@example.org")
        self.timeout_s, self.facts_ttl_s, self._client = timeout_s, facts_ttl_s, client
        self._listings: list[Listing] | None = None
        self._listed_at = 0.0
        self._facts: dict[int, tuple[float, dict]] = {}
        self._lock = asyncio.Lock()

    @property
    def today(self) -> date:
        return date.today()

    async def _get(self, url: str) -> dict:
        client = self._client or httpx.AsyncClient(timeout=self.timeout_s, headers={"User-Agent": self.user_agent})
        try:
            resp = await client.get(url)
            if resp.status_code == 404:
                return {}
            if resp.status_code >= 400:
                raise ProviderError(f"SEC returned {resp.status_code}")
            return resp.json()
        except httpx.HTTPError as exc:
            raise ProviderError(f"SEC unreachable: {exc!r}") from exc
        finally:
            if self._client is None:
                await client.aclose()

    async def listings(self) -> list[Listing]:
        async with self._lock:
            if self._listings is None or time.monotonic() - self._listed_at > 24 * 3600:
                data = await self._get(TICKERS_URL)
                self._listings = [Listing(r["ticker"].upper(), int(r["cik_str"]), r["title"], _norm(r["title"]), i)
                                  for i, r in enumerate(data.values())]
                self._listed_at = time.monotonic()
            return self._listings

    async def universe(self, n: int = 30) -> list[str]:
        """The n largest listed companies (SEC orders its ticker file roughly by size), one ticker per issuer."""
        seen, out = set(), []
        for x in await self.listings():
            if x.cik not in seen:
                seen.add(x.cik)
                out.append(x.ticker)
            if len(out) == n:
                break
        return out

    async def resolve(self, query: str) -> ResolveCompanyResult:
        listings = await self.listings()
        hit = self._match(query, listings)
        if hit is None:
            return ResolveCompanyResult(status="not_found", candidates=[])
        return ResolveCompanyResult(status="resolved", candidates=[CompanyCandidate(ticker=hit.ticker, name=spoken_name(hit.name, hit.ticker))])

    async def mentions(self, text: str) -> list[CompanyCandidate]:
        """Companies named outright in an utterance ("Tell me about Tesla" -> TSLA), so the model can skip a
        resolve_company round trip. Only capitalized names and all-caps tickers count, matched exactly against
        well-known listings; anything fuzzier is left to resolve_company."""
        listings = await self.listings()
        top = listings[:3000]
        by_norm: dict[str, Listing] = {}
        for x in top:
            by_norm.setdefault(x.norm, x)
        for x in top[:1000]:
            first = x.norm.split(" ")[0]
            if len(first) >= 4:
                by_norm.setdefault(first, x)
        by_ticker = {x.ticker: x for x in listings}
        found: dict[str, CompanyCandidate] = {}

        def add(x: Listing | None) -> None:
            if x is not None and x.ticker not in found:
                found[x.ticker] = CompanyCandidate(ticker=x.ticker, name=spoken_name(x.name, x.ticker))

        for sentence in re.split(r"[.?!]+", text):
            words = re.findall(r"[A-Za-z][\w&'.-]*", sentence)
            runs: list[list[str]] = [[]]
            for i, w in enumerate(words):
                cap = w[0].isupper() and w != "I" and not (i == 0 and w.lower() in _OPENERS)
                if cap:
                    runs[-1].append(w)
                elif runs[-1]:
                    runs.append([])
            for run in (r for r in runs if r):
                if len(run) == 1 and run[0].isupper() and len(run[0]) >= 2 and run[0] in by_ticker:
                    add(by_ticker[run[0]])
                    continue
                i = 0
                while i < len(run):
                    for j in range(len(run), i, -1):
                        q = _norm(" ".join(run[i:j]))
                        if q in ALIASES:
                            add(by_ticker.get(ALIASES[q]) if ALIASES[q] else None)
                            break
                        if q in by_norm:
                            add(by_norm[q])
                            break
                    i = j if j > i else i + 1
        return list(found.values())

    @staticmethod
    def _match(query: str, listings: list[Listing]) -> Listing | None:
        raw = query.strip()
        by_ticker = {x.ticker: x for x in listings}
        symbol = raw.upper().replace(".", "-").lstrip("$")
        if symbol in by_ticker and (raw.isupper() or len(symbol) <= 5 and _norm(raw) not in {x.norm for x in listings}):
            return by_ticker[symbol]
        q = _norm(raw)
        if not q:
            return None
        if q in ALIASES:
            return by_ticker.get(ALIASES[q]) if ALIASES[q] else None
        exact = [x for x in listings if x.norm == q]
        if exact:
            return exact[0]
        prefix = [x for x in listings if x.norm.startswith(q + " ")]
        if prefix:
            return prefix[0]
        if symbol in by_ticker:
            return by_ticker[symbol]
        # A misheard or misspelled name ("Nvidea"): the closest name among listed companies.
        names: dict[str, Listing] = {}
        for x in listings[:3000]:  # well-known companies only, so a typo doesn't land on an obscure one
            names.setdefault(x.norm, x)
            names.setdefault(x.norm.split(" ")[0], x)
        close = difflib.get_close_matches(q, list(names), n=1, cutoff=0.8)
        return names[close[0]] if close else None

    async def fetch(self, ticker: str, metrics: list[str] | None) -> FetchEvidenceResult:
        wanted = list(metrics or ALL_METRICS)
        listing = next((x for x in await self.listings() if x.ticker == ticker.upper()), None)
        rows: list[dict] = []
        if listing is not None:
            hit = self._facts.get(listing.cik)
            if hit and time.monotonic() - hit[0] < self.facts_ttl_s:
                facts = hit[1]
            else:
                facts = await self._get(FACTS_URL.format(cik=listing.cik))
                self._facts[listing.cik] = (time.monotonic(), facts)
            rows = build_company(listing.ticker, listing.cik, facts) if facts else []
        evidence = [Evidence.model_validate(r) for r in rows if r["metric"] in wanted]
        found = {e.metric for e in evidence}
        today = self.today
        return FetchEvidenceResult(ticker=ticker, as_of=today, evidence=evidence,
                                   missing=[m for m in wanted if m not in found],
                                   stale=[e.id for e in evidence if e.is_stale(today)])
