"""Deterministic, always-grounded spoken summaries built directly from evidence.

Used by the offline rule-based LLM and as the fallback when a model's draft fails grounding.
"""

from __future__ import annotations

from .evidence import Evidence


def _money(value: float) -> str:
    v = abs(value)
    for scale, word in ((1e12, "trillion"), (1e9, "billion"), (1e6, "million")):
        if v >= scale:
            return f"${v / scale:.1f} {word}"
    return f"${v:,.2f}"


def _date(ev: Evidence) -> str:
    return ev.period_end.strftime("%B %-d, %Y")


def _pick(evidence: list[Evidence], metric: str, period_type: str) -> Evidence | None:
    return next((e for e in evidence if e.metric == metric and e.period_type == period_type), None)


def compose_summary(name: str, evidence: list[Evidence], stale_ids: list[str]) -> str:
    if not evidence:
        return (
            f"I couldn't find US GAAP financial figures for {name} in its SEC data, "
            "so I won't guess at the numbers. I can try a different company."
        )

    parts: list[str] = [f"Here's {name}, based on its SEC filings."]
    q_rev, q_growth = _pick(evidence, "revenue", "quarter"), _pick(evidence, "revenue_yoy_pct", "quarter")
    a_rev, a_growth = _pick(evidence, "revenue", "annual"), _pick(evidence, "revenue_yoy_pct", "annual")
    rev, growth = (q_rev, q_growth) if q_rev else (a_rev, a_growth)
    span = "the quarter" if rev is q_rev else "the fiscal year"

    if rev:
        line = f"Revenue for {span} ended {_date(rev)} was {_money(rev.value)}"
        cites = [rev.id]
        if growth and growth.period_end == rev.period_end:
            direction = "up" if growth.value >= 0 else "down"
            line += f", {direction} {abs(growth.value):.1f}% from a year earlier"
            cites.append(growth.id)
        parts.append(line + " " + " ".join(f"[{c}]" for c in cites) + ".")

    margin = _pick(evidence, "operating_margin_pct", rev.period_type if rev else "quarter")
    income = _pick(evidence, "net_income", rev.period_type if rev else "quarter")
    if margin:
        parts.append(f"Operating margin for that period was {margin.value:.1f}% [{margin.id}].")
    if income:
        verb = "Net income was" if income.value >= 0 else "It reported a net loss of"
        parts.append(f"{verb} {_money(income.value)} [{income.id}].")

    # Opinion, labelled as such, derived only from the figures above.
    bull = bear = None
    if growth and growth.value >= 15:
        bull = "revenue is growing quickly"
        bear = "growth this fast is hard to sustain"
    elif growth and growth.value < 0:
        bull = "expectations are already low"
        bear = "revenue is shrinking"
    if income and income.value < 0:
        bear = "the business is losing money"
    if margin and margin.value >= 30:
        bull = bull or "margins are strong"
    if not bull:
        bull = "the business is profitable" if income and income.value >= 0 else "there is room to improve"
    bear = bear or "growth is modest"
    parts.append(
        f"My read, which is opinion rather than sourced fact: the strongest point in favor is that {bull}; "
        f"the main risk is that {bear}. Next quarter's revenue growth and margins would change my view."
    )

    stale = [e for e in evidence if e.id in stale_ids and e.id in {x.id for x in (rev, margin, income) if x}]
    if stale:
        oldest = min(stale, key=lambda e: e.period_end)
        parts.append(f"Note that these figures cover a period ending {_date(oldest)}, so they may be out of date [{oldest.id}].")
    parts.append("This covers the filings only, not the share price or valuation; ask me if you want the latest price.")
    return " ".join(parts)


# --- share prices, comparisons, definitions ----------------------------------------------------

LABELS = {
    "revenue": "revenue", "revenue_yoy_pct": "revenue growth", "net_income": "net income",
    "operating_income": "operating income", "gross_profit": "gross profit", "eps_diluted": "diluted earnings per share",
    "cash": "cash", "gross_margin_pct": "gross margin", "operating_margin_pct": "operating margin",
}
FUNDAMENTALS = set(LABELS)


def fmt(ev: Evidence) -> str:
    v = ev.value
    if ev.unit == "USD":
        return _money(v)
    if ev.unit == "USD/share":
        return f"${abs(v):,.2f}"
    if ev.unit == "percent":
        return f"{abs(v):.1f}%"
    if ev.unit == "shares":
        return f"{v / 1e6:.1f} million shares" if v >= 1e6 else f"{v:,.0f} shares"
    if ev.unit == "ratio":
        return f"{v:.1f} times"
    return f"{v:g} {ev.unit}"


def _cite(*evs: Evidence | None) -> str:
    return " ".join(f"[{e.id}]" for e in evs if e)


def _by_metric(evidence: list[Evidence]) -> dict[str, Evidence]:
    out: dict[str, Evidence] = {}
    for e in sorted(evidence, key=lambda e: e.period_end):
        out[e.metric] = e  # latest wins
    return out


def compose_quote(name: str, evidence: list[Evidence], stale_ids: list[str]) -> str:
    m = _by_metric(evidence)
    close = m.get("close")
    if not close:
        return f"I couldn't find share-price data for {name}, so I won't guess. I can try a different company."
    day = _date(close)
    chg, pct = m.get("change"), m.get("change_pct")
    if chg and pct and chg.period_end == close.period_end:
        move = "unchanged" if round(chg.value, 2) == 0 else (
            f"{'up' if chg.value > 0 else 'down'} {fmt(chg)}, or {fmt(pct)}, from the previous close")
        parts = [f"{name} closed at {fmt(close)} on {day}, {move} {_cite(close, chg, pct)}."]
    else:
        parts = [f"{name} closed at {fmt(close)} on {day} {_cite(close)}."]
    lo, hi, vol = m.get("day_low"), m.get("day_high"), m.get("volume")
    if lo and hi and vol:
        parts.append(f"The day's range was {fmt(lo)} to {fmt(hi)}, on volume of {fmt(vol)} {_cite(lo, hi, vol)}.")
    lo52, hi52 = m.get("low_52w"), m.get("high_52w")
    if lo52 and hi52:
        parts.append(f"Over the past year it traded between {fmt(lo52)} and {fmt(hi52)} {_cite(lo52, hi52)}.")
    if close.id in stale_ids:
        parts.append(f"That close is from {day}, so it may be out of date {_cite(close)}.")
    parts.append("That's the latest daily close, not a live intraday price.")
    return " ".join(parts)


def compose_history(name: str, evidence: list[Evidence], stale_ids: list[str]) -> str:
    closes = sorted((e for e in evidence if e.metric == "close"), key=lambda e: e.period_end)
    ret = next((e for e in evidence if e.metric.startswith("return_")), None)
    if len(closes) < 2 or not ret:
        return f"I couldn't find enough price history for {name}, so I won't guess."
    start = next((c for c in closes if c.id in ret.derived_from and c.period_end == ret.period_start), closes[0])
    end = next((c for c in closes if c.id in ret.derived_from and c.period_end == ret.period_end), closes[-1])
    direction = "up" if ret.value >= 0 else "down"
    parts = [f"From {_date(start)} to {_date(end)}, {name}'s shares went from {fmt(start)} to {fmt(end)}, "
             f"{direction} {fmt(ret)} {_cite(start, end, ret)}."]
    hi = next((e for e in evidence if e.metric.startswith("high_") and e.metric != "high_52w"), None)
    lo = next((e for e in evidence if e.metric.startswith("low_") and e.metric != "low_52w"), None)
    avg = next((e for e in evidence if e.metric.startswith("avg_volume_")), None)
    if hi and lo:
        parts.append(f"Over that stretch the high was {fmt(hi)} and the low was {fmt(lo)} {_cite(hi, lo)}.")
    if avg:
        parts.append(f"Average daily volume was {fmt(avg)} {_cite(avg)}.")
    if end.id in stale_ids:
        parts.append(f"These prices end on {_date(end)}, so they may be out of date {_cite(end)}.")
    return " ".join(parts)


def pick_comparable(evidence_by_ticker: dict[str, list[Evidence]], metric: str) -> dict[str, Evidence | None]:
    """Latest figure per company, using the same period type for everyone when possible (quarter, then annual)."""
    have = {t: [e for e in evs if e.metric == metric] for t, evs in evidence_by_ticker.items()}
    for kind in ("quarter", "annual", "instant"):
        if all(any(e.period_type == kind for e in evs) for evs in have.values()):
            return {t: max((e for e in evs if e.period_type == kind), key=lambda e: e.period_end)
                    for t, evs in have.items()}
    return {t: max(evs, key=lambda e: e.period_end) if evs else None for t, evs in have.items()}


def compose_comparison(metric: str, names: dict[str, str], picked: dict[str, Evidence | None],
                       ratio: Evidence | None = None) -> str:
    label = LABELS.get(metric, metric.replace("_", " "))
    parts = [f"Here's {label} side by side, from SEC filings."]
    span = {"annual": "fiscal year ended", "quarter": "quarter ended", "instant": "as of"}
    for t, ev in picked.items():
        if ev is None:
            parts.append(f"I don't have {label} for {names[t]}.")
        else:
            verb = "reported a loss of" if ev.unit == "USD" and ev.value < 0 else "had"
            parts.append(f"{names[t]} {verb} {fmt(ev)} for the {span[ev.period_type]} {_date(ev)} {_cite(ev)}.")
    if ratio:
        a, b = (next(t for t, e in picked.items() if e and e.id == i) for i in ratio.derived_from)
        parts.append(f"So {names[a]}'s figure is {fmt(ratio)} {names[b]}'s {_cite(ratio)}.")
    ends = {e.period_end for e in picked.values() if e}
    if len(ends) > 1:
        parts.append("Their reporting periods end on different dates, so treat this as a rough comparison.")
    return " ".join(parts)


def compose_from_evidence(name: str, evidence: list[Evidence], stale_ids: list[str]) -> str:
    """Pick the right summary for whatever was retrieved (used by the fallback)."""
    if any(e.metric in FUNDAMENTALS for e in evidence):
        return compose_summary(name, [e for e in evidence if e.metric in FUNDAMENTALS], stale_ids)
    if any(e.metric.startswith("return_") for e in evidence):
        return compose_history(name, evidence, stale_ids)
    if any(e.metric == "close" for e in evidence):
        return compose_quote(name, evidence, stale_ids)
    return compose_summary(name, [], stale_ids)
