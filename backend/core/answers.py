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
    parts.append("I don't have a current share price, so I can't comment on valuation.")
    return " ".join(parts)
