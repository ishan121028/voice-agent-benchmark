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


# --- paper trading and market tools (rule-based LLM and tests) ----------------------------------------------------

def _evs(result: dict) -> dict[str, Evidence]:
    return {e["metric"] if e["ticker"] != "ACCOUNT" else "account_" + e["metric"]: Evidence.model_validate(e)
            for e in result.get("evidence", [])}


def _shares(v: float) -> str:
    return f"{v:g} share" + ("" if v == 1 else "s")


def compose_order(result: dict, name: str | None = None) -> str:
    status, order = result.get("status"), result.get("order") or {}
    if "error" in result:
        return "Sorry, I couldn't reach your account just now."
    if status in ("no_order", "rejected") or not order:
        msg = result.get("message", "There's no order to act on.")
        if name and result.get("ticker"):
            msg = msg.replace("that company", name)
        cites = _cite(*(Evidence.model_validate(x) for x in result.get("evidence", [])))
        return f"{msg.rstrip('.')} {cites}." if cites else msg
    ev = {e.metric.split("_", 1)[1] if e.metric.startswith("order") else e.metric: e
          for e in (Evidence.model_validate(x) for x in result.get("evidence", []))}
    who = name or order["ticker"]
    qty, price, total = ev.get("quantity"), ev.get("price"), ev.get("total")
    what = f"{order['side']} {_shares(order['quantity'])} of {who}"
    if status == "needs_confirmation":
        limit = ev.get("limit_price")
        line = f"That's an order to {what}"
        if limit:
            line += f" with a limit of ${limit.value:,.2f}"
        cites = _cite(qty, limit, price, total)
        if price and total:
            line += f", about {_money(total.value)} at the last close of ${price.value:,.2f}"
        return f"{line} {cites}. Shall I place it?"
    if status == "filled":
        cash = ev.get("cash")
        tail = f" You have {_money(cash.value)} of cash left {_cite(cash)}." if cash else ""
        return (f"Done. You {'bought' if order['side'] == 'buy' else 'sold'} {_shares(order['quantity'])} of {who} "
                f"at ${price.value:,.2f}, {_money(total.value)} in total {_cite(qty, price, total)}.{tail}")
    if status == "open":
        return f"Your limit order to {what} is working; it fills if the close reaches your limit {_cite(qty)}."
    if status == "cancelled":
        return "Okay, I've cancelled that order. Nothing was traded."
    if status == "not_confirmed":
        return f"Just to be sure, do you want me to {what} {_cite(qty)}?"
    return result.get("message", "")


def compose_portfolio(result: dict) -> str:
    if "error" in result:
        return "Sorry, I couldn't open your account just now."
    ev = _evs(result)
    cash, total = ev["account_cash"], ev["account_total_value"]
    holdings = result.get("holdings", [])
    if not holdings:
        return (f"Your account is all cash: {_money(cash.value)} {_cite(cash)}. "
                "You haven't bought anything yet.")
    by_ticker = {}
    for e in (Evidence.model_validate(x) for x in result["evidence"]):
        by_ticker.setdefault(e.ticker, {})[e.metric] = e
    parts = [f"Your account is worth {_money(total.value)} {_cite(total)}."]
    for h in holdings[:3]:
        m = by_ticker[h["ticker"]]
        value, gain = m["position_value"], m["position_gain_pct"]
        word = "up" if gain.value >= 0 else "down"
        parts.append(f"{_shares(h['shares'])} of {h['ticker']} is worth {_money(value.value)}, {word} "
                     f"{abs(gain.value):.1f}% {_cite(m['held_shares'], value, gain)}.")
    parts.append(f"Cash is {_money(cash.value)} {_cite(cash)}.")
    return " ".join(parts)


def compose_watchlist(result: dict) -> str:
    tickers = result.get("tickers", [])
    if not tickers:
        return "Your watchlist is empty."
    by = {}
    for e in (Evidence.model_validate(x) for x in result.get("evidence", [])):
        by.setdefault(e.ticker, {})[e.metric] = e
    parts = [f"Your watchlist has {', '.join(tickers)}."]
    for t in tickers[:3]:
        m = by.get(t, {})
        if "close" in m and "change_pct" in m:
            word = "up" if m["change_pct"].value >= 0 else "down"
            parts.append(f"{t} closed at ${m['close'].value:,.2f}, {word} {abs(m['change_pct'].value):.1f}% "
                         f"{_cite(m['close'], m['change_pct'])}.")
    return " ".join(parts)


def compose_alerts(result: dict, name: str) -> str:
    alerts = result.get("alerts", [])
    if not alerts:
        return "You don't have any price alerts."
    last = alerts[-1]
    ev = {e.metric: e for e in (Evidence.model_validate(x) for x in result.get("evidence", []))
          if e.ticker == last["ticker"]}
    price, close = ev[f"alert{last['alert_id']}_price"], ev["close"]
    line = (f"Done. I'll flag {name} if it closes {last['direction']} ${price.value:,.2f}; it last closed at "
            f"${close.value:,.2f} {_cite(price, close)}.")
    return line + (" That's already past your level." if last["triggered"] else "")


def compose_valuation(name: str, result: dict) -> str:
    ev = {e.metric: e for e in (Evidence.model_validate(x) for x in result.get("evidence", []))}
    pe, close, eps = ev.get("price_to_earnings"), ev.get("close"), ev.get("eps_diluted")
    if not pe:
        return f"I can't give {name} a meaningful price-to-earnings ratio: {result.get('explanation', '')}".strip()
    return (f"{name} trades at about {pe.value:.1f} times earnings {_cite(pe)}. That's the ${close.value:,.2f} close "
            f"over ${eps.value:.2f} of annual diluted earnings per share {_cite(close, eps)}.")


def compose_movers(result: dict) -> str:
    by = {}
    for e in (Evidence.model_validate(x) for x in result.get("evidence", [])):
        by.setdefault(e.ticker, {})[e.metric] = e
    parts = []
    for label, tickers in (("Top gainer", result.get("gainers", [])), ("Biggest decliner", result.get("losers", []))):
        if tickers:
            t = tickers[0]
            pct = by[t]["change_pct"]
            parts.append(f"{label}: {t}, {'up' if pct.value >= 0 else 'down'} {abs(pct.value):.1f}% {_cite(pct)}.")
    return " ".join(parts) or "Nothing moved among the companies I cover."


def compose_orders(result: dict) -> str:
    orders = result.get("orders", [])
    if not orders:
        return "You don't have any orders yet."
    counts: dict[str, int] = {}
    for o in orders:
        counts[o["status"]] = counts.get(o["status"], 0) + 1
    words = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}
    summary = ", ".join(f"{words.get(n, 'several')} {status}" for status, n in counts.items())
    last = orders[0]
    return (f"Your recent orders: {summary}. The latest was to {last['side']} {last['ticker']}, "
            f"and it's {last['status']}.")
