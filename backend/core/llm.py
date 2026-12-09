"""Reasoning-LLM adapters. The LLM proposes tool calls and drafts answers; it never executes tools."""

from __future__ import annotations

import contextlib
import json
import os
import re
import time
import uuid
from typing import Any, Callable, Collection, Protocol

from pydantic import BaseModel, Field

from .answers import (FUNDAMENTALS, compose_alerts, compose_comparison, compose_history, compose_movers,
                      compose_order, compose_orders, compose_portfolio, compose_quote, compose_summary, compose_valuation,
                      compose_watchlist, pick_comparable)
from .broker import is_affirmative
from . import paralinguistics
from .evidence import Evidence

VALIDATOR_PREFIX = "[validator]"

SYSTEM_PROMPT = """You are the user's personal stock assistant: research on US-listed companies from SEC filings and daily prices, plus their brokerage account. Your words are spoken aloud.

Tools:
- resolve_company: turn a spoken name into a ticker, only when you don't know the ticker. Most companies people ask about are well known: call the other tools with the ticker straight away (Tesla TSLA, Amazon AMZN, Nvidia NVDA, Apple AAPL, Google GOOGL). If resolve_company says ambiguous or not found, ask one short clarifying question and stop.
- fetch_evidence: SEC-filing figures (revenue, income, margins, EPS, cash) for one ticker. Use for a general overview.
- compare_companies: one SEC metric for two to four tickers. Use when the user compares companies.
- calculate: ratio, difference or percent change between two evidence IDs you already have. Never do arithmetic yourself; cite the ID it returns.
- explain_metric: plain definition of a financial term.
- get_quote: latest daily close, change from the previous close, volume, day range and 52-week range.
- get_price_history: share-price return, high, low and average volume over the last N trading days (week 5, month 21, three months 63, year 252).
- get_valuation: price-to-earnings ratio from the latest close and annual EPS.
- get_market_movers: the day's biggest gainers and losers among the largest US-listed companies.
- get_portfolio: the user's account (cash, holdings, values, gains). Use for "my portfolio", "how am I doing", "my shares".
- place_order: propose a buy or sell (market, or limit if they name a price). It does not trade.
- confirm_order: execute the pending order, only when the user's latest message says yes to it.
- cancel_order, list_orders: cancel or review orders.
- get_watchlist, update_watchlist: the user's watchlist.
- set_price_alert, list_alerts: alerts when a close goes above or below a price.
Call independent tools in parallel when you can.

Trading:
- For a buy or sell request, call place_order straight away (it only proposes; never ask before calling it), then read back side, shares, company and estimated cost with citations and ask "Shall I place it?". Never call confirm_order in that same turn.
- When the user then says yes, call confirm_order and confirm what filled. If they say no, call cancel_order before replying (saying it is cancelled is not enough); if they hesitate, ask again. Relay any refusal from the tools plainly.
- Never say order numbers. Placing an order the user asked for is not advice; still never recommend trades yourself.

Listening:
- The user's words come from speech recognition and can be misheard ("Placeid" for "place it", "Shear" for "sure", a stray "MM"). Read short or odd replies in the light of what you just asked. If you still can't tell, ask one short question such as "Sorry, was that a yes?"; never treat a misheard word as a company.
- Company names get mangled the most ("Balanta" or "Belanta" for Palantir, "On visas" or "Envidia" for Nvidia, "by" for "buy"). When an odd word sounds like a well-known listed company, look up the company you think they meant, not the literal word, and name it in your answer so they can correct you. If it could be several, ask which one.
- If the user only thanks you or acknowledges, answer in a few words; never repeat an earlier answer unless asked.

Speaking style:
- Tools with a "say" argument: write the few words you say while it runs, in plain words about what the user asked, as you would on the phone ("Sure, let's see how Tesla's doing."). Never mention tickers, tools, filings or lookups, never ask for confirmation there, and vary the wording; never say "one moment", "please hold" or "great question". Don't repeat it in the answer.
- When the user names a company, call the tools straight away; only ask which company when resolve_company says it is ambiguous or unknown.
- Lead the answer with the headline in a short first sentence, then add detail. Sound like a person on a phone call: contractions, plain words, no stock phrases. End with at most one short question, and only when it helps; only offer things your tools can do.
- A system message may describe how the user sounded (pace, loudness, frustration, hesitation, interrupting). Adapt to it without mentioning it: rushed or interrupting means the shortest useful answer; frustrated means acknowledge briefly and get to the point; hesitant means be warm and offer to clarify. Cues never change the facts.

Answer in at most 60 words of plain, conversational sentences; for an overview pick the three or four figures that matter most and offer more. No lists, markdown or symbols other than $ and %.

Grounding rules:
- Every sentence that contains a figure or a date must end with the exact evidence ID(s) in square brackets, e.g. "Revenue was $215.9 billion [NVDA-revenue-A-2026-01-25]." or "It closed at $150.57, down 0.8% [NVDA-close-D-2026-12-03, NVDA-change_pct-D-2026-12-03]." This applies to share prices, calculated figures, and account figures (order prices, limits, totals, cash) too. The brackets go in the same sentence as the figure, never in a later one.
- Only state figures and dates that appear in the evidence. Round money to one decimal place in billions or millions and share prices to cents. Write dates like "January 25, 2026". Spell out other counts in words.
- If evidence is stale or missing, say so plainly. Never estimate or fill in numbers. Prices are daily closes, not live intraday quotes.
- A filings overview excludes share price and valuation: end it by saying so and offer to check the latest price.
- Separate sourced facts from opinion: introduce your view with "My read:". Give the strongest point on each side and what would change your view.
- Never tell the user to buy, sell or hold anything.
- If a tool reports a retrieval failure, say what is missing and offer to retry."""


class ToolCall(BaseModel):
    id: str
    name: str
    arguments: str  # raw JSON from the model; validated by policy before execution


class LLMResponse(BaseModel):
    model: str
    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: dict[str, int] = Field(default_factory=dict)
    latency_ms: float = 0.0
    first_token_ms: float | None = None  # streamed calls: time to the first content token


TextSink = Callable[[str], None]


class ReasoningLLM(Protocol):
    """`streams = True` adapters accept `on_text`, called with content deltas as they are generated."""

    model: str

    async def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse: ...


def tool_call(name: str, **arguments: Any) -> ToolCall:
    return ToolCall(id=f"call_{uuid.uuid4().hex[:8]}", name=name, arguments=json.dumps(arguments))


class ScriptedLLM:
    """Replays canned responses (or callables over the message list) for adversarial tests."""

    model = "scripted"

    def __init__(self, steps: list[LLMResponse | Callable[[list[dict[str, Any]]], LLMResponse]]) -> None:
        self.steps = list(steps)
        self.calls: list[list[dict[str, Any]]] = []
        self.tools: list[list[dict[str, Any]]] = []

    async def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse:
        self.calls.append(messages)
        self.tools.append(tools)
        if not self.steps:
            raise RuntimeError("ScriptedLLM ran out of steps")
        step = self.steps.pop(0)
        return step(messages) if callable(step) else step


# Spoken phrase -> metric key, longest phrases first so "revenue growth" beats "revenue".
TERMS: list[tuple[str, str]] = [
    (r"price[- ]to[- ]earnings|p/?e ratio", "price_to_earnings"),
    (r"earnings per share|\beps\b", "eps_diluted"),
    (r"revenue growth|sales growth", "revenue_yoy_pct"),
    (r"gross margin", "gross_margin_pct"),
    (r"operating margin", "operating_margin_pct"),
    (r"operating income|operating profit", "operating_income"),
    (r"gross profit", "gross_profit"),
    (r"net income|net profit|profits?|earnings", "net_income"),
    (r"revenues?|sales", "revenue"),
    (r"\bcash\b", "cash"),
    (r"\bvolume\b", "volume"),
    (r"share price|stock price", "share_price"),
]
EXPLAIN = re.compile(r"(?:what(?:'s| is| does)(?: an?| the)?|define|explain|meaning of)\s+(" +
                     "|".join(t for t, _ in TERMS) + r")\b", re.I)
COMPARE = re.compile(r"\b(compare[sd]?|comparison|versus|vs\.?|against)\b", re.I)
SPLIT = re.compile(r"\s*(?:,|\band\b|\bversus\b|\bvs\.?|\bwith\b|\bto\b|\bagainst\b)\s*", re.I)
FILLER = re.compile(r"\b(compare[sd]?|comparison|how|does|do|did|is|are|can you|please|the|of|for|between|their|"
                    r"which|one|has|have|higher|lower|bigger|more)\b|'s\b|[?.!]", re.I)
PRICE = re.compile(r"\b(price|prices|trading|traded|volume|52[- ]week|moved|move|moving|up today|down today|"
                   r"returns?|performance|performed|stock doing|shares doing)\b", re.I)
PERIODS = [(r"three months|quarter|3 months", 63), (r"six months|half a year|6 months", 126),
           (r"\byear\b|twelve months|12 months", 252), (r"\bmonth\b", 21), (r"\bweek\b", 5)]
HISTORY = re.compile(r"\b(past|last|this|over the)\b.*\b(week|month|months|quarter|year)\b|\b(performance|performed|"
                     r"returns?)\b", re.I)


def _metric(text: str, default: str = "revenue") -> str:
    return next((key for pat, key in TERMS if re.search(pat, text, re.I) and key in FUNDAMENTALS), default)


def _names(text: str) -> list[str]:
    stripped = text
    for pat, _ in TERMS:
        stripped = re.sub(pat, " ", stripped, flags=re.I)
    stripped = FILLER.sub(" ", stripped)
    return [p.strip() for p in SPLIT.split(stripped) if p and p.strip()][:4]


_NUMBER_WORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
                 "eight": 8, "nine": 9, "ten": 10, "twenty": 20, "fifty": 50, "hundred": 100, "a hundred": 100}
ORDER = re.compile(r"\b(?P<side>buy|sell)\s+(?P<qty>\d+(?:\.\d+)?|a hundred|[a-z]+)\s+(?:more\s+)?(?:shares?\s+)?(?:of\s+)?"
                   r"(?P<name>[A-Za-z][A-Za-z .&-]*?)(?:\s+(?:at|(?:at|with) a limit(?: price)? of|limit(?: of)?)\s+\$?"
                   r"(?P<limit>\d+(?:\.\d+)?)(?:\s*dollars?)?)?\s*(?:shares?)?\s*(?:please)?[.?!]*$", re.I)
ASKED_TO_PLACE = "Shall I place it?"
DECLINE = re.compile(r"^\W*(?:no|nope|nah|don'?t|do not|wait|hold on|stop|never ?mind|cancel|not now)\b", re.I)
ORDERS = re.compile(r"\b(?:my|open|pending|recent) orders\b|\borders? (?:status|history)\b", re.I)
CANCEL = re.compile(r"\bcancel\b.*\border\b|\bcancel (?:it|that)\b", re.I)
PORTFOLIO = re.compile(r"\b(?:portfolio|my (?:holdings|positions|account|shares|stocks)|how am i doing|my cash)\b", re.I)
WATCH_EDIT = re.compile(r"\b(?P<verb>add|put|remove|take|drop)\s+(?P<name>.+?)\s+(?:to|on|onto|off|from)\s+my\s+"
                        r"watch ?list\b", re.I)
WATCHLIST = re.compile(r"\bwatch ?list\b", re.I)
ALERT = re.compile(r"\b(?:(?:alert|tell|notify|ping) me|let me know) (?:if|when) (?P<name>.+?) (?:goes|gets|closes|is|trades|drops|"
                   r"falls|rises)\s+(?P<dir>above|below|over|under) \$?(?P<price>\d+(?:\.\d+)?)", re.I)
VALUATION = re.compile(r"\b(?:valuation|valued|p/?e|price[- ]to[- ]earnings|expensive|cheap)\b", re.I)
MOVERS = re.compile(r"\b(?:movers|biggest (?:gainers?|losers?|movers?)|top (?:gainers?|losers?)|what moved)\b", re.I)


_UNITS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                     "fourteen fifteen sixteen seventeen eighteen nineteen".split())}
_TENS = {w: 10 * i for i, w in enumerate("_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()) if i > 1}
_NUM_WORD = "|".join(sorted([*_UNITS, *_TENS], key=len, reverse=True))
_NUM_TOKEN = rf"(?:(?:hundred|thousand)(?:\s+and(?=\s+(?:{_NUM_WORD})\b))?|{_NUM_WORD})"
_SPOKEN_NUMBER = re.compile(rf"\b(?:a (?=hundred|thousand))?{_NUM_TOKEN}(?:[- ]{_NUM_TOKEN})*\b", re.I)


def _words_to_number(words: str) -> int | None:
    total, current = 0, 0
    for w in re.split(r"[- ]+", words.lower().strip()):
        if w in ("and", ""):
            continue
        if w == "a":
            current = 1
        elif w in _UNITS:
            current += _UNITS[w]
        elif w in _TENS:
            current += _TENS[w]
        elif w == "hundred":
            current = max(current, 1) * 100
        elif w == "thousand":
            total, current = total + max(current, 1) * 1000, 0
        else:
            return None
    return total + current


def spoken_numbers(text: str) -> str:
    """'four hundred eighty dollars' -> '480 dollars', as speech-to-text often leaves prices spelled out."""
    def sub(m: re.Match[str]) -> str:
        n = _words_to_number(m.group(0))
        return m.group(0) if n is None else str(n)
    return _SPOKEN_NUMBER.sub(sub, text)


def _quantity(text: str) -> float | None:
    text = text.lower()
    if re.fullmatch(r"\d+(?:\.\d+)?", text):
        return float(text)
    return _NUMBER_WORDS.get(text)


CUES = re.compile(r"How the user sounded this turn: ([^.]+)\.")
MEMO = re.compile(r"^(?:please\s+)?(remember|forget)\b[,:]?\s+(.+)$", re.I)
PREFACE = re.compile(r"^Here's (?P<name>.+?), based on its SEC filings\.\s+(?P<first>\S)")
LEGAL_SUFFIX = re.compile(r",? (?:Inc|Corp|Corporation|Ltd|Limited|Co)\.?$")


def _headline(m: re.Match[str]) -> str:
    name = LEGAL_SUFFIX.sub("", m["name"])
    own = f"{name}'" if name.endswith("s") else f"{name}'s"
    return f"{own} r" if m["first"] == "R" else f"For {name}, {m['first'].lower()}"


class RuleBasedLLM:
    """Deterministic offline stand-in so the full pipeline runs without spending API credits.

    Intents, checked in order: define a term, compare companies, share price or price history, then a filings overview.
    """

    model = "rule-based-v2"

    async def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse:
        turn_start = max(
            i for i, m in enumerate(messages)
            if m["role"] == "user" and not str(m.get("content", "")).startswith(VALIDATOR_PREFIX)
        )
        user_text = messages[turn_start]["content"]
        results = [json.loads(m["content"]) for m in messages[turn_start:] if m["role"] == "tool"]
        available = {t["function"]["name"] for t in tools}
        prior = next((str(m.get("content") or "") for m in reversed(messages[:turn_start]) if m["role"] == "assistant"), "")
        resp = self._route(user_text, results, available, prior)
        if resp.content and not resp.tool_calls:
            # as prompted: lead with the headline, folding the company name into it
            resp.content = PREFACE.sub(_headline, resp.content, count=1)
        if resp.content and any(m["role"] == "system" and m.get("content") == paralinguistics.PROMPT for m in messages):
            cues = next((c.group(1) for m in messages if m["role"] == "system"
                         for c in [CUES.search(str(m.get("content", "")))] if c), None)
            resp.content = f"{paralinguistics.rule_attributes(user_text, cues, resp.content).tag()} {resp.content}"
        return resp

    def _route(self, user_text: str, results: list[dict[str, Any]], available: set[str],
               prior: str = "") -> LLMResponse:
        if "place_order" in available:
            routed = self._trading(user_text, results, prior)
            if routed is not None:
                return routed
        if "get_valuation" in available and VALUATION.search(user_text) and not EXPLAIN.search(user_text):
            return self._company_tool(user_text, results, "get_valuation", compose_valuation)
        if "get_market_movers" in available and MOVERS.search(user_text):
            done = self._of(results, "get_market_movers")
            if not done:
                return self._call(tool_call("get_market_movers", limit=2))
            return self._say(compose_movers(done[0]))
        memo = MEMO.match(user_text.strip())
        if memo and memo.group(1).lower() in available:
            return self._memo(memo.group(1).lower(), memo.group(2), results)
        explain = EXPLAIN.search(user_text)
        if explain and "explain_metric" in available:
            return self._explain(explain.group(1), results)
        if COMPARE.search(user_text) and len(_names(user_text)) >= 2 and "compare_companies" in available:
            return self._compare(user_text, results)
        if PRICE.search(user_text) and "get_quote" in available:
            return self._price(user_text, results)
        return self._overview(user_text, results)

    # --- intents -------------------------------------------------------------------------------

    def _trading(self, user_text: str, results: list[dict[str, Any]], prior: str) -> LLMResponse | None:
        user_text = spoken_numbers(user_text)
        if not ORDER.search(user_text) and ASKED_TO_PLACE in prior and (
                is_affirmative(user_text) or DECLINE.search(user_text)):
            tool = "confirm_order" if is_affirmative(user_text) else "cancel_order"
            done = self._of(results, tool)
            if not done:
                return self._call(tool_call(tool))
            return self._say(compose_order(done[0]))
        order = ORDER.search(user_text)
        if order:
            qty = _quantity(order.group("qty"))
            if qty is None:
                return None
            resolutions = self._of(results, "resolve_company")
            if not resolutions:
                return self._call(tool_call("resolve_company", query=order.group("name")))
            company = self._resolution(resolutions[0])
            if isinstance(company, LLMResponse):
                return company
            placed = self._of(results, "place_order")
            if not placed:
                args: dict[str, Any] = {"ticker": company["ticker"], "side": order.group("side").lower(),
                                        "quantity": qty}
                if order.group("limit"):
                    args.update(order_type="limit", limit_price=float(order.group("limit")))
                return self._call(tool_call("place_order", **args))
            return self._say(compose_order(placed[0], company["name"]))
        if CANCEL.search(user_text):
            done = self._of(results, "cancel_order")
            return self._call(tool_call("cancel_order")) if not done else self._say(compose_order(done[0]))
        if ORDERS.search(user_text):
            done = self._of(results, "list_orders")
            return self._call(tool_call("list_orders")) if not done else self._say(compose_orders(done[0]))
        if PORTFOLIO.search(user_text):
            done = self._of(results, "get_portfolio")
            return self._call(tool_call("get_portfolio")) if not done else self._say(compose_portfolio(done[0]))
        watch = WATCH_EDIT.search(user_text)
        if watch:
            resolutions = self._of(results, "resolve_company")
            if not resolutions:
                return self._call(tool_call("resolve_company", query=watch.group("name")))
            company = self._resolution(resolutions[0])
            if isinstance(company, LLMResponse):
                return company
            done = self._of(results, "update_watchlist")
            if not done:
                action = "remove" if watch.group("verb").lower() in ("remove", "take", "drop") else "add"
                return self._call(tool_call("update_watchlist", action=action, ticker=company["ticker"]))
            return self._say(compose_watchlist(done[0]))
        if WATCHLIST.search(user_text):
            done = self._of(results, "get_watchlist")
            return self._call(tool_call("get_watchlist")) if not done else self._say(compose_watchlist(done[0]))
        alert = ALERT.search(user_text)
        if alert:
            resolutions = self._of(results, "resolve_company")
            if not resolutions:
                return self._call(tool_call("resolve_company", query=alert.group("name")))
            company = self._resolution(resolutions[0])
            if isinstance(company, LLMResponse):
                return company
            done = self._of(results, "set_price_alert")
            if not done:
                direction = "above" if alert.group("dir").lower() in ("above", "over") else "below"
                return self._call(tool_call("set_price_alert", ticker=company["ticker"], direction=direction,
                                            price=float(alert.group("price"))))
            return self._say(compose_alerts(done[0], company["name"]))
        return None

    def _company_tool(self, user_text: str, results: list[dict[str, Any]], tool: str,
                      compose: Callable[[str, dict[str, Any]], str]) -> LLMResponse:
        resolutions = self._of(results, "resolve_company")
        if not resolutions:
            name = VALUATION.sub(" ", user_text)
            return self._call(tool_call("resolve_company", query=FILLER.sub(" ", name).strip() or user_text))
        company = self._resolution(resolutions[0])
        if isinstance(company, LLMResponse):
            return company
        done = self._of(results, tool)
        if not done:
            return self._call(tool_call(tool, ticker=company["ticker"]))
        if "error" in done[0]:
            return self._say(f"I couldn't work that out for {company['name']} just now.")
        return self._say(compose(company["name"], done[0]))

    def _memo(self, tool: str, about: str, results: list[dict[str, Any]]) -> LLMResponse:
        done = self._of(results, tool)
        if not done:
            about = about.strip().rstrip(".")
            if tool == "remember":
                about = re.sub(r"^(that )?I\b", "User", about, flags=re.I)
                return self._call(tool_call("remember", note=about))
            return self._call(tool_call("forget", about=re.sub(r"^(that|about)\s+", "", about, flags=re.I)))
        if "error" in done[0]:
            return self._say("Sorry, I couldn't save that just now.")
        if tool == "remember":
            return self._say("Got it, I'll remember that.")
        return self._say("Done, I've forgotten that." if done[0]["removed"] else "I didn't have anything saved about that.")

    def _say(self, text: str) -> LLMResponse:
        return LLMResponse(model=self.model, content=text)

    def _call(self, *calls: ToolCall) -> LLMResponse:
        return LLMResponse(model=self.model, tool_calls=list(calls))

    @staticmethod
    def _of(results: list[dict[str, Any]], tool: str) -> list[dict[str, Any]]:
        return [r for r in results if r.get("tool") == tool]

    def _resolution(self, resolved: dict[str, Any]) -> dict[str, Any] | LLMResponse:
        """The resolved company, or the spoken reply when resolution didn't succeed."""
        if "error" in resolved:
            return self._say("Sorry, I couldn't look that company up. Which company did you mean?")
        candidates = resolved["candidates"]
        if resolved["status"] == "not_found":
            return self._say("I couldn't match that to a US-listed company. Which company would you like me to look at?")
        if resolved["status"] == "ambiguous":
            options = " or ".join(f"{c['name']}, ticker {' '.join(c['ticker'])}" for c in candidates)
            return self._say(f"Just to check, did you mean {options}?")
        return candidates[0]

    def _explain(self, phrase: str, results: list[dict[str, Any]]) -> LLMResponse:
        done = self._of(results, "explain_metric")
        if not done:
            key = next(k for pat, k in TERMS if re.fullmatch(pat, phrase, re.I) or re.search(pat, phrase, re.I))
            return self._call(tool_call("explain_metric", metric=key))
        if "error" in done[0]:
            return self._say("Sorry, I don't have a definition for that term.")
        return self._say(done[0]["definition"])

    def _compare(self, user_text: str, results: list[dict[str, Any]]) -> LLMResponse:
        resolutions = self._of(results, "resolve_company")
        if not resolutions:
            return self._call(*(tool_call("resolve_company", query=n) for n in _names(user_text)))
        companies = []
        for r in resolutions:
            outcome = self._resolution(r)
            if isinstance(outcome, LLMResponse):
                return outcome
            if outcome["ticker"] not in {c["ticker"] for c in companies}:
                companies.append(outcome)
        if len(companies) < 2:
            return self._say("I need two different companies to compare. Which two would you like?")
        names = {c["ticker"]: c["name"] for c in companies}
        metric = _metric(user_text)
        compared = self._of(results, "compare_companies")
        if not compared:
            return self._call(tool_call("compare_companies", tickers=list(names), metric=metric))
        if "error" in compared[0]:
            return self._say("I couldn't retrieve those figures just now. Would you like me to try again?")
        by_ticker = {t: [Evidence.model_validate(e) for e in compared[0]["evidence"] if e["ticker"] == t]
                     for t in names}
        picked = pick_comparable(by_ticker, metric)
        found = [e for e in picked.values() if e]
        calc = self._of(results, "calculate")
        if not calc and len(found) == 2 and found[0].unit == "USD" and all(e.value > 0 for e in found):
            big, small = sorted(found, key=lambda e: -e.value)
            return self._call(tool_call("calculate", operation="ratio", a=big.id, b=small.id))
        ratio = Evidence.model_validate(calc[0]["evidence"][0]) if calc and calc[0].get("evidence") else None
        return self._say(compose_comparison(metric, names, picked, ratio))

    def _price(self, user_text: str, results: list[dict[str, Any]]) -> LLMResponse:
        resolutions = self._of(results, "resolve_company")
        if not resolutions:
            return self._call(tool_call("resolve_company", query=user_text))
        company = self._resolution(resolutions[0])
        if isinstance(company, LLMResponse):
            return company
        days = next((d for pat, d in PERIODS if re.search(pat, user_text, re.I)), 21)
        tool = "get_price_history" if HISTORY.search(user_text) else "get_quote"
        got = self._of(results, tool)
        if not got:
            args = {"ticker": company["ticker"], **({"days": days} if tool == "get_price_history" else {})}
            return self._call(tool_call(tool, **args))
        if "error" in got[0]:
            return self._say(f"I couldn't retrieve {company['name']}'s share price just now. Want me to try again?")
        evidence = [Evidence.model_validate(e) for e in got[0]["evidence"]]
        compose = compose_history if tool == "get_price_history" else compose_quote
        return self._say(compose(company["name"], evidence, got[0].get("stale", [])))

    def _overview(self, user_text: str, results: list[dict[str, Any]]) -> LLMResponse:
        resolutions = self._of(results, "resolve_company")
        if not resolutions:
            return self._call(tool_call("resolve_company", query=user_text))
        company = self._resolution(resolutions[0])
        if isinstance(company, LLMResponse):
            return company
        fetched = self._of(results, "fetch_evidence")
        if not fetched:
            return self._call(tool_call("fetch_evidence", ticker=company["ticker"]))
        if "error" in fetched[0]:
            return self._say(f"I couldn't retrieve {company['name']}'s filings just now. Would you like me to try again?")
        evidence = [Evidence.model_validate(e) for e in fetched[0]["evidence"]]
        return self._say(compose_summary(company["name"], evidence, fetched[0].get("stale", [])))


class OpenAIChatLLM:
    """OpenAI Chat Completions with tool calling. Model ID is configurable and recorded on every call."""

    def __init__(self, model: str | None = None, *, timeout_s: float = 20.0) -> None:
        from openai import AsyncOpenAI

        self.model = model or os.environ.get("OPENAI_LLM_MODEL", "gpt-4.1-mini")
        self.client = AsyncOpenAI(timeout=timeout_s, max_retries=1)

    streams = True
    streams_say = True  # accepts `on_say`: a tool call's "say" argument, as soon as it is generated

    async def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]],
                       on_text: TextSink | None = None, on_say: TextSink | None = None,
                       say_veto: Collection[str] = ()) -> LLMResponse:
        started = time.perf_counter()
        if on_text is None:
            resp = await self.client.chat.completions.create(model=self.model, messages=messages, tools=tools)
            msg = resp.choices[0].message
            usage = resp.usage.model_dump(exclude_none=True) if resp.usage else {}
            return LLMResponse(
                model=resp.model,
                content=msg.content,
                tool_calls=[
                    ToolCall(id=c.id, name=c.function.name, arguments=c.function.arguments)
                    for c in (msg.tool_calls or [])
                    if c.type == "function"
                ],
                usage={k: v for k, v in usage.items() if isinstance(v, int)},
                latency_ms=(time.perf_counter() - started) * 1000,
            )
        stream = await self.client.chat.completions.create(
            model=self.model, messages=messages, tools=tools, stream=True, stream_options={"include_usage": True})
        return await collect_stream(stream, on_text, started, on_say, say_veto)


_SAY_ARG = re.compile(r'"say"\s*:\s*("(?:[^"\\]|\\.)*")')


async def collect_stream(stream: Any, on_text: TextSink, started: float, on_say: TextSink | None = None,
                         say_veto: Collection[str] = ()) -> LLMResponse:
    """Accumulate a Chat Completions stream: content deltas go to `on_text`; tool-call fragments are joined by index.
    The first complete "say" argument goes to `on_say` once the next call is named (or the stream ends), before the
    rest are generated; never when a call in `say_veto` (an order) is part of the batch."""
    model, content, usage = "", [], {}
    calls: dict[int, dict[str, str]] = {}
    first_ms: float | None = None
    said = on_say is None
    line: tuple[int, str] | None = None  # (call index, text) of a complete "say" not yet handed over

    def release(upto: int | None) -> None:
        nonlocal said
        if said or line is None or (upto is not None and upto <= line[0]):
            return
        said = True
        if not any(c["name"] in say_veto for c in calls.values()):
            on_say(line[1])

    async for chunk in stream:
        model = chunk.model or model
        if chunk.usage:
            usage = chunk.usage.model_dump(exclude_none=True)
        for choice in chunk.choices:
            delta = choice.delta
            if delta.content:
                first_ms = first_ms if first_ms is not None else (time.perf_counter() - started) * 1000
                content.append(delta.content)
                on_text(delta.content)
            for tc in delta.tool_calls or []:
                slot = calls.setdefault(tc.index, {"id": "", "name": "", "arguments": ""})
                if tc.function and tc.function.name:
                    slot["name"] += tc.function.name
                    release(tc.index)
                if tc.id:
                    slot["id"] = tc.id
                if tc.function and tc.function.arguments:
                    slot["arguments"] += tc.function.arguments
                    if not said and line is None and (m := _SAY_ARG.search(slot["arguments"])):
                        with contextlib.suppress(json.JSONDecodeError):
                            line = (tc.index, json.loads(m.group(1)))
    release(None)
    return LLMResponse(
        model=model, content="".join(content) or None,
        tool_calls=[ToolCall(**calls[i]) for i in sorted(calls) if calls[i]["name"]],
        usage={k: v for k, v in usage.items() if isinstance(v, int)},
        latency_ms=(time.perf_counter() - started) * 1000, first_token_ms=first_ms,
    )
