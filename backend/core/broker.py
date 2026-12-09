"""Paper trading: a pretend brokerage account per user, so the agent can take orders by voice without real money.

Every account starts with $100,000 of pretend cash. Orders fill at the latest daily close the market provider
has (the frozen benchmark bars, or live Yahoo bars in the app), never at a made-up price.

Safety is owned by the app, not the model:
- `place_order` only creates a pending order and returns its estimate; nothing trades.
- `confirm_order` trades only if the order was proposed in an earlier turn and the user's latest words are a
  clear yes. A model that calls both in one turn, or confirms on "hmm" or "no", gets a refusal it must relay.
- A new order replaces any earlier unconfirmed one, so a stale proposal can't be confirmed later by accident.

Every figure the tools return (cash, positions, prices, totals) is an Evidence record, so the grounding check
covers account figures exactly like SEC figures.
"""

from __future__ import annotations

import asyncio
import re
import sqlite3
import threading
from datetime import date, datetime, timezone
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, Field, model_validator

from .evidence import Evidence, ProviderError
from .tools import TICKER, EvidenceListResult

if TYPE_CHECKING:
    from .market import MarketProvider

STARTING_CASH = 100_000.0
MAX_ORDER_USD = 1_000_000.0
SOURCE = "paper trading account"

SCHEMA = """
CREATE TABLE IF NOT EXISTS paper_accounts (user_id INTEGER PRIMARY KEY, cash REAL NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS paper_positions (
    user_id INTEGER NOT NULL, ticker TEXT NOT NULL, shares REAL NOT NULL, cost REAL NOT NULL,
    PRIMARY KEY (user_id, ticker));
CREATE TABLE IF NOT EXISTS paper_orders (
    id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER NOT NULL, ticker TEXT NOT NULL,
    side TEXT NOT NULL CHECK (side IN ('buy', 'sell')), quantity REAL NOT NULL,
    order_type TEXT NOT NULL CHECK (order_type IN ('market', 'limit')), limit_price REAL,
    status TEXT NOT NULL CHECK (status IN ('pending', 'open', 'filled', 'cancelled', 'rejected')),
    fill_price REAL, turn INTEGER NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS paper_watchlist (user_id INTEGER NOT NULL, ticker TEXT NOT NULL, PRIMARY KEY (user_id, ticker));
CREATE TABLE IF NOT EXISTS paper_alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER NOT NULL, ticker TEXT NOT NULL,
    direction TEXT NOT NULL CHECK (direction IN ('above', 'below')), price REAL NOT NULL, created_at TEXT NOT NULL);
"""

# Leading hesitation is ignored ("mm, yeah"), and the yes words include common transcription slips ("yeb").
_FILLER = r"(?:m+|mm+|hmm+|um+|uh+|oh|ah|well|so|and|then|alright|all right)"
_YES = re.compile(rf"^\W*(?:{_FILLER}\W+)*(?:yes+|yeah|yea|yah|ya|yep|yeb|yup|uh[- ]?huh|mhm+|mm[- ]?hmm|sure|"
                  r"ok(?:ay)?|alright|all right|fine|confirm(?:ed)?|go ahead|do it|place it|please do|correct|"
                  r"that's right|sounds good|let's do it|go for it|absolutely|definitely|of course|affirmative)\b"
                  r"|\b(?:go ahead|do it|place it|confirm it|please do)\b", re.I)
_NO = re.compile(r"\b(?:no|nope|don't|do not|cancel|stop|wait|hold on|never ?mind|not yet|actually|but|instead|"
                 r"make it|change|rather)\b", re.I)


def is_affirmative(text: str) -> bool:
    return bool(_YES.search(text)) and not _NO.search(text)


_DECLINE = re.compile(rf"^\W*(?:{_FILLER}\W+)*(?:no|nope|nah|cancel(?: it| that)?|don't|do not|never ?mind|forget it)\b",
                      re.I)


def reply_to_order(text: str) -> str | None:
    """A plain yes or no to a read-back order: "confirm_order" or "cancel_order". Anything longer, or with
    numbers or second thoughts in it ("no, make it five"), is left to the model."""
    if re.search(r"\d", text) or len(text.split()) > 6:
        return None
    if is_affirmative(text):
        return "confirm_order"
    if _DECLINE.search(text) and len(text.split()) <= 4:
        return "cancel_order"
    return None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class BrokerStore:
    """Shared SQLite tables for every user's paper account (same connection pattern as MemoryStore)."""

    def __init__(self, conn: sqlite3.Connection, lock: threading.Lock | None = None) -> None:
        self.conn, self.lock = conn, lock or threading.Lock()
        with self.lock:
            self.conn.executescript(SCHEMA)


# --- tool argument and result models -----------------------------------------------------------------------------

class NoArgs(BaseModel):
    pass


class PlaceOrderArgs(BaseModel):
    ticker: str = Field(pattern=TICKER, description="Ticker symbol, e.g. NVDA.")
    side: Literal["buy", "sell"]
    quantity: float = Field(gt=0, le=1_000_000, description="Number of shares, as the user said it.")
    order_type: Literal["market", "limit"] = Field(default="market", description="Market unless the user names a price.")
    limit_price: float | None = Field(default=None, gt=0, description="Required for limit orders.")

    @model_validator(mode="after")
    def _check(self) -> "PlaceOrderArgs":
        if self.order_type == "limit" and self.limit_price is None:
            raise ValueError("a limit order needs limit_price")
        if self.order_type == "market" and self.limit_price is not None:
            self.order_type = "limit"
        return self


class OrderRefArgs(BaseModel):
    order_id: int | None = Field(default=None, ge=1, description="Omit for the most recent order.")


class WatchlistArgs(BaseModel):
    action: Literal["add", "remove"]
    ticker: str = Field(pattern=TICKER, description="Ticker symbol, e.g. NVDA.")


class AlertArgs(BaseModel):
    ticker: str = Field(pattern=TICKER, description="Ticker symbol, e.g. NVDA.")
    direction: Literal["above", "below"]
    price: float = Field(gt=0, description="Alert when the close is above or below this price, in dollars.")


class ValuationArgs(BaseModel):
    ticker: str = Field(pattern=TICKER, description="Ticker symbol, e.g. NVDA.")


class MoversArgs(BaseModel):
    limit: int = Field(default=3, ge=1, le=8, description="How many gainers and losers to return.")


class Holding(BaseModel):
    ticker: str
    shares: float


class PortfolioResult(EvidenceListResult):
    holdings: list[Holding]
    as_of: date


class Order(BaseModel):
    order_id: int
    ticker: str
    side: str
    quantity: float
    order_type: str
    limit_price: float | None
    status: str
    fill_price: float | None


class OrderResult(EvidenceListResult):
    status: Literal["needs_confirmation", "filled", "open", "cancelled", "rejected", "not_confirmed", "no_order"]
    order: Order | None = None
    ticker: str | None = None
    message: str


class OrdersResult(BaseModel):
    orders: list[Order]


class WatchlistResult(EvidenceListResult):
    tickers: list[str]


class AlertsResult(EvidenceListResult):
    alerts: list[dict[str, object]]
    triggered: list[int] = Field(default_factory=list, description="IDs of alerts the latest close has crossed.")


class ValuationResult(EvidenceListResult):
    ticker: str
    explanation: str


class MoversResult(EvidenceListResult):
    gainers: list[str]
    losers: list[str]
    as_of: date | None


# --- the account -------------------------------------------------------------------------------------------------

class PaperAccount:
    """One user's paper account, used by that user's tools. Not shared across users."""

    def __init__(self, store: BrokerStore, user_id: int, market: "MarketProvider", *, today: date) -> None:
        self.store, self.user_id, self.market, self.today = store, user_id, market, today
        self.turn, self.last_user_text = 0, ""
        with store.lock:
            store.conn.execute("INSERT OR IGNORE INTO paper_accounts (user_id, cash, created_at) VALUES (?, ?, ?)",
                               (user_id, STARTING_CASH, _now()))

    # -- turn tracking for app-owned confirmation
    def begin_turn(self, user_text: str) -> None:
        self.turn += 1
        self.last_user_text = user_text

    def reset(self) -> None:
        """Start over with the starting cash and nothing else (the founder's "reset" button)."""
        with self.store.lock:
            for table in ("paper_positions", "paper_orders", "paper_watchlist", "paper_alerts"):
                self.store.conn.execute(f"DELETE FROM {table} WHERE user_id = ?", (self.user_id,))
            self.store.conn.execute("UPDATE paper_accounts SET cash = ? WHERE user_id = ?",
                                    (STARTING_CASH, self.user_id))

    def drop_stale_pending(self) -> None:
        """A read-back from an earlier call can't be confirmed in this one: the user never heard it here."""
        with self.store.lock:
            self.store.conn.execute("UPDATE paper_orders SET status = 'cancelled' WHERE user_id = ? "
                                    "AND status = 'pending'", (self.user_id,))

    def has_pending(self) -> bool:
        return self._latest("pending") is not None

    def order_reply_tool(self, text: str) -> str | None:
        """The tool a plain yes or no settles, when an order read back in an earlier turn is waiting on it."""
        row = self._latest("pending")
        return reply_to_order(text) if row is not None and row[8] < self.turn else None

    # -- helpers
    def _q(self, sql: str, args: tuple = ()) -> list[tuple]:
        with self.store.lock:
            return self.store.conn.execute(sql, args).fetchall()

    def cash(self) -> float:
        return float(self._q("SELECT cash FROM paper_accounts WHERE user_id = ?", (self.user_id,))[0][0])

    async def _close(self, ticker: str) -> tuple[float, date]:
        bars = await self.market.bars(ticker)
        if not bars:
            raise ProviderError(f"no price for {ticker}")
        return bars[-1].close, bars[-1].day

    def _ev(self, ticker: str, metric: str, value: float, unit: str, day: date | None = None,
            source: str = SOURCE, derived_from: list[str] | None = None) -> Evidence:
        day = day or self.today
        return Evidence(id=f"{ticker}-{metric}-D-{day.isoformat()}", ticker=ticker, metric=metric, period_type="day",
                        period_end=day, value=round(value, 4), unit=unit, source=source,
                        derived_from=derived_from or [])

    def _order(self, row: tuple) -> Order:
        return Order(order_id=row[0], ticker=row[1], side=row[2], quantity=row[3], order_type=row[4],
                     limit_price=row[5], status=row[6], fill_price=row[7])

    _COLS = "id, ticker, side, quantity, order_type, limit_price, status, fill_price, turn"

    def _latest(self, status: str | None = None, order_id: int | None = None) -> tuple | None:
        sql, args = f"SELECT {self._COLS} FROM paper_orders WHERE user_id = ?", [self.user_id]
        if order_id is not None:
            sql += " AND id = ?"
            args.append(order_id)
        if status is not None:
            sql += " AND status = ?"
            args.append(status)
        rows = self._q(sql + " ORDER BY id DESC LIMIT 1", tuple(args))
        return rows[0] if rows else None

    def _set_status(self, order_id: int, status: str, fill_price: float | None = None) -> None:
        with self.store.lock:
            self.store.conn.execute("UPDATE paper_orders SET status = ?, fill_price = ?, updated_at = ? WHERE id = ?",
                                    (status, fill_price, _now(), order_id))

    def _order_evidence(self, o: Order, close: float | None = None, day: date | None = None) -> list[Evidence]:
        tag = f"order{o.order_id}"
        out = [self._ev(o.ticker, f"{tag}_quantity", o.quantity, "shares")]
        if o.limit_price is not None:
            out.append(self._ev(o.ticker, f"{tag}_limit_price", o.limit_price, "USD/share"))
        price = o.fill_price if o.fill_price is not None else close
        if price is not None:
            px = self._ev(o.ticker, f"{tag}_price", price, "USD/share", day)
            out += [px, self._ev(o.ticker, f"{tag}_total", price * o.quantity, "USD", day, derived_from=[px.id])]
        return out

    # -- tools
    async def portfolio(self) -> PortfolioResult:
        rows = self._q("SELECT ticker, shares, cost FROM paper_positions WHERE user_id = ? AND shares > 0 "
                       "ORDER BY ticker", (self.user_id,))
        cash = self.cash()
        cash_ev = self._ev("ACCOUNT", "cash", cash, "USD")
        evidence, total = [cash_ev], cash
        cost_total, value_total = 0.0, 0.0
        for ticker, shares, cost in rows:
            close, day = await self._close(ticker)
            value = shares * close
            total, cost_total, value_total = total + value, cost_total + cost, value_total + value
            close_ev = self._ev(ticker, "close", close, "USD/share", day, source=self.market.source)
            evidence += [
                self._ev(ticker, "held_shares", shares, "shares"),
                close_ev,
                self._ev(ticker, "position_value", value, "USD", day, derived_from=[close_ev.id]),
                self._ev(ticker, "position_gain", value - cost, "USD", day),
                self._ev(ticker, "position_gain_pct", (value / cost - 1) * 100 if cost else 0.0, "percent", day),
                self._ev(ticker, "avg_cost", cost / shares, "USD/share"),
            ]
        evidence.append(self._ev("ACCOUNT", "total_value", total, "USD"))
        if rows:
            evidence += [self._ev("ACCOUNT", "invested_value", value_total, "USD"),
                         self._ev("ACCOUNT", "total_gain", value_total - cost_total, "USD"),
                         self._ev("ACCOUNT", "total_gain_pct", (value_total / cost_total - 1) * 100 if cost_total
                                  else 0.0, "percent")]
        evidence.append(self._ev("ACCOUNT", "starting_cash", STARTING_CASH, "USD"))
        return PortfolioResult(holdings=[Holding(ticker=t, shares=s) for t, s, _ in rows], as_of=self.today,
                               evidence=evidence)

    async def place(self, args: PlaceOrderArgs) -> OrderResult:
        close, day = await self._close(args.ticker)
        if args.side == "sell":
            held = self._q("SELECT shares FROM paper_positions WHERE user_id = ? AND ticker = ?",
                           (self.user_id, args.ticker))
            have = held[0][0] if held else 0.0
            if have < args.quantity:
                ev = [self._ev(args.ticker, "held_shares", have, "shares")]
                msg = ("You don't have any shares of that company to sell." if have == 0
                       else f"You only have {have:g} shares of that company to sell.")
                return OrderResult(status="rejected", ticker=args.ticker, evidence=ev if have else [], message=msg)
        est = close * args.quantity
        if est > MAX_ORDER_USD:
            return OrderResult(status="rejected", message="Orders are limited to one million dollars.", evidence=[])
        if args.side == "buy" and est > self.cash():
            return OrderResult(status="rejected", message="Not enough cash for this order.",
                               evidence=[self._ev("ACCOUNT", "cash", self.cash(), "USD"),
                                         self._ev(args.ticker, "close", close, "USD/share", day,
                                                  source=self.market.source)])
        with self.store.lock:
            self.store.conn.execute("UPDATE paper_orders SET status = 'cancelled', updated_at = ? "
                                    "WHERE user_id = ? AND status = 'pending'", (_now(), self.user_id))
            cur = self.store.conn.execute(
                "INSERT INTO paper_orders (user_id, ticker, side, quantity, order_type, limit_price, status, turn, "
                "created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?)",
                (self.user_id, args.ticker, args.side, args.quantity, args.order_type, args.limit_price, self.turn,
                 _now(), _now()))
        order = self._order(self._latest(order_id=cur.lastrowid))  # type: ignore[arg-type]
        return OrderResult(status="needs_confirmation", order=order, evidence=self._order_evidence(order, close, day),
                           message="Not placed yet. Read the order back with its estimated cost and ask the user to "
                                   "confirm, citing the evidence IDs. Call confirm_order only after they say yes in their next turn.")

    async def confirm(self, args: OrderRefArgs) -> OrderResult:
        row = self._latest("pending", args.order_id)
        if row is None:
            last = self._latest(order_id=args.order_id)
            if last is not None and last[6] == "filled" and last[8] >= self.turn - 3:  # a second "yes" to a fill
                did = "bought" if last[2] == "buy" else "sold"
                return OrderResult(status="no_order", evidence=[], message=(
                    f"That's already done: you {did} the {last[3]:g} shares at ${last[7]:,.2f} each."))
            return OrderResult(status="no_order", evidence=[], message="There is no order waiting for confirmation.")
        order = self._order(row)
        if row[8] >= self.turn:
            return OrderResult(status="not_confirmed", order=order, evidence=self._order_evidence(order),
                               message="The user has not confirmed yet. Ask them to confirm this order first.")
        if not is_affirmative(self.last_user_text):
            return OrderResult(status="not_confirmed", order=order, evidence=self._order_evidence(order),
                               message="The user's reply was not a clear yes. Ask them to confirm or cancel.")
        close, day = await self._close(order.ticker)
        crosses = (order.order_type == "market" or (order.side == "buy" and close <= (order.limit_price or 0))
                   or (order.side == "sell" and close >= (order.limit_price or float("inf"))))
        if not crosses:
            self._set_status(order.order_id, "open")
            order = self._order(self._latest(order_id=order.order_id))  # type: ignore[arg-type]
            return OrderResult(status="open", order=order, evidence=self._order_evidence(order, close, day),
                               message="Limit order is working; it fills when the close reaches the limit.")
        return self._fill(order, close, day)

    def _fill(self, order: Order, price: float, day: date) -> OrderResult:
        total = price * order.quantity
        with self.store.lock:
            c = self.store.conn
            cash = c.execute("SELECT cash FROM paper_accounts WHERE user_id = ?", (self.user_id,)).fetchone()[0]
            held = c.execute("SELECT shares, cost FROM paper_positions WHERE user_id = ? AND ticker = ?",
                             (self.user_id, order.ticker)).fetchone() or (0.0, 0.0)
            if order.side == "buy":
                if total > cash:
                    c.execute("UPDATE paper_orders SET status = 'rejected', updated_at = ? WHERE id = ?",
                              (_now(), order.order_id))
                    return OrderResult(status="rejected", order=order, evidence=[],
                                       message="Not enough cash any more.")
                shares, cost, cash = held[0] + order.quantity, held[1] + total, cash - total
            else:
                if held[0] < order.quantity:
                    c.execute("UPDATE paper_orders SET status = 'rejected', updated_at = ? WHERE id = ?",
                              (_now(), order.order_id))
                    return OrderResult(status="rejected", order=order, evidence=[],
                                       message="The account no longer holds enough shares.")
                shares = held[0] - order.quantity
                cost, cash = held[1] * (shares / held[0]) if held[0] else 0.0, cash + total
            c.execute("UPDATE paper_accounts SET cash = ? WHERE user_id = ?", (cash, self.user_id))
            c.execute("INSERT INTO paper_positions (user_id, ticker, shares, cost) VALUES (?, ?, ?, ?) "
                      "ON CONFLICT (user_id, ticker) DO UPDATE SET shares = excluded.shares, cost = excluded.cost",
                      (self.user_id, order.ticker, shares, cost))
            c.execute("UPDATE paper_orders SET status = 'filled', fill_price = ?, updated_at = ? WHERE id = ?",
                      (price, _now(), order.order_id))
        order = order.model_copy(update={"status": "filled", "fill_price": price})
        evidence = self._order_evidence(order, day=day) + [self._ev("ACCOUNT", "cash", cash, "USD")]
        return OrderResult(status="filled", order=order, evidence=evidence,
                           message="Filled at the latest close.")

    async def cancel(self, args: OrderRefArgs) -> OrderResult:
        row = self._latest("pending", args.order_id) or self._latest("open", args.order_id)
        if row is None:
            last = self._latest(order_id=args.order_id)
            if last is not None and last[6] == "filled":
                undo = "sell" if last[2] == "buy" else "buy back"
                return OrderResult(status="no_order", evidence=[], message=(
                    f"That order already went through, so there's nothing to cancel. I can {undo} the "
                    f"{last[3]:g} shares if you'd like to undo it."))
            return OrderResult(status="no_order", evidence=[], message="There is no unfilled order to cancel.")
        self._set_status(row[0], "cancelled")
        order = self._order(self._latest(order_id=row[0]))  # type: ignore[arg-type]
        return OrderResult(status="cancelled", order=order, evidence=self._order_evidence(order),
                           message="Cancelled; nothing was traded.")

    async def orders(self) -> OrdersResult:
        rows = self._q(f"SELECT {self._COLS} FROM paper_orders WHERE user_id = ? AND status != 'cancelled' "
                       "ORDER BY id DESC LIMIT 10", (self.user_id,))
        return OrdersResult(orders=[self._order(r) for r in rows])

    def order_rows(self, limit: int = 20) -> list[Order]:
        rows = self._q(f"SELECT {self._COLS} FROM paper_orders WHERE user_id = ? ORDER BY id DESC LIMIT ?",
                       (self.user_id, limit))
        return [self._order(r) for r in rows]

    async def watchlist(self) -> WatchlistResult:
        tickers = [r[0] for r in self._q("SELECT ticker FROM paper_watchlist WHERE user_id = ? ORDER BY ticker",
                                         (self.user_id,))]
        evidence = []
        for t in tickers:
            bars = await self.market.bars(t)
            if len(bars) >= 2:
                last, prev = bars[-1], bars[-2]
                close = self._ev(t, "close", last.close, "USD/share", last.day, source=self.market.source)
                evidence += [close, self._ev(t, "change_pct", (last.close / prev.close - 1) * 100, "percent",
                                             last.day, source="derived", derived_from=[close.id])]
        return WatchlistResult(tickers=tickers, evidence=evidence)

    async def update_watchlist(self, args: WatchlistArgs) -> WatchlistResult:
        with self.store.lock:
            if args.action == "add":
                self.store.conn.execute("INSERT OR IGNORE INTO paper_watchlist VALUES (?, ?)",
                                        (self.user_id, args.ticker))
            else:
                self.store.conn.execute("DELETE FROM paper_watchlist WHERE user_id = ? AND ticker = ?",
                                        (self.user_id, args.ticker))
        return await self.watchlist()

    async def set_alert(self, args: AlertArgs) -> AlertsResult:
        with self.store.lock:
            self.store.conn.execute("INSERT INTO paper_alerts (user_id, ticker, direction, price, created_at) "
                                    "VALUES (?, ?, ?, ?, ?)",
                                    (self.user_id, args.ticker, args.direction, args.price, _now()))
        return await self.alerts()

    async def alerts(self) -> AlertsResult:
        rows = self._q("SELECT id, ticker, direction, price FROM paper_alerts WHERE user_id = ? ORDER BY id",
                       (self.user_id,))
        evidence, triggered, out = [], [], []
        for aid, ticker, direction, price in rows:
            close, day = await self._close(ticker)
            evidence += [self._ev(ticker, f"alert{aid}_price", price, "USD/share"),
                         self._ev(ticker, "close", close, "USD/share", day, source=self.market.source)]
            hit = close > price if direction == "above" else close < price
            if hit:
                triggered.append(aid)
            out.append({"alert_id": aid, "ticker": ticker, "direction": direction, "triggered": hit})
        return AlertsResult(alerts=out, triggered=triggered, evidence=evidence)

    def alert_rows(self) -> list[dict[str, object]]:
        return [{"alert_id": a, "ticker": t, "direction": d, "price": p} for a, t, d, p in
                self._q("SELECT id, ticker, direction, price FROM paper_alerts WHERE user_id = ? ORDER BY id",
                        (self.user_id,))]

    def watchlist_rows(self) -> list[str]:
        return [r[0] for r in self._q("SELECT ticker FROM paper_watchlist WHERE user_id = ? ORDER BY ticker",
                                      (self.user_id,))]


async def valuation(ticker: str, market: "MarketProvider", eps: Evidence | None) -> ValuationResult:
    """Price-to-earnings from the latest close and the latest annual diluted EPS in the SEC snapshot."""
    bars = await market.bars(ticker)
    if not bars:
        return ValuationResult(ticker=ticker, evidence=[], missing=["price"], explanation="No price available.")
    last = bars[-1]
    close = Evidence(id=f"{ticker}-close-D-{last.day.isoformat()}", ticker=ticker, metric="close", period_type="day",
                     period_end=last.day, value=last.close, unit="USD/share", source=market.source)
    if eps is None or eps.value <= 0:
        return ValuationResult(ticker=ticker, evidence=[close], missing=["eps_diluted"],
                               explanation="No positive annual earnings per share, so P/E is not meaningful.")
    pe = Evidence(id=f"{ticker}-price_to_earnings-D-{last.day.isoformat()}", ticker=ticker, metric="price_to_earnings",
                  period_type="day", period_end=last.day, value=round(last.close / eps.value, 2), unit="ratio",
                  source=f"calculated: {close.id} / {eps.id}", derived_from=[close.id, eps.id])
    return ValuationResult(ticker=ticker, evidence=[close, eps, pe],
                           explanation="Price-to-earnings: latest close divided by annual diluted earnings per share.")


async def movers(tickers: list[str], market: "MarketProvider", limit: int) -> MoversResult:
    fetched = await asyncio.gather(*(market.bars(t) for t in tickers), return_exceptions=True)
    if fetched and all(isinstance(b, BaseException) for b in fetched):
        raise fetched[0]
    rows = [(t, (bars[-1].close / bars[-2].close - 1) * 100, bars[-1]) for t, bars in zip(tickers, fetched, strict=True)
            if not isinstance(bars, BaseException) and len(bars) >= 2]
    rows.sort(key=lambda r: r[1], reverse=True)
    evidence = []
    for t, pct, bar in rows:
        close = Evidence(id=f"{t}-close-D-{bar.day.isoformat()}", ticker=t, metric="close", period_type="day",
                         period_end=bar.day, value=bar.close, unit="USD/share", source=market.source)
        evidence += [close, Evidence(id=f"{t}-change_pct-D-{bar.day.isoformat()}", ticker=t, metric="change_pct",
                                     period_type="day", period_end=bar.day, value=round(pct, 2), unit="percent",
                                     source="derived", derived_from=[close.id])]
    gainers = [t for t, pct, _ in rows if pct > 0][:limit]
    losers = [t for t, pct, _ in reversed(rows) if pct < 0][:limit]
    return MoversResult(gainers=gainers, losers=losers, as_of=rows[0][2].day if rows else None, evidence=evidence)
