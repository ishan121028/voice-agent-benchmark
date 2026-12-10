"""The founder-facing web app: sign in, talk to the agent (Cascade or Live), and see what it remembers.

    uv run python -m backend.app                      # http://127.0.0.1:8080
    uv run python -m backend.app --host 0.0.0.0       # behind an HTTPS proxy (browsers need HTTPS for the mic)

Settings come from the environment (see .env.example): OPENAI_API_KEY, APP_DB, INVITE_CODE, call limits and the
voice stack. With OPEN_SIGNUP=1 anyone can create an account. Otherwise the first account can be created without an
invite code (unless INVITE_FIRST_ACCOUNT=1) and later ones need INVITE_CODE. BACKUP_REPO + HF_TOKEN keep the database in a private Hugging Face dataset (see backup.py).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, RedirectResponse, Response
from starlette.routing import Mount, Route, WebSocketRoute
from starlette.staticfiles import StaticFiles
from starlette.websockets import WebSocket, WebSocketDisconnect

from backend.core.broker import BrokerStore, PaperAccount
from backend.core.memory import UserMemory, connect
from backend.demo import DemoSession
from backend.voice.clock import Clock

from .store import AppStore, AuthError, User

log = logging.getLogger("app")
FRONTEND = Path(__file__).resolve().parent.parent.parent / "frontend"
COOKIE = "va_session"
MODES = {"cascade": "enhanced", "live": "gpt_live_tools"}  # what the founder sees -> benchmark arm

# (arm, clock, the caller's memory, (BrokerStore, user id) for their paper account) -> agent
AgentFactory = Callable[[str, Clock, UserMemory, tuple[BrokerStore, int]], Any]


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


@dataclass
class Settings:
    db_path: str = field(default_factory=lambda: os.getenv("APP_DB", "data/app.db"))
    invite_code: str = field(default_factory=lambda: os.getenv("INVITE_CODE", ""))
    max_call_minutes: float = field(default_factory=lambda: _env_float("MAX_CALL_MINUTES", 5))
    # Daily per-person limits; Live is billed per minute of the session.
    minutes_per_day: dict[str, float] = field(default_factory=lambda: {
        "cascade": _env_float("CASCADE_MINUTES_PER_DAY", 60), "live": _env_float("LIVE_MINUTES_PER_DAY", 20)})
    secure_cookies: bool = field(default_factory=lambda: os.getenv("COOKIE_SECURE", "") == "1")
    # On a public URL, also require the invite for the first account so a stranger can't claim it.
    invite_first: bool = field(default_factory=lambda: os.getenv("INVITE_FIRST_ACCOUNT", "") == "1")
    open_signup: bool = field(default_factory=lambda: os.getenv("OPEN_SIGNUP", "") == "1")
    # Daily limits across everyone, so open sign-up can't drain the API budget; 0 = no limit.
    site_minutes_per_day: dict[str, float] = field(default_factory=lambda: {
        "cascade": _env_float("SITE_CASCADE_MINUTES_PER_DAY", 0), "live": _env_float("SITE_LIVE_MINUTES_PER_DAY", 0)})


class LoginLimiter:
    """At most `limit` failed sign-ins per address per window."""

    def __init__(self, limit: int = 10, window_s: float = 600) -> None:
        self.limit, self.window_s = limit, window_s
        self._fails: dict[str, deque[float]] = defaultdict(deque)

    def blocked(self, key: str) -> bool:
        q, now = self._fails[key], time.monotonic()
        while q and now - q[0] > self.window_s:
            q.popleft()
        return len(q) >= self.limit

    def fail(self, key: str) -> None:
        self._fails[key].append(time.monotonic())


def create_app(factory: AgentFactory, settings: Settings | None = None, store: AppStore | None = None,
               market: Any = None, today: date | Callable[[], date] | None = None) -> Starlette:
    """`market` and `today` (a date, or a function giving it) value the accounts shown on the page; they default
    to the frozen snapshot, and should match what the agents use."""
    settings = settings or Settings()
    store = store or AppStore(connect(settings.db_path))
    if today is None or market is None:
        from backend.core.market import FixtureMarket
        from backend.core.tools import FixtureProvider
        today = today or FixtureProvider().today
        market = market or FixtureMarket(today=today)
    limiter = LoginLimiter()
    active: set[int] = set()

    def current_user(request: Request | WebSocket) -> User | None:
        return store.user_for(request.cookies.get(COOKIE))

    def signed_in(response: Response, request: Request, user: User) -> Response:
        response.set_cookie(COOKIE, store.start_session(user), max_age=30 * 86400, httponly=True, samesite="lax",
                            secure=settings.secure_cookies or request.url.scheme == "https")
        return response

    async def body(request: Request) -> dict[str, Any]:
        try:
            data = await request.json()
        except (json.JSONDecodeError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def need_user(handler: Callable[[Request, User], Any]) -> Callable[[Request], Any]:
        async def wrapped(request: Request) -> Response:
            user = current_user(request)
            if user is None:
                return JSONResponse({"error": "Please sign in."}, status_code=401)
            return await handler(request, user)
        return wrapped

    # ------------------------------------------------------------ pages
    async def home(request: Request) -> Response:
        if current_user(request) is None:
            return RedirectResponse("/login", status_code=303)
        return FileResponse(FRONTEND / "app.html", headers={"Cache-Control": "no-store"})

    async def login_page(request: Request) -> Response:
        if current_user(request) is not None:
            return RedirectResponse("/", status_code=303)
        return FileResponse(FRONTEND / "login.html", headers={"Cache-Control": "no-store"})

    async def health(_: Request) -> Response:
        return JSONResponse({"ok": True})

    # ------------------------------------------------------------ accounts
    def invite_required() -> bool:
        if settings.open_signup:
            return False
        return store.user_count() > 0 or (settings.invite_first and bool(settings.invite_code))

    async def signup_info(_: Request) -> Response:
        return JSONResponse({"first_account": store.user_count() == 0, "invite_required": invite_required()})

    async def signup(request: Request) -> Response:
        data = await body(request)
        if invite_required() and (not settings.invite_code or data.get("invite") != settings.invite_code):
            return JSONResponse({"error": "You need a valid invite code to create an account."}, status_code=403)
        try:
            user = store.create_user(str(data.get("email", "")), str(data.get("name", "")),
                                     str(data.get("password", "")))
        except AuthError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        return signed_in(JSONResponse({"name": user.name}), request, user)

    async def login(request: Request) -> Response:
        key = request.client.host if request.client else "unknown"
        if limiter.blocked(key):
            return JSONResponse({"error": "Too many attempts. Please wait a few minutes."}, status_code=429)
        data = await body(request)
        try:
            user = store.authenticate(str(data.get("email", "")), str(data.get("password", "")))
        except AuthError as exc:
            limiter.fail(key)
            return JSONResponse({"error": str(exc)}, status_code=401)
        return signed_in(JSONResponse({"name": user.name}), request, user)

    async def logout(request: Request) -> Response:
        store.end_session(request.cookies.get(COOKIE))
        response = JSONResponse({"ok": True})
        response.delete_cookie(COOKIE)
        return response

    async def me(_: Request, user: User) -> Response:
        left = {m: max(0.0, settings.minutes_per_day[m] - store.seconds_today(user.id, m) / 60) for m in MODES}
        return JSONResponse({"name": user.name, "email": user.email, "minutes_left_today": left,
                             "max_call_minutes": settings.max_call_minutes})

    # ------------------------------------------------------------ memory and history
    def memory_json(user: User) -> dict[str, Any]:
        out: dict[str, list[dict[str, Any]]] = {"notes": [], "topics": []}
        for m in store.memory.recall(user.id):
            out["notes" if m.kind == "note" else "topics"].append({"id": m.id, "text": m.text, "at": m.created_at})
        return out

    async def memories(request: Request, user: User) -> Response:
        if request.method == "POST":
            text = str((await body(request)).get("text", "")).strip()
            if not 2 <= len(text) <= 200:
                return JSONResponse({"error": "Notes should be 2 to 200 characters."}, status_code=400)
            store.memory.add(user.id, text, "note")
        return JSONResponse(memory_json(user))

    async def forget(request: Request, user: User) -> Response:
        try:
            memory_id = int(request.path_params["memory_id"])
        except ValueError:
            return JSONResponse({"error": "Unknown memory."}, status_code=404)
        if not store.memory.delete(user.id, memory_id):
            return JSONResponse({"error": "Unknown memory."}, status_code=404)
        return JSONResponse(memory_json(user))

    async def calls(_: Request, user: User) -> Response:
        return JSONResponse({"calls": store.recent_calls(user.id)})

    # ------------------------------------------------------------ paper account
    async def account(request: Request, user: User) -> Response:
        acct = PaperAccount(store.broker, user.id, market, today=today() if callable(today) else today)
        if request.method == "POST" and (await body(request)).get("action") == "reset":
            acct.reset()
        portfolio = await acct.portfolio()
        ev = {(e.ticker, e.metric): e.value for e in portfolio.evidence}
        holdings = [{"ticker": h.ticker, "shares": h.shares, "value": ev.get((h.ticker, "position_value")),
                     "gain_pct": ev.get((h.ticker, "position_gain_pct"))} for h in portfolio.holdings]
        return JSONResponse({
            "cash": ev.get(("ACCOUNT", "cash")), "total": ev.get(("ACCOUNT", "total_value")), "holdings": holdings,
            "orders": [o.model_dump(mode="json") for o in acct.order_rows(10)],
            "watchlist": acct.watchlist_rows(), "alerts": acct.alert_rows()})

    # ------------------------------------------------------------ voice calls
    async def call(ws: WebSocket) -> None:
        origin = ws.headers.get("origin")
        hosts = {ws.headers.get("host"), *ws.headers.get("x-forwarded-host", "").split(",")} - {None, ""}
        if origin and urlparse(origin).netloc not in {h.strip() for h in hosts}:
            await ws.close(code=1008, reason="cross-site request")
            return
        user = current_user(ws)
        mode = ws.query_params.get("mode", "")
        await ws.accept()

        async def send(msg: Any) -> None:
            if isinstance(msg, bytes):
                await ws.send_bytes(msg)
            else:
                await ws.send_text(msg)

        async def fail(message: str) -> None:
            await send(json.dumps({"type": "error", "message": message}))
            await ws.close()

        if user is None:
            return await fail("Please sign in again.")
        if mode not in MODES:
            return await fail("Pick Cascade or Live.")
        left_s = settings.minutes_per_day[mode] * 60 - store.seconds_today(user.id, mode)
        if left_s < 10:
            return await fail(f"You've used today's {mode.title()} minutes. They reset at midnight UTC.")
        site_cap = settings.site_minutes_per_day.get(mode, 0)
        if site_cap:
            site_left_s = site_cap * 60 - store.seconds_today_all(mode)
            if site_left_s < 10:
                return await fail(f"{mode.title()} is at capacity for today. Please try again tomorrow.")
            left_s = min(left_s, site_left_s)
        if user.id in active:
            return await fail("You already have a call open in another tab.")
        memory = UserMemory(store.memory, user.id)
        clock = Clock()
        try:
            agent = factory(MODES[mode], clock, memory, (store.broker, user.id))
        except Exception as exc:  # e.g. a missing API key
            log.exception("could not start agent")
            return await fail(f"The agent couldn't start: {exc}")
        session = DemoSession(agent, clock, send, max_ms=min(settings.max_call_minutes * 60, left_s) * 1000)
        active.add(user.id)
        started, t0 = datetime.now(timezone.utc), time.monotonic()

        async def receive() -> None:
            try:
                while True:
                    msg = await ws.receive()
                    if msg["type"] == "websocket.disconnect":
                        break
                    if msg.get("bytes"):
                        session.feed(msg["bytes"])
            except (WebSocketDisconnect, RuntimeError):
                pass
            session.closed = True

        reader = asyncio.create_task(receive())
        log.info("call started: user=%s mode=%s", user.id, mode)
        reason = "closed"
        try:
            reason = await session.run()
            await send(json.dumps({"type": "ended", "reason": reason}))
        except (WebSocketDisconnect, RuntimeError):
            reason = "browser disconnected"
        except Exception as exc:
            log.exception("call failed")
            reason = f"error: {exc}"
            try:
                await send(json.dumps({"type": "error", "message": "Something went wrong on our side."}))
            except Exception:
                pass
        finally:
            reader.cancel()
            active.discard(user.id)
            topics: list[str] = []
            try:
                topics = await agent.service.companies(agent.session_id)
                memory.note_topics(topics)
            except Exception:
                log.exception("could not save call topics")
            store.record_call(user.id, mode, started, time.monotonic() - t0, topics)
            try:
                await ws.close()
            except RuntimeError:
                pass
        log.info("call ended: user=%s mode=%s (%s)", user.id, mode, reason)

    routes = [
        Route("/", home),
        Route("/login", login_page),
        Route("/healthz", health),
        Route("/api/signup", signup_info, methods=["GET"]),
        Route("/api/signup", signup, methods=["POST"]),
        Route("/api/login", login, methods=["POST"]),
        Route("/api/logout", logout, methods=["POST"]),
        Route("/api/me", need_user(me)),
        Route("/api/memories", need_user(memories), methods=["GET", "POST"]),
        Route("/api/memories/{memory_id}", need_user(forget), methods=["DELETE"]),
        Route("/api/calls", need_user(calls)),
        Route("/api/account", need_user(account), methods=["GET", "POST"]),
        WebSocketRoute("/ws", call),
        Mount("/static", StaticFiles(directory=FRONTEND / "static"), name="static"),
    ]
    return Starlette(routes=routes)


def real_agent_factory() -> AgentFactory:
    """The production voice stack, configured from the environment."""
    from backend.core.sec import SECProvider
    from backend.voice.stt import ScriptOracle
    from benchmarks.arms import build_agent, preload_local_models
    from benchmarks.cost import Providers

    providers = Providers(stt="openai", tts=os.getenv("VOICE_TTS", "openai"), llm=os.getenv("VOICE_LLM", "openai"),
                          live="openai", turn=os.getenv("VOICE_TURN", "text"),
                          emotion=os.getenv("VOICE_EMOTION", "none"))
    preload_local_models(providers)
    sec = SECProvider()
    prices = None
    if os.getenv("VOICE_MARKET", "live") == "live":
        from backend.core.market import YahooMarket
        prices = YahooMarket()

    phrases: dict[str, dict[str, bytes]] = {arm: {} for arm in MODES.values()}

    def make(arm: str, clock: Clock, memory: UserMemory | None, broker: tuple[BrokerStore, int] | None = None) -> Any:
        return build_agent(arm, providers=providers, clock=clock, oracle=ScriptOracle(), evidence=sec,
                           market=prices, memory=memory, phrase_cache=phrases[arm], broker=broker)

    make.market, make.today = prices, date.today  # type: ignore[attr-defined]

    async def warm() -> None:  # synthesize the cascade's fixed phrases now, not during the first call
        try:
            await sec.listings()  # SEC's ticker list, so the first company lookup doesn't wait for it
        except Exception:
            log.warning("could not preload the SEC ticker list; the first lookup will fetch it")
        agent = make(MODES["cascade"], Clock(), None)
        await agent.tts.start()
        try:
            await agent.warm_phrases()
        finally:
            await agent.tts.close()

    try:
        asyncio.run(warm())
        log.info("voice phrases ready (%d)", len(phrases[MODES["cascade"]]))
    except Exception:
        log.exception("could not pre-synthesize phrases; the first call will do it")
    return make


def main(argv: list[str] | None = None) -> None:
    import uvicorn

    from benchmarks.env import load_env

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default=os.getenv("HOST", "127.0.0.1"))
    p.add_argument("--port", type=int, default=int(os.getenv("PORT", "8080")))
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    load_env()
    if os.getenv("BACKUP_REPO"):
        from .backup import Backup

        backup = Backup(Settings().db_path, os.environ["BACKUP_REPO"], os.getenv("HF_TOKEN"))
        backup.restore()
        backup.start()
    factory = real_agent_factory()
    app = create_app(factory, market=factory.market, today=factory.today)  # type: ignore[attr-defined]
    uvicorn.run(app, host=args.host, port=args.port, proxy_headers=True, forwarded_allow_ips="*", ws_max_size=2**20)


if __name__ == "__main__":
    main()
