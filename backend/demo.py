"""Talk to any arm from the browser (localhost only).

    uv run python -m backend.demo                 # http://127.0.0.1:8765, real APIs from .env
    uv run python -m backend.demo --llm rule      # deterministic planner instead of gpt-4.1-mini
    uv run python -m backend.demo --tts openai    # cascade voice from OpenAI instead of Cartesia
    uv run python -m backend.demo --max-minutes 2 # hard per-call cap (GPT-Live bills per minute)
    uv run python -m backend.demo --market live   # live daily prices from Yahoo instead of the frozen snapshot

The page streams 20 ms mic frames (24 kHz PCM16) over a websocket; the server feeds them to the same
VoiceAgent interface the benchmark uses and streams the loudspeaker frames back, plus a transcript.
Use headphones, or rely on the browser's echo cancellation.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
from collections import deque
from http import HTTPStatus
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse

from websockets.asyncio.server import ServerConnection, serve
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Request, Response

from .voice.audio import FRAME_BYTES, FRAME_MS, SILENCE_FRAME, rms_db
from .voice.clock import Clock

log = logging.getLogger("demo")
PAGE = Path(__file__).resolve().parent.parent / "frontend" / "index.html"
MAX_BACKLOG_FRAMES = 15  # beyond ~300 ms behind the caller, catch up by skipping pauses
MAX_MIC_FRAMES = 150  # 3 s: a stalled server or a network burst must not cost the caller's first words
TEXT_EVERY_TICKS = 10

AgentFactory = Callable[[str, Clock], Any]


class DemoSession:
    """Paces one agent in real time: mic frames in, loudspeaker frames and transcript out."""

    def __init__(self, agent: Any, clock: Clock, send: Callable[[Any], Any], *, max_ms: float) -> None:
        self.agent, self.clock, self.send, self.max_ms = agent, clock, send, max_ms
        self.mic: deque[bytes] = deque(maxlen=MAX_MIC_FRAMES)
        self._levels: deque[float] = deque(maxlen=MAX_MIC_FRAMES)
        self.skipped = 0
        self._floor = -70.0  # the mic's noise floor: drops at once, creeps up 2.5 dB/s
        self._partial = b""
        self._last_text: list[Any] = []
        self.closed = False

    def feed(self, data: bytes) -> None:
        buf = self._partial + data
        n = len(buf) - len(buf) % FRAME_BYTES
        for i in range(0, n, FRAME_BYTES):
            self.mic.append(buf[i:i + FRAME_BYTES])
            level = rms_db(self.mic[-1])
            self._levels.append(level)
            self._floor = max(-70.0, min(level, self._floor + 0.05))
        self._partial = buf[n:]

    async def run(self) -> str:
        await self.agent.start()
        # Anything said while the agent was connecting would be stale (or already evicted); start clean.
        self.mic.clear()
        self._levels.clear()
        self._partial = b""
        await self.send(json.dumps({"type": "ready"}))
        self.clock.reset()
        tick = 0
        try:
            while not self.closed:
                t = tick * FRAME_MS
                if t >= self.max_ms:
                    return "time limit reached"
                await self.clock.sleep_until_ms(t)
                self.agent.push_input(self._next_frame(), t)
                await self.send(self.agent.read_output(t))
                if tick % TEXT_EVERY_TICKS == 0:
                    await self._send_text(t)
                tick += 1
            return "closed"
        finally:
            if self.skipped:
                log.info("mic fell behind: skipped %d ms of pauses to catch up", self.skipped * FRAME_MS)
            await self.agent.stop()

    def _next_frame(self) -> bytes:
        if len(self.mic) > MAX_BACKLOG_FRAMES:  # behind the caller: catch up in a pause, never by dropping words
            i = next((k for k, level in enumerate(self._levels) if level < self._floor + 10), None)
            if i is not None:
                del self.mic[i], self._levels[i]
                self.skipped += 1
        if not self.mic:
            return SILENCE_FRAME
        self._levels.popleft()
        return self.mic.popleft()

    async def _send_text(self, t: float) -> None:
        log_ = [{"t_ms": round(e.t_ms), "text": e.text, "kind": e.kind} for e in self.agent.text_log if e.text]
        if log_ != self._last_text:
            self._last_text = log_
            await self.send(json.dumps({"type": "text", "log": log_}))
        await self.send(json.dumps({"type": "status", "t_ms": t, "busy": bool(getattr(self.agent, "busy", False))}))


def real_agent_factory(llm: str, tts: str = "cartesia", market: str = "fixture", turn: str = "text",
                       emotion: str = "none") -> AgentFactory:
    from backend.core.evidence import Snapshot
    from benchmarks.arms import build_agent, preload_local_models
    from benchmarks.cost import Providers
    from backend.voice.stt import ScriptOracle

    snapshot = Snapshot.load()
    providers = Providers(stt="openai", tts=tts, llm=llm, live="openai", turn=turn, emotion=emotion)
    preload_local_models(providers)  # so the first call doesn't wait for model loading
    prices = None
    if market == "live":
        from backend.core.market import YahooMarket
        prices = YahooMarket()

    def make(arm: str, clock: Clock) -> Any:
        Path("results/demo").mkdir(parents=True, exist_ok=True)
        return build_agent(arm, providers=providers, clock=clock, oracle=ScriptOracle(), snapshot=snapshot,
                           trace_path=f"results/demo/{arm}.jsonl", market=prices)
    return make


def make_handler(factory: AgentFactory, arms: tuple[str, ...], max_minutes: float):
    async def handler(ws: ServerConnection) -> None:
        arm = parse_qs(urlparse(ws.request.path).query).get("arm", [""])[0]
        if arm not in arms:
            await ws.close(code=1008, reason=f"unknown arm {arm!r}")
            return
        clock = Clock()
        try:
            agent = factory(arm, clock)
        except Exception as exc:  # e.g. missing API key
            await ws.send(json.dumps({"type": "error", "message": str(exc)}))
            await ws.close()
            return
        session = DemoSession(agent, clock, ws.send, max_ms=max_minutes * 60_000)

        async def receive() -> None:
            try:
                async for msg in ws:
                    if isinstance(msg, bytes):
                        session.feed(msg)
            except ConnectionClosed:
                pass
            session.closed = True

        reader = asyncio.create_task(receive())
        log.info("call started: %s", arm)
        try:
            reason = await session.run()
            await ws.send(json.dumps({"type": "ended", "reason": reason, "stats": _jsonable(agent.stats())}))
        except ConnectionClosed:
            reason = "browser disconnected"
        except Exception as exc:
            log.exception("call failed")
            reason = f"error: {exc}"
            try:
                await ws.send(json.dumps({"type": "error", "message": str(exc)}))
            except ConnectionClosed:
                pass
        finally:
            reader.cancel()
            await ws.close()
        log.info("call ended: %s (%s)", arm, reason)
    return handler


def _jsonable(o: Any) -> Any:
    return json.loads(json.dumps(o, default=str))


def process_request(conn: ServerConnection, request: Request) -> Response | None:
    path = urlparse(request.path).path
    if path == "/ws":
        return None
    if path in ("/", "/index.html"):
        headers = Headers([("Content-Type", "text/html; charset=utf-8"), ("Cache-Control", "no-store")])
        return Response(HTTPStatus.OK, "OK", headers, PAGE.read_bytes())
    return conn.respond(HTTPStatus.NOT_FOUND, "not found\n")


async def serve_demo(host: str, port: int, factory: AgentFactory, *, arms: tuple[str, ...],
                     max_minutes: float):
    return await serve(make_handler(factory, arms, max_minutes), host, port, process_request=process_request,
                       compression=None, max_size=2**20)


async def _main(args: argparse.Namespace) -> None:
    from benchmarks.arms import ARMS

    server = await serve_demo(args.host, args.port, real_agent_factory(args.llm, args.tts, args.market, args.turn, args.emotion), arms=ARMS,
                              max_minutes=args.max_minutes)
    print(f"Open http://{args.host}:{args.port} (Ctrl-C to stop). Calls are capped at {args.max_minutes} min.")
    await server.serve_forever()


def main(argv: list[str] | None = None) -> None:
    from benchmarks.env import load_env

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--llm", choices=["openai", "rule"], default="openai")
    p.add_argument("--tts", choices=["cartesia", "openai"], default="cartesia",
                   help="voice for the cascade arms; openai uses gpt-4o-mini-tts (OpenAI credits)")
    p.add_argument("--max-minutes", type=float, default=3.0)
    p.add_argument("--market", choices=["fixture", "live"], default="fixture",
                   help="share prices: frozen snapshot (matches the SEC data date) or live Yahoo daily bars")
    p.add_argument("--turn", choices=["text", "smart"], default="text",
                   help="enhanced end-of-turn: word rule, or Smart Turn audio model fused with it (extra: smart-turn)")
    p.add_argument("--emotion", choices=["none", "emotion2vec"], default="none",
                   help="enhanced voice cues: add emotion2vec emotion from audio (extra: emotion)")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    load_env()
    try:
        asyncio.run(_main(args))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
