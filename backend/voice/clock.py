"""Session clocks.

`Clock` follows the wall clock (optionally sped up). Live runs use speed=1.

`VirtualClock` is fully simulated: time moves only when a driver (the benchmark harness) calls `advance_to`,
and every coroutine that can run at the current instant is allowed to finish first. Offline replays are
therefore deterministic and independent of CPU load. Work handed to the default thread-pool executor
(LangGraph runs sync nodes there) is waited for before time advances.
"""

from __future__ import annotations

import asyncio
import heapq
import itertools
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any


class Clock:
    virtual = False

    def __init__(self, speed: float = 1.0) -> None:
        if speed <= 0:
            raise ValueError("speed must be positive")
        self.speed = speed
        self._t0 = time.monotonic()

    def reset(self) -> None:
        self._t0 = time.monotonic()

    def now_ms(self) -> float:
        """Session time in (virtual) milliseconds since reset."""
        return (time.monotonic() - self._t0) * 1000 * self.speed

    async def sleep_ms(self, ms: float) -> None:
        await asyncio.sleep(max(0.0, ms) / 1000 / self.speed)

    async def sleep_until_ms(self, t_ms: float) -> None:
        await self.sleep_ms(t_ms - self.now_ms())

    def release(self) -> None:
        """Called by the driver when it stops; no-op for wall clocks."""


class _TrackingExecutor(ThreadPoolExecutor):
    def __init__(self) -> None:
        super().__init__(max_workers=4, thread_name_prefix="vclock")
        self.inflight = 0

    def submit(self, fn: Any, /, *args: Any, **kwargs: Any) -> Future:
        self.inflight += 1
        fut = super().submit(fn, *args, **kwargs)
        fut.add_done_callback(self._done)
        return fut

    def _done(self, _: Future) -> None:
        self.inflight -= 1


class VirtualClock(Clock):
    virtual = True

    def __init__(self, *, settle_rounds: int = 25) -> None:
        self.speed = float("inf")
        self.settle_rounds = settle_rounds
        self._now = 0.0
        self._driving = False
        self._timers: list[tuple[float, int, asyncio.Future[None]]] = []
        self._seq = itertools.count()
        self._executor: _TrackingExecutor | None = None

    def reset(self) -> None:
        """Start simulated time at 0. Before this, sleeps return immediately (setup is instantaneous)."""
        loop = asyncio.get_running_loop()
        if self._executor is None:
            self._executor = _TrackingExecutor()
            loop.set_default_executor(self._executor)
        self._now = 0.0
        self._driving = True

    def now_ms(self) -> float:
        return self._now

    async def sleep_ms(self, ms: float) -> None:
        await self.sleep_until_ms(self._now + max(0.0, ms))

    async def sleep_until_ms(self, t_ms: float) -> None:
        if not self._driving or t_ms <= self._now:
            await asyncio.sleep(0)
            return
        fut: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        heapq.heappush(self._timers, (t_ms, next(self._seq), fut))
        await fut

    async def advance_to(self, t_ms: float) -> None:
        """Advance simulated time to t_ms, firing due timers in order and letting woken tasks run."""
        await self._settle()
        while self._timers and self._timers[0][0] <= t_ms:
            when, _, fut = heapq.heappop(self._timers)
            self._now = max(self._now, when)
            if not fut.done():
                fut.set_result(None)
            if not self._timers or self._timers[0][0] > self._now:
                await self._settle()
        self._now = max(self._now, t_ms)
        await self._settle()

    async def _settle(self) -> None:
        while True:
            for _ in range(self.settle_rounds):
                await asyncio.sleep(0)
            ex = self._executor
            if ex is None or not ex.inflight:
                return
            while ex.inflight:
                await asyncio.sleep(0.0002)

    def release(self) -> None:
        """Stop simulating: wake every sleeper so shutdown can't hang, and make later sleeps immediate."""
        self._driving = False
        while self._timers:
            _, _, fut = heapq.heappop(self._timers)
            if not fut.done():
                fut.set_result(None)
