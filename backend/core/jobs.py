"""Async tool jobs tied to conversation revisions, with retry, dedupe and stale-result suppression."""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Awaitable, Callable

from .tools import ProviderError
from .trace import Tracer


class JobStatus(StrEnum):
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


class StaleJobError(Exception):
    """The job belongs to a superseded revision; its result must not reach the user."""


class JobFailedError(Exception):
    def __init__(self, job: "Job") -> None:
        super().__init__(f"{job.tool} failed after {job.attempts} attempt(s): {job.error}")
        self.job = job


@dataclass
class Job:
    request_id: str
    session_id: str
    revision: int
    tool: str
    args: dict[str, Any]
    idempotency_key: str | None
    status: JobStatus = JobStatus.RUNNING
    attempts: int = 0
    result: Any = None
    error: str | None = None
    started_at: float = field(default_factory=time.perf_counter)
    finished_at: float | None = None
    task: asyncio.Task | None = None
    invalidated: asyncio.Event = field(default_factory=asyncio.Event)

    @property
    def duration_ms(self) -> float | None:
        return None if self.finished_at is None else (self.finished_at - self.started_at) * 1000


class JobManager:
    def __init__(
        self,
        tracer: Tracer,
        *,
        timeout_s: float = 5.0,
        max_attempts: int = 2,
        backoff_s: float = 0.05,
    ) -> None:
        self.tracer = tracer
        self.timeout_s = timeout_s
        self.max_attempts = max_attempts
        self.backoff_s = backoff_s
        self.jobs: dict[str, Job] = {}
        self._revision: dict[str, int] = {}
        self._by_key: dict[tuple[str, str], Job] = {}

    def current_revision(self, session_id: str) -> int:
        return self._revision.get(session_id, 0)

    def advance(self, session_id: str, revision: int, reason: str) -> list[Job]:
        """Move the session to a new revision and invalidate every in-flight job from older ones."""
        if revision <= self.current_revision(session_id):
            raise ValueError(f"revision {revision} is not newer than {self.current_revision(session_id)}")
        self._revision[session_id] = revision
        stale = [
            j for j in self.jobs.values()
            if j.session_id == session_id and j.revision < revision and j.status == JobStatus.RUNNING
        ]
        for job in stale:
            job.status = JobStatus.CANCELLED
            job.invalidated.set()
            if job.task:
                job.task.cancel()
            self.tracer.emit(
                "job_invalidated", session_id=session_id, revision=job.revision,
                request_id=job.request_id, tool=job.tool, new_revision=revision, reason=reason,
            )
        return stale

    async def run(
        self,
        session_id: str,
        revision: int,
        tool: str,
        args: dict[str, Any],
        fn: Callable[[], Awaitable[Any]],
        *,
        idempotency_key: str | None = None,
    ) -> Job:
        if revision < self.current_revision(session_id):
            raise StaleJobError(f"revision {revision} is already superseded")

        key = (session_id, idempotency_key) if idempotency_key else None
        if key and key in self._by_key:
            job = self._by_key[key]
            self.tracer.emit(
                "duplicate_suppressed", session_id=session_id, revision=revision,
                request_id=job.request_id, tool=tool, idempotency_key=idempotency_key,
            )
            return await self._await(job)

        job = Job(
            request_id=f"req_{uuid.uuid4().hex[:12]}", session_id=session_id, revision=revision,
            tool=tool, args=args, idempotency_key=idempotency_key,
        )
        self.jobs[job.request_id] = job
        if key:
            self._by_key[key] = job
        self.tracer.emit("job_started", session_id=session_id, revision=revision,
                         request_id=job.request_id, tool=tool, args=args)
        job.task = asyncio.create_task(self._attempts(job, fn))
        job.task.add_done_callback(lambda t, j=job: self._on_done(j, t))
        return await self._await(job)

    async def _attempts(self, job: Job, fn: Callable[[], Awaitable[Any]]) -> Any:
        last: Exception | None = None
        for attempt in range(1, self.max_attempts + 1):
            job.attempts = attempt
            try:
                return await asyncio.wait_for(fn(), self.timeout_s)
            except (ProviderError, TimeoutError) as exc:
                last = exc
                self.tracer.emit(
                    "job_attempt_failed", session_id=job.session_id, revision=job.revision,
                    request_id=job.request_id, tool=job.tool, attempt=attempt, error=str(exc) or type(exc).__name__,
                )
                if attempt < self.max_attempts:
                    await asyncio.sleep(self.backoff_s * attempt)
        assert last is not None
        raise last

    def _on_done(self, job: Job, task: asyncio.Task) -> None:
        job.finished_at = time.perf_counter()
        if task.cancelled():
            job.status = JobStatus.CANCELLED
            return
        exc = task.exception()
        if job.status == JobStatus.CANCELLED or job.revision < self.current_revision(job.session_id):
            # The work could not be stopped in time; drop whatever it produced.
            job.status = JobStatus.CANCELLED
            self.tracer.emit("late_result_suppressed", session_id=job.session_id, revision=job.revision,
                             request_id=job.request_id, tool=job.tool, had_error=exc is not None)
            return
        if exc:
            job.status, job.error = JobStatus.FAILED, str(exc) or type(exc).__name__
            self.tracer.emit("job_failed", session_id=job.session_id, revision=job.revision,
                             request_id=job.request_id, tool=job.tool, attempts=job.attempts,
                             error=job.error, duration_ms=job.duration_ms)
        else:
            job.status, job.result = JobStatus.SUCCEEDED, task.result()
            self.tracer.emit("job_succeeded", session_id=job.session_id, revision=job.revision,
                             request_id=job.request_id, tool=job.tool, attempts=job.attempts,
                             duration_ms=job.duration_ms)

    async def _await(self, job: Job) -> Job:
        assert job.task is not None
        waiter = asyncio.ensure_future(job.invalidated.wait())
        try:
            await asyncio.wait({job.task, waiter}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            waiter.cancel()
        if job.task.done() and not job.task.cancelled():
            job.task.exception()  # mark retrieved; _on_done owns reporting
            await asyncio.sleep(0)  # let _on_done settle the status
        if job.status == JobStatus.CANCELLED or job.revision < self.current_revision(job.session_id):
            raise StaleJobError(f"{job.request_id} belongs to superseded revision {job.revision}")
        if job.status == JobStatus.FAILED:
            raise JobFailedError(job)
        return job
