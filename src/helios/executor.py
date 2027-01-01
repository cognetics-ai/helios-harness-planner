"""Run commands on worker processes through a queue, instead of in the caller's process."""

import asyncio
import time
from collections.abc import Awaitable, Callable
from uuid import uuid4

from helios.contracts import WAITING_STATUSES, Command, RunState, RunStatus
from helios.logging import log_event
from helios.service import HarnessService, SessionBusy
from helios.stores import Job, JobQueue

Submit = Callable[[str, str, Command, str | None], Awaitable[str]]
_RETRY_DELAY_S = 5.0


class QueueExecutor:
    """Verify the caller here, where the credential is, and queue only the resolved identity."""

    def __init__(self, service: HarnessService, queue: JobQueue) -> None:
        self._service = service
        self._queue = queue

    async def submit(
        self, user_id: str, session_id: str, command: Command, message: str | None = None
    ) -> str:
        """Queue a command whose actor is already verified and return the job ID."""
        job_id = uuid4().hex
        await self._queue.put(
            Job(job_id, user_id, session_id, command.model_copy(update={"id": job_id}), message)
        )
        return job_id

    async def start(
        self, *, user_id: str, session_id: str, goal: str, actor: str | None = None
    ) -> str:
        command = await self._service.identify(Command(kind="start"), user_id, actor)
        return await self.submit(user_id, session_id, command, goal)

    async def resume(self, *, user_id: str, session_id: str) -> str:
        return await self.submit(user_id, session_id, Command(kind="resume", actor=user_id))

    async def approve(self, *, user_id: str, session_id: str, action_id: str, actor: str) -> str:
        command = Command(kind="approve", action_id=action_id)
        command = await self._service.identify(command, user_id, actor)
        return await self.submit(user_id, session_id, command)

    async def deny(self, *, user_id: str, session_id: str, action_id: str, actor: str) -> str:
        command = Command(kind="deny", action_id=action_id)
        command = await self._service.identify(command, user_id, actor)
        return await self.submit(user_id, session_id, command)

    async def approve_plan(
        self, *, user_id: str, session_id: str, action_id: str, actor: str
    ) -> str:
        command = Command(kind="approve_plan", action_id=action_id)
        command = await self._service.identify(command, user_id, actor)
        return await self.submit(user_id, session_id, command)

    async def deny_plan(self, *, user_id: str, session_id: str, action_id: str, actor: str) -> str:
        command = Command(kind="deny_plan", action_id=action_id)
        command = await self._service.identify(command, user_id, actor)
        return await self.submit(user_id, session_id, command)

    async def answer(
        self,
        *,
        user_id: str,
        session_id: str,
        answer: str,
        question_id: str | None = None,
        actor: str | None = None,
    ) -> str:
        command = Command(kind="answer", answer=answer, question_id=question_id)
        command = await self._service.identify(command, user_id, actor)
        return await self.submit(user_id, session_id, command)


def _redelivered(command: Command, run: RunState | None) -> Command | None:
    """Decide what is left of a command that another worker may have started.

    Returns None when nothing is left to do.
    """
    active = run is not None and run.status not in (RunStatus.SUCCEEDED, RunStatus.FAILED)
    if run is None or not active:
        # Either the command never began, or the run that it served has ended.
        began = run is not None and run.command_id == command.id
        return command if command.kind == "start" and not began else None
    resume = Command(kind="resume", id=command.id, actor=command.actor, automatic=True)
    if run.last_command_id == command.id and command.kind == "answer":
        return None if run.status in WAITING_STATUSES else resume
    if command.kind == "start":
        return resume if run.command_id == command.id else command
    if run.executing is not None or run.status not in WAITING_STATUSES:
        return resume
    waiting = {m.pending.action_id for m in run.milestones.values() if m.pending is not None}
    if run.pending_plan is not None:
        waiting.add(run.pending_plan.action_id)
    return command if command.kind in ("resume", "answer") or command.action_id in waiting else None


class QueueWorker:
    """Take jobs one at a time. The session lease keeps two workers off one run."""

    def __init__(
        self,
        service: HarnessService,
        queue: JobQueue,
        *,
        claim_s: float = 60.0,
        max_deliveries: int = 20,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._service = service
        self._queue = queue
        self._claim_s = claim_s
        self._max_deliveries = max_deliveries
        self._clock = clock

    async def run_once(self) -> bool:
        """Process one job. Return False if the queue was empty."""
        now = self._clock()
        job = await self._queue.claim(now=now, until=now + self._claim_s)
        if job is None:
            return False
        work = asyncio.create_task(self._execute(job))
        keep = asyncio.create_task(self._keep(job, work))
        try:
            await work
        except SessionBusy:
            # Another command is running in this session. This one waits its turn.
            if job.deliveries >= self._max_deliveries:
                await self._queue.finish(job, error="the session stayed busy")
            else:
                await self._queue.release(job, available_at=self._clock() + _RETRY_DELAY_S)
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if current is not None and current.cancelling():
                work.cancel()
                raise
            log_event("job_claim_lost", job_id=job.id)
        except Exception as exc:
            log_event("job_failed", job_id=job.id, error=type(exc).__name__)
            if job.deliveries >= self._max_deliveries:
                await self._queue.finish(job, error=type(exc).__name__)
            else:
                await self._queue.release(job, available_at=self._clock() + _RETRY_DELAY_S)
        else:
            await self._queue.finish(job)
        finally:
            keep.cancel()
            # Not ``suppress``: that would also swallow a cancel of this worker.
            await asyncio.gather(keep, return_exceptions=True)
        return True

    async def _keep(self, job: Job, work: asyncio.Task[None]) -> None:
        while True:
            await asyncio.sleep(self._claim_s / 3)
            try:
                held = await self._queue.extend(job, self._clock() + self._claim_s)
            except Exception as exc:
                log_event("job_extend_failed", job_id=job.id, error=type(exc).__name__)
                continue
            if not held:
                work.cancel()
                return

    async def _execute(self, job: Job) -> None:
        command: Command | None = job.command
        if job.deliveries > 1:
            run = await self._service.state(user_id=job.user_id, session_id=job.session_id)
            command = _redelivered(job.command, run)
        if command is None:
            return
        async for _ in self._service.execute(job.user_id, job.session_id, command, job.message):
            pass

    async def run(self, *, poll_s: float = 1.0) -> None:
        """Work until cancelled."""
        while True:
            try:
                busy = await self.run_once()
            except Exception as exc:
                log_event("queue_failed", error=type(exc).__name__)
                busy = False
            if not busy:
                await asyncio.sleep(poll_s)
