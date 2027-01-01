"""Resume runs whose process died, and delete artifacts that are past their retention."""

import asyncio
import re
import time
from collections.abc import Callable

from google.adk.artifacts.base_artifact_service import BaseArtifactService
from google.adk.sessions.base_session_service import BaseSessionService

from helios.contracts import Command, RunState, RunStatus
from helios.executor import Submit
from helios.leases import is_live, read_lease
from helios.logging import log_event
from helios.orchestrator import RUN_KEY
from helios.service import HarnessService, SessionBusy
from helios.stores import RunIndex, RunRef

_HARNESS_ARTIFACT = re.compile(r"[0-9a-f]{32}\.")
_WORKING = (RunStatus.PLANNING, RunStatus.EXECUTING, RunStatus.SYNTHESIZING)


def needs_owner(run: RunState | None) -> bool:
    """Whether the run stopped in the middle of work, rather than waiting for a person."""
    return run is not None and (run.status in _WORKING or run.executing is not None)


class Sweeper:
    """Any number of replicas may sweep. The index gives each expired run to one of them."""

    def __init__(
        self,
        service: HarnessService,
        index: RunIndex,
        *,
        lease_ttl_s: float,
        max_parallel: int = 4,
        submit: Submit | None = None,
        clock: Callable[[], float] = lambda: time.time(),
    ) -> None:
        self._service = service
        self._index = index
        self._ttl = lease_ttl_s
        self._limit = max_parallel
        self._submit = submit
        self._clock = clock

    async def sweep(self) -> list[RunRef]:
        """Resume one batch of abandoned runs and return the ones that were resumed."""
        now = self._clock()
        found = await self._index.claim_expired(now=now, until=now + self._ttl, limit=self._limit)
        results = await asyncio.gather(*(self._recover(ref) for ref in found))
        return [ref for ref, resumed in zip(found, results, strict=True) if resumed]

    async def _recover(self, ref: RunRef) -> bool:
        try:
            session = await self._service.load_session(ref.user_id, ref.session_id)
            raw = session.state.get(RUN_KEY) if session is not None else None
            run = RunState.model_validate(raw) if raw is not None else None
            if session is None or not needs_owner(run):
                await self._index.remove(ref)
                return False
            lease = read_lease(session.state)
            if lease is not None and is_live(lease, self._clock()):
                await self._index.touch(ref, lease.expires_at)
                return False
            command = Command(kind="resume", actor="helios-sweeper", automatic=True)
            if self._submit is not None:
                await self._submit(ref.user_id, ref.session_id, command, None)
            else:
                async for _ in self._service.execute(ref.user_id, ref.session_id, command):
                    pass
            return True
        except SessionBusy:
            return False
        except Exception as exc:
            # One bad session must not stop the sweep. It is tried again when its claim ends.
            log_event("sweep_failed", session_id=ref.session_id, error=type(exc).__name__)
            return False

    async def run(self, *, interval_s: float) -> None:
        """Sweep until cancelled."""
        while True:
            try:
                resumed = await self.sweep()
            except Exception as exc:
                log_event("sweep_failed", error=type(exc).__name__)
                resumed = []
            if not resumed:
                await asyncio.sleep(interval_s)


async def delete_old_artifacts(
    sessions: BaseSessionService,
    artifacts: BaseArtifactService,
    *,
    app_name: str,
    older_than: float,
) -> int:
    """Delete harness artifacts of sessions untouched since ``older_than`` with no active run.

    Reads every session of the app, so run it daily rather than in the sweep loop.
    """
    deleted = 0
    listed = await sessions.list_sessions(app_name=app_name)
    for session in listed.sessions:
        raw = session.state.get(RUN_KEY)
        run = RunState.model_validate(raw) if raw is not None else None
        if session.last_update_time >= older_than or (
            run is not None and run.status not in (RunStatus.SUCCEEDED, RunStatus.FAILED)
        ):
            continue
        owner = {"app_name": app_name, "user_id": session.user_id, "session_id": session.id}
        for key in await artifacts.list_artifact_keys(**owner):
            # Leave anything the host application stored in the same session alone.
            if _HARNESS_ARTIFACT.match(key):
                await artifacts.delete_artifact(**owner, filename=key)
                deleted += 1
    return deleted
