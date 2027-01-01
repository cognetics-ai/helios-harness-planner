"""One replica for the load tests. Run as a process, it can be killed."""

import asyncio
import sys
from collections.abc import AsyncIterator
from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass, field

from evals.puppet import Puppet, milestone

from helios.app import build_app
from helios.approvals import DevelopmentPolicy
from helios.capabilities.tools import Effect, ToolRegistry, ToolSpec
from helios.config import HarnessConfig
from helios.service import HarnessService
from helios.storage import Storage, open_storage

USER = "load"


@dataclass
class Replica:
    service: HarnessService
    storage: Storage
    config: HarnessConfig
    worked: list[str] = field(default_factory=list)


@asynccontextmanager
async def open_replica(url: str, files: str, *, tool_s: float = 0.01) -> AsyncIterator[Replica]:
    """Three milestones, two of them in parallel. Every model call and tool call takes time."""
    config = HarnessConfig(
        lease_ttl_s=2,
        lease_heartbeat_s=0.5,
        cancel_poll_s=0.2,
        tool_timeout_s=60,
        artifact_url=files,
        _env_file=None,
    )
    worked: list[str] = []

    async def work(item: str) -> str:
        """Do some work."""
        worked.append(item)
        print("working", flush=True)
        await asyncio.sleep(tool_s)
        return item

    tools = ToolRegistry(ToolSpec(work, Effect.READ, untrusted_output=False))
    plan = [
        milestone("m1", ["work"]),
        milestone("m2", ["work"]),
        milestone("m3", ["work"], ["m1", "m2"]),
    ]
    async with open_storage(config, db_url=url) as storage:
        app = build_app(
            registry=tools,
            config=config,
            router=Puppet(plan, [("work", {"item": "x"})], delay_s=0.005),
            policy=DevelopmentPolicy(),
            signals=storage.stores,
        )
        service = HarnessService(
            app,
            session_service=storage.sessions,
            artifact_service=storage.artifacts,
            signals=storage.stores,
            index=storage.stores,
        )
        yield Replica(service, storage, config, worked)


async def _main(url: str, files: str, session_id: str) -> None:
    async with open_replica(url, files, tool_s=600) as replica:
        async with aclosing(
            replica.service.start(user_id=USER, session_id=session_id, goal="Work")
        ) as events:
            async for _ in events:
                pass


if __name__ == "__main__":
    asyncio.run(_main(*sys.argv[1:]))
