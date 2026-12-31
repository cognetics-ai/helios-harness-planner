"""Start or resume a Helios run from the terminal."""

import argparse
import asyncio
import json
import sys
from collections.abc import Sequence
from contextlib import aclosing
from getpass import getuser
from importlib import import_module
from pathlib import Path

from google.adk.artifacts.file_artifact_service import FileArtifactService
from google.adk.sessions.database_session_service import DatabaseSessionService
from sqlalchemy.engine import make_url

from helios.app import build_app
from helios.contracts import PendingAction, RunStatus
from helios.service import HarnessService
from helios.tools.registry import ToolRegistry

_DEFAULT_DB = "sqlite+aiosqlite:///helios.db"


def _load_registry(spec: str) -> ToolRegistry:
    module, separator, name = spec.partition(":")
    if not separator or not module or not name:
        raise ValueError("--tools must use module:factory")
    factory = getattr(import_module(module), name)
    if not callable(factory):
        raise ValueError(f"{spec!r} must be callable")
    registry = factory()
    if not isinstance(registry, ToolRegistry):
        raise ValueError(f"{spec!r} must return a ToolRegistry")
    return registry


def _artifact_directory(db_url: str) -> Path:
    url = make_url(db_url)
    database = url.database
    if url.query.get("uri") in ("true", "1") and database is not None:
        database = database.removeprefix("file:")
    if (
        url.get_backend_name() != "sqlite"
        or not database
        or database == ":memory:"
        or url.query.get("mode") == "memory"
    ):
        raise ValueError("--db must name a file-backed SQLite database for persistent artifacts")
    path = Path(database)
    return path.with_name(f"{path.name}.artifacts")


async def _run(args: argparse.Namespace) -> int:
    app = build_app(registry=_load_registry(args.tools))
    artifacts = await asyncio.to_thread(FileArtifactService, _artifact_directory(args.db))
    user_id = getuser()
    async with DatabaseSessionService(db_url=args.db) as sessions:
        service = HarnessService(app, session_service=sessions, artifact_service=artifacts)
        if args.command == "run":
            stream = service.start(user_id=user_id, session_id=args.session, goal=args.goal)
        else:
            stream = service.resume(user_id=user_id, session_id=args.session)

        while True:
            last_event = None
            async with aclosing(stream) as events:
                async for event in events:
                    print(event.type)
                    if event.text:
                        print(event.text)
                    last_event = event

            if last_event is None:
                return 1
            if last_event.type == "run_finished":
                return 0 if last_event.status == RunStatus.SUCCEEDED else 1
            if last_event.type != "approval_required":
                return 1

            action = PendingAction.model_validate(last_event.data["actions"][0])
            print(f"Tool {action.tool}")
            print(json.dumps(action.args, ensure_ascii=False, sort_keys=True))
            try:
                reply = await asyncio.to_thread(input, "Approve? [y/N] ")
            except EOFError:
                reply = ""
            decide = service.approve if reply == "y" else service.deny
            stream = decide(
                user_id=user_id, session_id=args.session, action_id=action.action_id, actor=user_id
            )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="start a run")
    run.add_argument("goal")
    resume = commands.add_parser("resume", help="resume a run")
    for command in (run, resume):
        command.add_argument("--tools", required=True, metavar="MODULE:FACTORY")
        command.add_argument("--session", default="default", metavar="ID")
        command.add_argument("--db", default=_DEFAULT_DB, metavar="URL")

    args = parser.parse_args(argv)
    try:
        return asyncio.run(_run(args))
    except Exception as exc:
        print(f"Helios: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
