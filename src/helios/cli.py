"""Start or resume a Helios run from the terminal."""

import argparse
import asyncio
import json
import os
import sys
from collections.abc import Sequence
from contextlib import aclosing
from getpass import getuser
from importlib import import_module
from pathlib import Path
from typing import cast

from google.adk.artifacts.file_artifact_service import FileArtifactService
from google.adk.sessions.database_session_service import DatabaseSessionService
from sqlalchemy.engine import make_url

from helios.app import build_app
from helios.audit import JsonlAuditSink, verify_audit_log
from helios.config import HarnessConfig
from helios.contracts import PendingAction, RunStatus
from helios.service import Authenticator, HarnessService
from helios.tools.registry import ToolRegistry

WAITING = 3  # exit code: paused until someone else approves
_DEFAULT_DB = "sqlite+aiosqlite:///helios.db"


def _call_factory(option: str, spec: str) -> object:
    module, separator, name = spec.partition(":")
    if not separator or not module or not name:
        raise ValueError(f"{option} must use module:factory")
    factory = getattr(import_module(module), name)
    if not callable(factory):
        raise ValueError(f"{spec!r} must be callable")
    return cast(object, factory())


def _load_registry(spec: str) -> ToolRegistry:
    registry = _call_factory("--tools", spec)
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


async def _identify(
    args: argparse.Namespace, config: HarnessConfig
) -> tuple[str, str, Authenticator | None]:
    """Return the caller's ID, the credential to send and how the service should verify it."""
    if config.env == "dev":
        return getuser(), getuser(), None
    if args.auth is None:
        raise PermissionError(
            "production needs a verified identity. Pass --auth MODULE:FACTORY and set "
            "HELIOS_CREDENTIAL, or set HELIOS_ENV=dev to work alone on this machine"
        )
    authenticator = cast(Authenticator, _call_factory("--auth", args.auth))
    credential = os.environ.get("HELIOS_CREDENTIAL", "")
    return (await authenticator(credential)).id, credential, authenticator


async def _run(args: argparse.Namespace) -> int:
    config = HarnessConfig()
    caller, credential, authenticator = await _identify(args, config)
    app = build_app(registry=_load_registry(args.tools), config=config)
    artifacts = await asyncio.to_thread(FileArtifactService, _artifact_directory(args.db))
    user_id = args.owner or caller
    async with DatabaseSessionService(db_url=args.db) as sessions:
        service = HarnessService(
            app,
            session_service=sessions,
            artifact_service=artifacts,
            authenticator=authenticator,
            audit=JsonlAuditSink(config.audit_path) if config.audit_path else None,
        )
        if args.command == "run":
            stream = (
                service.start(user_id=user_id, session_id=args.session, goal=args.goal)
                if authenticator is None
                else service.start(
                    user_id=user_id, session_id=args.session, goal=args.goal, actor=credential
                )
            )
        elif args.command in ("approve", "deny"):
            stream = (service.approve if args.command == "approve" else service.deny)(
                user_id=user_id, session_id=args.session, action_id=args.action, actor=credential
            )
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
            if config.env != "dev":
                print(f"Waiting for approval: helios approve {action.action_id} --owner {user_id}")
                return WAITING
            try:
                reply = await asyncio.to_thread(input, "Approve? [y/N] ")
            except EOFError:
                reply = ""
            decide = service.approve if reply == "y" else service.deny
            stream = decide(
                user_id=user_id,
                session_id=args.session,
                action_id=action.action_id,
                actor=credential,
            )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="start a run")
    run.add_argument("goal")
    resume = commands.add_parser("resume", help="resume a run")
    approve = commands.add_parser("approve", help="approve a pending action")
    deny = commands.add_parser("deny", help="deny a pending action")
    for command in (approve, deny):
        command.add_argument("action", metavar="ACTION_ID")
    for command in (run, resume, approve, deny):
        command.add_argument("--tools", required=True, metavar="MODULE:FACTORY")
        command.add_argument("--auth", metavar="MODULE:FACTORY", help="returns an Authenticator")
        command.add_argument("--owner", metavar="USER", help="whose session it is, if not yours")
        command.add_argument("--session", default="default", metavar="ID")
        command.add_argument("--db", default=_DEFAULT_DB, metavar="URL")
    audit = commands.add_parser("audit-verify", help="check the audit log's hash chain")
    audit.add_argument("path")

    args = parser.parse_args(argv)
    try:
        if args.command == "audit-verify":
            count, head = verify_audit_log(args.path)
            print(f"{count} records, head {head}")
            return 0
        return asyncio.run(_run(args))
    except Exception as exc:
        print(f"Helios: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
