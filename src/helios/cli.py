"""Start and operate Helios runs from the terminal."""

import argparse
import asyncio
import json
import os
import signal
import sys
import time
from collections.abc import AsyncGenerator, Coroutine, Sequence
from contextlib import aclosing, suppress
from getpass import getuser
from importlib import import_module
from typing import Any, cast

from helios.app import build_app
from helios.audit import JsonlAuditSink, verify_audit_log
from helios.capabilities.catalog import Capabilities
from helios.capabilities.manifest import open_capabilities
from helios.config import HarnessConfig
from helios.contracts import PendingAction, RunStatus
from helios.executor import QueueExecutor, QueueWorker
from helios.logging import configure_logging
from helios.service import Authenticator, HarnessEvent, HarnessService
from helios.storage import Storage, open_storage
from helios.sweeper import Sweeper, delete_old_artifacts
from helios.tools.registry import ToolRegistry
from helios.transitions import open_questions

WAITING = 3  # exit code: paused until someone else approves
_DECISIONS = ("approve", "deny", "approve-plan", "deny-plan")
_USER_COMMANDS = ("run", "resume", *_DECISIONS, "answer", "cancel", "status")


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


def _build_service(
    config: HarnessConfig,
    storage: Storage,
    capabilities: Capabilities,
    authenticator: Authenticator | None = None,
) -> HarnessService:
    app = build_app(
        capabilities=capabilities,
        config=config,
        signals=storage.stores,
        quota=storage.stores,
    )
    return HarnessService(
        app,
        session_service=storage.sessions,
        artifact_service=storage.artifacts,
        authenticator=authenticator,
        audit=JsonlAuditSink(config.audit_path) if config.audit_path else None,
        signals=storage.stores,
        index=storage.stores,
    )


async def _user_command(
    args: argparse.Namespace,
    config: HarnessConfig,
    storage: Storage,
    capabilities: Capabilities,
) -> int:
    caller, credential, authenticator = await _identify(args, config)
    service = _build_service(config, storage, capabilities, authenticator)
    user_id: str = args.owner or caller
    session_id: str = args.session

    if args.command == "status":
        run = await service.state(user_id=user_id, session_id=session_id)
        if run is None:
            print("no run in this session")
            return 1
        print(f"{run.status.value} {run.run_id}")
        for mid, milestone in run.milestones.items():
            print(f"{mid}: {milestone.status.value}")
            if milestone.pending is not None:
                print(f"waiting for approval: {milestone.pending.action_id}")
        if run.pending_plan is not None:
            print(f"plan waiting for approval: {run.pending_plan.action_id}")
        for name, question in open_questions(run).items():
            print(f"question {name}: {question}")
        if text := run.final_answer or run.failure:
            print(text)
        return 0

    if config.executor == "queue" and args.command != "cancel":
        queue = QueueExecutor(service, storage.queue)
        if args.command == "run":
            job = await queue.start(
                user_id=user_id, session_id=session_id, goal=args.goal, actor=credential
            )
        elif args.command == "resume":
            job = await queue.resume(user_id=user_id, session_id=session_id)
        elif args.command == "answer":
            job = await queue.answer(
                user_id=user_id,
                session_id=session_id,
                answer=args.answer,
                question_id=args.question,
                actor=credential,
            )
        else:
            job = await getattr(queue, args.command.replace("-", "_"))(
                user_id=user_id, session_id=session_id, action_id=args.action, actor=credential
            )
        print(f"queued {job}")
        return 0

    if args.command == "run":
        # In development the owner and the caller are the same person.
        identity = {"actor": credential} if authenticator is not None else {}
        stream = service.start(user_id=user_id, session_id=session_id, goal=args.goal, **identity)
    elif args.command in _DECISIONS:
        stream = getattr(service, args.command.replace("-", "_"))(
            user_id=user_id, session_id=session_id, action_id=args.action, actor=credential
        )
    elif args.command == "answer":
        stream = service.answer(
            user_id=user_id,
            session_id=session_id,
            answer=args.answer,
            question_id=args.question,
            actor=credential,
        )
    elif args.command == "cancel":
        stream = service.cancel(user_id=user_id, session_id=session_id)
    else:
        stream = service.resume(user_id=user_id, session_id=session_id, force=args.force)
    return await _follow(service, stream, config, user_id, session_id, credential)


async def _follow(
    service: HarnessService,
    stream: AsyncGenerator[HarnessEvent, None],
    config: HarnessConfig,
    user_id: str,
    session_id: str,
    credential: str,
) -> int:
    """Print a run's progress and ask about each pending action in development."""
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
        if last_event.type == "cancel_requested" or last_event.data.get("cancelled"):
            return 0
        if last_event.type == "run_finished":
            return 0 if last_event.status == RunStatus.SUCCEEDED else 1
        if last_event.type == "input_required":
            question_id, question = next(iter(last_event.data["questions"].items()))
            reply = await _prompt(f"{question}\n> ")
            if not reply.strip():
                print(f"Waiting for an answer: helios answer TEXT --question {question_id}")
                return WAITING
            stream = service.answer(
                user_id=user_id,
                session_id=session_id,
                answer=reply,
                question_id=question_id,
                actor=credential,
            )
            continue
        if last_event.type == "approval_required":
            action = PendingAction.model_validate(last_event.data["actions"][0])
            action_id, command = action.action_id, "approve"
            print(f"Tool {action.tool}")
            print(json.dumps(action.args, ensure_ascii=False, sort_keys=True))
        elif last_event.type == "plan_approval_required":
            action_id, command = last_event.data["action_id"], "approve-plan"
            print(json.dumps(last_event.data["estimate"], sort_keys=True))
        else:
            return 1
        if config.env != "dev":
            print(f"Waiting for approval: helios {command} {action_id} --owner {user_id}")
            return WAITING
        approved = await _prompt("Approve? [y/N] ") == "y"
        if command == "approve":
            decide = service.approve if approved else service.deny
        else:
            decide = service.approve_plan if approved else service.deny_plan
        stream = decide(
            user_id=user_id, session_id=session_id, action_id=action_id, actor=credential
        )


async def _prompt(text: str) -> str:
    """Ask on the terminal. With nobody there, the answer is empty."""
    try:
        return await asyncio.to_thread(input, text)
    except EOFError:
        return ""


async def _until_stopped(work: Coroutine[Any, Any, None]) -> None:
    """Run a service loop until SIGINT or SIGTERM. Runs cut short are left to the sweeper."""
    task = asyncio.create_task(work)
    loop = asyncio.get_running_loop()
    for name in (signal.SIGINT, signal.SIGTERM):
        with suppress(NotImplementedError):
            loop.add_signal_handler(name, task.cancel)
    with suppress(asyncio.CancelledError):
        await task


async def _operator_command(
    args: argparse.Namespace,
    config: HarnessConfig,
    storage: Storage,
    capabilities: Capabilities,
) -> int:
    service = _build_service(config, storage, capabilities)
    if args.command == "cleanup":
        cutoff = time.time() - config.artifact_retention_days * 86400
        deleted = await delete_old_artifacts(
            storage.sessions, storage.artifacts, app_name=service.app_name, older_than=cutoff
        )
        await storage.stores.purge(before=cutoff)
        print(f"deleted {deleted} artifacts")
        return 0

    if args.command == "worker":
        worker = QueueWorker(service, storage.queue, claim_s=config.lease_ttl_s)
        if args.once:
            return 0 if await worker.run_once() else 1
        await _until_stopped(worker.run())
        return 0

    sweeper = Sweeper(
        service,
        storage.stores,
        lease_ttl_s=config.lease_ttl_s,
        submit=QueueExecutor(service, storage.queue).submit if config.executor == "queue" else None,
    )
    if args.once:
        print(f"resumed {len(await sweeper.sweep())} runs")
        return 0
    await _until_stopped(sweeper.run(interval_s=args.interval))
    return 0


async def _run(args: argparse.Namespace) -> int:
    config = HarnessConfig()
    if config.log_json:
        configure_logging()
    # Only a command that may run tools connects to MCP servers.
    idle = args.command in ("status", "cancel", "cleanup") or (
        config.executor == "queue" and args.command != "worker"
    )
    directory = None if idle else config.capabilities_dir
    async with (
        open_storage(config, db_url=args.db) as storage,
        open_capabilities(_load_registry(args.tools), directory) as capabilities,
    ):
        if args.command in _USER_COMMANDS:
            return await _user_command(args, config, storage, capabilities)
        return await _operator_command(args, config, storage, capabilities)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    added = {
        name: commands.add_parser(name, help=text)
        for name, text in {
            "run": "start a run",
            "resume": "continue a run that stopped",
            "approve": "approve a pending action",
            "deny": "deny a pending action",
            "approve-plan": "let a proposed plan start",
            "deny-plan": "reject a proposed plan and end the run",
            "answer": "answer a question from the run",
            "cancel": "stop a run, even while it is working",
            "status": "show a session's run",
            "worker": "run queued commands (HELIOS_EXECUTOR=queue)",
            "sweeper": "resume runs whose process died",
            "cleanup": "delete artifacts past their retention",
        }.items()
    }
    added["run"].add_argument("goal")
    added["resume"].add_argument(
        "--force", action="store_true", help="take the run from a process you know is dead"
    )
    added["answer"].add_argument("answer")
    added["answer"].add_argument(
        "--question", metavar="ID", help="which question, if there are several"
    )
    for name in _DECISIONS:
        added[name].add_argument("action", metavar="ACTION_ID")
    for name in ("worker", "sweeper"):
        added[name].add_argument("--once", action="store_true", help="do one round and exit")
    added["sweeper"].add_argument("--interval", type=float, default=30.0, metavar="SECONDS")
    for name, command in added.items():
        command.add_argument("--tools", required=True, metavar="MODULE:FACTORY")
        command.add_argument("--db", metavar="URL", help="overrides HELIOS_DB_URL")
        if name in _USER_COMMANDS:
            command.add_argument("--session", default="default", metavar="ID")
            command.add_argument(
                "--auth", metavar="MODULE:FACTORY", help="returns an Authenticator"
            )
            command.add_argument(
                "--owner", metavar="USER", help="whose session it is, if not yours"
            )
    audit = commands.add_parser("audit-verify", help="check the audit log's hash chain")
    audit.add_argument("path")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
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
