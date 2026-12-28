"""Definition of done for one task in TASKS.md.

    python scripts/gate.py T05              check
    python scripts/gate.py T05 --mark-done  check, then tick the box
    python scripts/gate.py --next           print the next unfinished task

Checks: dependencies ticked; only the task's files changed; every required test exists and
passes; full suite, ruff and mypy clean. Exit code 0 means done.
"""

from __future__ import annotations

import argparse
import ast
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TASKS = ROOT / "TASKS.md"
PY_DIRS = ["src", "tests", "scripts", "apps"]


@dataclass(frozen=True)
class Task:
    id: str
    depends_on: list[str]
    files: list[str]
    tests: list[str]
    done: bool

    @property
    def test_files(self) -> list[str]:
        return [f for f in self.files if re.fullmatch(r"tests/.*/test_\w+\.py", f)]


def load() -> dict[str, Task]:
    text = TASKS.read_text(encoding="utf-8")
    done = set(re.findall(r"^- \[x\] (T\d+)", text, re.M))
    tasks = {}
    for section in re.split(r"^## (?=T\d+:)", text, flags=re.M)[1:]:
        task_id = section[:3]
        depends = re.search(r"\*\*Depends on:\*\* (.*)", section)
        files = re.search(r"\*\*Files:\*\* (.*)", section)
        if not depends or not files:
            sys.exit(f"TASKS.md: {task_id} has no Depends on or Files line")
        tasks[task_id] = Task(
            id=task_id,
            depends_on=re.findall(r"T\d+", depends[1]),
            files=re.findall(r"`([^`]+)`", files[1]),
            tests=re.findall(r"^  - `(test_\w+)`", section, re.M),
            done=task_id in done,
        )
    return tasks


def run(*command: str) -> tuple[int, str]:
    result = subprocess.run(  # noqa: S603
        command, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    return result.returncode, (result.stdout + result.stderr).strip()


def changed_files() -> set[str]:
    code, out = run(
        "git", "-c", "core.quotepath=off", "status", "--porcelain", "-uall", "--no-renames"
    )
    if code:
        sys.exit(f"git status failed: {out}")
    # run() strips the output, which can eat the first line's leading space.
    return {re.sub(r"^\s*\S{1,2}\s+", "", line) for line in out.splitlines()}


def defined_tests(files: list[str]) -> set[str]:
    names: set[str] = set()
    for file in files:
        path = ROOT / file
        if path.exists():
            tree = ast.parse(path.read_text(encoding="utf-8"))
            names |= {
                n.name
                for n in ast.walk(tree)
                if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)
            }
    return names


def passed_tests(report: Path, files: list[str]) -> set[str]:
    """Names whose every case ran and passed in the task's own files."""
    modules = {f.removesuffix(".py").replace("/", ".") for f in files}
    good: set[str] = set()
    bad: set[str] = set()
    for case in ET.parse(report).iter("testcase"):  # noqa: S314 - our own pytest wrote it
        classname = case.get("classname", "")
        if not any(classname == m or classname.startswith(m + ".") for m in modules):
            continue
        name = case.get("name", "").split("[")[0]
        failed = any(case.find(tag) is not None for tag in ("failure", "error", "skipped"))
        (bad if failed else good).add(name)
    return good - bad


def check(task: Task, tasks: dict[str, Task]) -> list[str]:
    problems: list[str] = []
    if missing := [d for d in task.depends_on if not tasks[d].done]:
        problems.append(f"depends on unfinished {', '.join(missing)}")
    if extra := sorted(changed_files() - set(task.files)):
        problems.append("changed files outside this task: " + ", ".join(extra))
    if absent := [f for f in task.files if not (ROOT / f).exists()]:
        problems.append("missing files: " + ", ".join(absent))
    if undefined := [t for t in task.tests if t not in defined_tests(task.test_files)]:
        problems.append("required tests not written: " + ", ".join(undefined))

    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "report.xml"
        code, out = run(
            sys.executable, "-m", "pytest", "-m", "not live", "-p", "no:cacheprovider",
            f"--junitxml={report}",
        )  # fmt: skip
        if code:
            problems.append("pytest failed:\n" + out[-6000:])
        elif report.exists():
            offline = [f for f in task.test_files if not f.startswith("tests/live/")]
            not_passed = set(task.tests) & defined_tests(offline) - passed_tests(report, offline)
            if not_passed:
                problems.append(
                    "required tests skipped or not run: " + ", ".join(sorted(not_passed))
                )

    for label, *command in (
        ("ruff check", "ruff", "check", *PY_DIRS),
        ("ruff format", "ruff", "format", "--check", *PY_DIRS),
        ("mypy", "mypy"),
    ):
        code, out = run(sys.executable, "-m", *command)
        if code:
            problems.append(f"{label} failed:\n{out[-4000:]}")
    return problems


def mark_done(task_id: str) -> None:
    text = TASKS.read_text(encoding="utf-8")
    TASKS.write_text(text.replace(f"- [ ] {task_id} ", f"- [x] {task_id} ", 1), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Definition of done for one task.")
    parser.add_argument("task", nargs="?")
    parser.add_argument("--mark-done", action="store_true")
    parser.add_argument("--next", action="store_true")
    args = parser.parse_args()
    tasks = load()

    if args.next:
        todo = [
            t for t in tasks.values() if not t.done and all(tasks[d].done for d in t.depends_on)
        ]
        print(todo[0].id if todo else "")
        return 0
    if args.task not in tasks:
        parser.error(f"unknown task {args.task!r}")

    if problems := check(tasks[args.task], tasks):
        print(f"GATE FAILED: {args.task}\n")
        print("\n\n".join(f"{i}. {p}" for i, p in enumerate(problems, 1)))
        return 1
    if args.mark_done:
        mark_done(args.task)
    print(f"GATE PASSED: {args.task}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
