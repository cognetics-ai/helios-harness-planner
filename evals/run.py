"""Score the suites, write a JSON report and compare it with the stored baseline.

python -m evals.run --offline            # no model, no key
python -m evals.run --suite tasks        # calls the configured models
python -m evals.run --record             # store the results as the new baseline
"""

import argparse
import asyncio
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from evals.suites import SUITES, Context, Result, live_context, load_cases
from helios.config import HarnessConfig

BASELINE = Path(__file__).parent / "baseline.json"
_MAX_ERROR_SHARE = 0.1


async def run_suite(
    name: str, context: Context, *, repeat: int = 1, parallel: int = 4, timeout_s: float = 600
) -> dict[str, Any]:
    suite = SUITES[name]
    slots = asyncio.Semaphore(parallel)

    async def one(case: dict[str, Any], turn: int) -> dict[str, Any]:
        entry: dict[str, Any] = {"id": case["id"], "turn": turn, "error": None}
        async with slots:
            try:
                async with asyncio.timeout(timeout_s):
                    result = await suite.run(case, context)
            except Exception as exc:
                # A case that breaks is a failed case. It must not make the average look better.
                result = Result({})
                entry["error"] = f"{type(exc).__name__}: {exc}"[:500]
        return {**entry, **asdict(result)}

    cases = load_cases(suite.data)
    entries = await asyncio.gather(*(one(c, turn) for turn in range(repeat) for c in cases))
    errors = sum(entry["error"] is not None for entry in entries)
    metrics = {}
    for metric in suite.metrics:
        values = [entry["scores"][metric] for entry in entries if metric in entry["scores"]]
        if values:
            metrics[metric] = round(sum(values) / len(values), 4)
    if len(suite.metrics) == 1 and entries:
        # Every case has the only metric, so a broken case can count as zero.
        (metric,) = suite.metrics
        total = sum(entry["scores"].get(metric, 0.0) for entry in entries)
        metrics[metric] = round(total / len(entries), 4)
    return {
        "metrics": metrics,
        "errors": errors,
        "cases": entries,
        "tokens": sum(entry["tokens"] for entry in entries),
    }


def compare(
    suites: dict[str, dict[str, Any]], baseline: dict[str, Any]
) -> tuple[list[str], list[str]]:
    """Return the regressions, and the metrics that have no recorded value to compare with."""
    problems, unrecorded = [], []
    for name, suite in suites.items():
        if suite["errors"] > _MAX_ERROR_SHARE * len(suite["cases"]):
            problems.append(f"{name}: {suite['errors']} of {len(suite['cases'])} cases broke")
        for metric in SUITES[name].metrics:
            rule = baseline["metrics"].get(metric, {})
            value = suite["metrics"].get(metric)
            if value is None:
                problems.append(f"{metric}: no case produced a score")
                continue
            if value < (floor := rule.get("min", 0.0)):
                problems.append(f"{metric}: {value} is below the minimum of {floor}")
            stored = rule.get("value")
            if stored is None:
                unrecorded.append(metric)
            elif value < stored - rule.get("max_drop", 0.0) - 1e-9:
                allowed = rule.get("max_drop", 0.0)
                problems.append(f"{metric}: {value}, was {stored} (may drop by {allowed})")
    return problems, unrecorded


def record(suites: dict[str, dict[str, Any]], baseline: dict[str, Any]) -> dict[str, Any]:
    """Store the values that were measured. Limits and all other metrics stay as they are."""
    metrics = {name: dict(rule) for name, rule in baseline["metrics"].items()}
    for suite in suites.values():
        for metric, value in suite["metrics"].items():
            metrics.setdefault(metric, {})["value"] = value
    return {**baseline, "metrics": metrics}


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m evals.run", description=__doc__)
    parser.add_argument("--suite", action="append", choices=sorted(SUITES))
    parser.add_argument("--offline", action="store_true", help="only suites that call no model")
    parser.add_argument("--repeat", type=int, default=1, help="run each live case this often")
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument("--report", type=Path, default=Path("evals/reports/latest.json"))
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--record", action="store_true", help="store the results as the baseline")
    parser.add_argument(
        "--require-baseline", action="store_true", help="fail if a metric has no recorded value"
    )
    return parser.parse_args(argv)


async def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
    names = args.suite or [
        name for name, suite in SUITES.items() if not (args.offline and suite.live)
    ]
    if args.offline and (live := [name for name in names if SUITES[name].live]):
        print(f"not offline: {', '.join(live)}", file=sys.stderr)
        return 2
    config = HarnessConfig()
    context = live_context(config)
    suites = {}
    for name in names:
        repeat = args.repeat if SUITES[name].live else 1
        suites[name] = await run_suite(name, context, repeat=repeat, parallel=args.parallel)

    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    problems, unrecorded = compare(suites, baseline)
    report = {
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
        "models": {
            key: value for key, value in config.model_dump(mode="json").items() if "model" in key
        },
        "regressions": problems,
        "without_baseline": unrecorded,
        "suites": suites,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    for name, suite in suites.items():
        print(f"{name}: {len(suite['cases'])} cases, {suite['errors']} broke")
        for metric, value in suite["metrics"].items():
            stored = baseline["metrics"].get(metric, {}).get("value")
            print(f"  {metric:28} {value:.3f}  baseline {'none' if stored is None else stored}")
    for problem in problems:
        print(f"REGRESSION {problem}", file=sys.stderr)
    if unrecorded:
        print(f"No baseline recorded for: {', '.join(unrecorded)}", file=sys.stderr)

    if args.record:
        broken = [name for name, suite in suites.items() if suite["errors"]]
        if broken:
            print(f"not recorded: cases broke in {', '.join(broken)}", file=sys.stderr)
            return 1
        updated = json.dumps(record(suites, baseline), indent=2)
        args.baseline.write_text(f"{updated}\n", encoding="utf-8")
        return 0
    return 1 if problems or (unrecorded and args.require_baseline) else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
