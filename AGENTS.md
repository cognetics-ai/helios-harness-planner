# AGENTS.md

Helios is a hybrid Plan-and-Execute + ReAct agent harness on Google ADK 2.x, built one task at a time.

## Where things are

- `SPEC.md`: what to build and why. The source of truth.
- `TASKS.md`: build order, allowed files and required tests. Read-only for you.
- `prompts/T01.md` to `T24.md`: your instructions for one task.
- `tests/contract/`: verified ADK behaviour, and working examples of the API. Read-only for you.
- `src/helios/`: the library. `apps/helios_app/`: demo wiring.

## Working rules

1. Do one task per session. Read its prompt, then only the spec sections it names.
2. Write the required tests first and watch them fail. Then implement.
3. Change only the files the task lists. Need another? Stop and say why.
4. Finish when `python scripts/gate.py TASK_ID` exits 0. Never commit, tick `TASKS.md` or start the next task.
5. If the spec looks wrong, stop and explain. Never weaken, skip or delete a test to get past the gate.

## Commands

```bash
python -m pytest                    # everything offline; no API key needed
python -m pytest tests/unit/test_x.py -k name
ruff format src tests scripts apps && ruff check --fix src tests scripts apps
python -m mypy
python scripts/gate.py T05          # the definition of done for a task
```

## ADK 2.x: do not trust memory of 1.x

- Check `SPEC.md` section 5.2 and the contract tests, or read the installed source in
  `python -c "import google.adk, os; print(os.path.dirname(google.adk.__file__))"`.
- State persists only through an `Event` with `EventActions(state_delta=...)`. Never assign to `ctx.session.state`.
- Pass `instruction` as a callable. String instructions treat `{braces}` as state keys.
- Never run a worker, planner or verifier with the parent `InvocationContext`. Use `runtime.run_isolated`.
- Do not use `LoopAgent`, `SequentialAgent`, `ParallelAgent` or `LlmAgent(mode="task")`.

## Code

- Python 3.11+, full type hints, `mypy --strict`. Async for all I/O.
- No `assert` for runtime checks in `src`. Catch `Exception`, never `BaseException`; let `CancelledError` through.
- Imports follow the order in `SPEC.md` section 3. No model names outside `config.py`.
- Default tests use no network, key or real sleep. Use `ScriptedLlm`.
- No new dependency without asking.
