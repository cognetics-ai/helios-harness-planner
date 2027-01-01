# helios-harness-planner

A spec-driven build kit for a production-grade agent harness on **Google ADK 2.10+**. You feed it to Codex
or Claude Code one task at a time, and a script decides when each task is done.

The harness combines a **Planner** (outer loop, a DAG of milestones), a **ReAct worker** (inner loop, one
milestone, hard budgets) and a **State Gate** (checks results before the plan advances).

**The harness is implemented in `src/helios`.** `SPEC.md` is its contract, and
[`docs/PRODUCTION_PLAN.md`](docs/PRODUCTION_PLAN.md) records the production hardening built on top of it.
The build kit that produced it (`TASKS.md`, `prompts/`, `scripts/`) is kept so that you can rerun or extend it.

| File | Purpose |
|---|---|
| [`SPEC.md`](SPEC.md) | Step 1. The master specification |
| [`TASKS.md`](TASKS.md) | Step 2. 24 tasks, each with 1 to 3 files, dependencies and required tests |
| [`prompts/`](prompts/) | Step 3. One test-first prompt per task |
| [`AGENTS.md`](AGENTS.md), `CLAUDE.md` | Rules the agent loads automatically |
| [`scripts/gate.py`](scripts/gate.py) | Pass or fail for a task: scope, required tests, full suite, ruff, mypy |
| [`scripts/run_pipeline.sh`](scripts/run_pipeline.sh) | Optional: runs every task unattended |
| [`tests/contract/`](tests/contract/) | 21 passing tests that pin down how ADK really behaves |
| [`apps/helios_app/`](apps/helios_app/) | Demo tools and the ADK entry point |

## Set up once

You need Git, Python 3.11+ and either Codex or Claude Code. On Windows, use WSL.

```bash
git clone https://github.com/cognetics-ai/helios-harness-planner
cd helios-harness-planner
git switch -c build/helios
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m pytest          # expect: 21 passed
```

Install before you start the agent, because Codex's sandbox has no network by default. Start the agent
from the same terminal so that it uses this environment. The build needs no model API key.

## Build with Codex

### Option A: one task at a time (recommended, at least through T04)

1. Run `python scripts/gate.py --next` to see which task is next.
2. Start a **new** session with `codex`, and choose workspace-write access if asked. Then paste:

   ```text
   Read prompts/T01.md and carry it out exactly. Stop when its gate passes.
   ```

3. When it stops, check it yourself. This also ticks the task in `TASKS.md`:

   ```bash
   python scripts/gate.py T01 --mark-done
   ```

4. If it fails, paste the output back into the same session. If it passes, read the diff, then commit:

   ```bash
   git add -A && git commit -m "T01: Configuration"
   ```

5. Close the session and repeat from step 1. A new session per task keeps the context small, which is the
   same idea the harness itself uses.

In the Codex app or IDE extension, open the folder and paste the same prompt into a new chat for each task.

### Option B: unattended

```bash
scripts/run_pipeline.sh codex 1     # one task
scripts/run_pipeline.sh codex       # all remaining tasks
```

Each task gets a fresh `codex exec --sandbox workspace-write` session. If the gate fails, the output goes
to a new try, three at most. Each pass is committed. The script stops at the first task it cannot finish.

## Build with Claude Code

The same steps, with `claude` in place of `codex`. Unattended: `scripts/run_pipeline.sh claude`.

## Where to review closely

The gate proves that the named tests pass. It cannot prove that they are good tests. Read these diffs:

- **T04** state machine: every later task trusts it.
- **T11** governed tools: the approval and taint rules.
- **T17 to T19** orchestrator: isolation, budgets, crash recovery.
- **T23** invariants: if this finds a bug, fix it as its own change.

A second opinion helps here: use `/review` in Codex, or ask the other agent to review the diff against `SPEC.md`.

If an agent says the spec is wrong, take it seriously. Fix `SPEC.md`, commit, and rerun the task.

## Run the finished harness (after T22)

```bash
export OPENAI_API_KEY=...
python -m helios.cli run "What is ReAct, and what is (17 + 4) * 3?" --tools apps.helios_app.tools:demo_registry
adk web apps              # browser UI; approve actions by typing /approve <id>
```

To use your own tools, write async functions, declare each one's effect in a `ToolRegistry`, and pass that
to `build_app`. `apps/helios_app/tools.py` shows all the parts.

## Models

Defaults are GPT-6.2 Sol for planning and checking, and GPT-6 Luna for workers, with Sol on a worker's second
attempt. Change them with environment variables; see [`.env.example`](.env.example). Any LiteLLM model name works.
`gpt-4o-mini` is not a default because OpenAI shuts it down on 14 January 2027. See `SPEC.md` section 13.
