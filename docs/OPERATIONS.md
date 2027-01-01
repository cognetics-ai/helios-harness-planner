# Operating Helios

## Configuration

Keep provider credentials and database URLs in the deployment's secret store. The live suite and
the default OpenAI routes use `OPENAI_API_KEY`. Override the model names if the provider account
has access to different models. Slash-qualified IDs go through LiteLLM. Bare IDs use ADK's model
registry.

| Environment variables | What to configure |
| --- | --- |
| `HELIOS_PLANNER_MODEL`, `HELIOS_VERIFIER_MODEL`, `HELIOS_SYNTHESIZER_MODEL` | A model ID for each role. |
| `HELIOS_WORKER_MODELS` | A JSON array of model IDs in escalation order. Attempts beyond the list use the last model. |
| `HELIOS_MAX_ITERATIONS`, `HELIOS_MAX_TOOL_CALLS`, `HELIOS_MAX_IDENTICAL_CALLS` | Turn, tool call and repeated-call limits for each attempt. |
| `HELIOS_MAX_ATTEMPTS`, `HELIOS_MAX_REPLANS`, `HELIOS_MAX_REPAIRS` | Limits on worker retries, replanning and structured-output repair. |
| `HELIOS_MAX_MILESTONES`, `HELIOS_MAX_PARALLEL` | Plan size and concurrent attempts within a run. |
| `HELIOS_MAX_RUN_TOKENS`, `HELIOS_MAX_RUN_SECONDS` | Run-wide usage limits. Time is measured while the run is active. |
| `HELIOS_MILESTONE_TIMEOUT_S`, `HELIOS_TOOL_TIMEOUT_S`, `HELIOS_MODEL_TIMEOUT_S`, `HELIOS_MODEL_RETRIES` | Attempt, tool and provider timeouts and provider retries. Set tool retries on each `ToolSpec`. |
| `HELIOS_MAX_OBSERVATION_CHARS`, `HELIOS_MAX_SUMMARY_CHARS`, `HELIOS_MAX_HISTORY` | Limits for observations, summaries and retained history. Set history to `0` to disable retention. |
| `HELIOS_MAX_ATTEMPT_TOKENS`, `HELIOS_MAX_RUN_COST_USD`, `HELIOS_MODEL_PRICES` | Live token and dollar limits. A cost limit needs a price for every configured model, for example `{"openai/gpt-6-luna": {"input": 1, "output": 4}}` with your provider's real prices. |
| `HELIOS_TENANT_DAILY_TOKENS`, `HELIOS_TENANT_DAILY_COST_USD` | Limits for each tenant and UTC day. |
| `HELIOS_DB_URL`, `HELIOS_ARTIFACT_URL` | `postgresql+asyncpg://...` and `s3://BUCKET/PREFIX`, `gs://BUCKET` or `file:///PATH`. |
| `HELIOS_LEASE_TTL_S`, `HELIOS_LEASE_HEARTBEAT_S`, `HELIOS_CANCEL_POLL_S`, `HELIOS_MAX_RECOVERIES` | How fast a dead process is noticed and a cancel takes effect. |
| `HELIOS_EXECUTOR` | `queue` makes the CLI queue commands for `helios worker`. |
| `HELIOS_MAX_ARTIFACT_BYTES`, `HELIOS_ARTIFACT_RETENTION_DAYS` | Artifact size and age. |
| `HELIOS_LOG_JSON` | JSON logs on standard error. |
| `HELIOS_ENV` | `prod` by default. `dev` lets one local person approve their own requests. |
| `HELIOS_APPROVAL_TTL_S`, `HELIOS_APPROVAL_ROLES`, `HELIOS_WRITE_APPROVALS`, `HELIOS_IRREVERSIBLE_APPROVALS`, `HELIOS_FOUR_EYES` | Who may approve what, how many people it takes and how long a request stays valid. |
| `HELIOS_AUDIT_PATH` | The JSONL audit log that the CLI writes. Pass any `AuditSink` to `HarnessService`. |
| `HELIOS_INTAKE_MODEL`, `HELIOS_CRITIC_MODEL`, `HELIOS_INTAKE_ENABLED`, `HELIOS_PLAN_CRITIC_ENABLED` | The cheap calls before the work starts. Both use the cheap tier by default. |
| `HELIOS_SCOPE_DESCRIPTION` | One or two sentences on what this deployment is for. Requests outside it are turned away. |
| `HELIOS_MAX_CLARIFICATIONS` | Questions a run may ask the user. `0` turns them off. |
| `HELIOS_PLAN_CONFIRM_COST_USD`, `HELIOS_CONFIRM_HIGH_RISK_PLANS`, `HELIOS_ESTIMATED_TOKENS_PER_CALL` | When a person has to accept a plan before it starts. |
| `HELIOS_CAPABILITIES_DIR`, `HELIOS_CAPABILITY_TOP_K` | The directory with skills, profiles, MCP servers and tool notes, and how many of each the planner sees. |
| `HELIOS_MAX_VERIFIER_CHUNKS`, `HELIOS_VERIFIER_VOTES` | How thoroughly the gate reads large artifacts, and how many verdicts it takes. Each part and each vote is a model call. |
| `HELIOS_PARALLEL_POLICY` | `independent_reads_only` runs milestones with write tools alone. `always` allows overlap. |
| `HELIOS_MAX_GOAL_CHARS`, `HELIOS_GUARDRAIL_MODEL`, `HELIOS_GUARDRAIL_MODEL_ENABLED`, `HELIOS_REDACT_RESULTS` | Input and output guardrails. |

See [the configuration module](../src/helios/config.py) for defaults and bounds.

## Sessions and artifacts

For a single-machine CLI deployment, put the SQLite database on a persistent volume. The CLI
stores artifact versions in `<database>.artifacts` beside it. Preserve both paths during a restart
or restore. Resume with the same database, tool factory and session ID from the same local user.

For a shared deployment, create a Postgres database and schema for ADK sessions. Give the
application role the schema permissions ADK needs to initialize and update its session tables.
Install the `asyncpg` driver in the deployment environment and provide a connection URL with the
`postgresql+asyncpg://` scheme. Configure TLS and credentials according to the database provider.
[ADK session services](https://adk.dev/sessions/session/#databasesessionservice) and
[SQLAlchemy's asyncpg dialect](https://docs.sqlalchemy.org/en/20/dialects/postgresql.html#asyncpg)
describe the database interface.

Provision a private Cloud Storage bucket for artifact bytes. Install `google-cloud-storage` in
the deployment environment and give the workload identity access to read, write and list its
objects through Application Default Credentials. Retain referenced artifact versions for at
least as long as session records can refer to them. Keep the bucket and the session database
available to every replica. [ADK artifact services](https://adk.dev/artifacts/) describes the
storage interface and alternative backends.

`open_storage` opens the sessions, artifacts and shared tables that the configuration names. Use one
`Telemetry` and one service for each process.

```python
from collections.abc import AsyncIterator

from helios.app import build_app
from helios.config import HarnessConfig
from helios.service import Authenticator, HarnessEvent, HarnessService
from helios.storage import open_storage
from helios.tools.registry import ToolRegistry


async def run_goal(
    registry: ToolRegistry, authenticator: Authenticator, token: str, session_id: str, goal: str
) -> AsyncIterator[HarnessEvent]:
    config = HarnessConfig()
    async with open_storage(config) as storage:
        service = HarnessService(
            build_app(
                registry=registry, config=config, signals=storage.stores, quota=storage.stores
            ),
            session_service=storage.sessions,
            artifact_service=storage.artifacts,
            authenticator=authenticator,
            signals=storage.stores,
            index=storage.stores,
        )
        user = await authenticator(token)
        async for event in service.start(
            user_id=user.id, session_id=session_id, goal=goal, actor=token
        ):
            yield event
```

Pass an `Authenticator` to `HarnessService`. It turns the credential given as `actor` into a verified id,
roles and tenant. Without one, production mode refuses every approval. Never let a client set ADK's
`state_delta` directly: it carries the harness command. Check the audit log with
`helios audit-verify PATH`, and store its last hash somewhere the writer cannot change. A command
for a session that another process is driving raises `SessionBusy` and changes nothing. For side-effecting tools, use the provided idempotency key to deduplicate requests in the
downstream system. A crash between the call and its commit can cause another delivery with the
same key.

## Processes

| Command | Run it |
| --- | --- |
| `helios sweeper --tools MODULE:FACTORY` | Always, on one or more replicas. It resumes runs whose process died, within about `HELIOS_LEASE_TTL_S` plus `--interval`. |
| `helios worker --tools MODULE:FACTORY` | With `HELIOS_EXECUTOR=queue`. Add replicas for throughput; each runs one command at a time. |
| `helios cleanup --tools MODULE:FACTORY` | Daily. It deletes old artifacts, finished jobs and cancel requests. |

Workers and sweepers stop on SIGTERM. A run that is cut short is picked up once its lease expires.

If an approved call is recorded with the result `unknown`, the process died while the tool was running and
the tool is not idempotent. Check the downstream system by hand. Helios does not repeat the call.

## Skills, profiles and MCP servers

[The demo directory](../apps/helios_app/capabilities) shows the format. Treat the directory as code: its text goes into
prompts, so review changes to it. From Python, `open_capabilities(registry, directory)` returns what to pass to
`build_app(capabilities=...)`. MCP servers need `pip install 'helios-harness[mcp]'`.

```yaml
# mcp.yaml
- name: crm
  url: https://crm.example.com/mcp
  headers: {Authorization: "Bearer ${CRM_TOKEN}"}
  include_undeclared: false
  tools:
    find_customer: {effect: read}
    update_customer: {effect: write, idempotent: true, description: Replace one field of a customer record.}
```

Each process that runs tools opens its own connections: the worker, the sweeper, and the CLI when it runs inline. Tools
that `tools` does not name need two approvals in production, or are left out with `include_undeclared: false`.

## Waiting for people

A run can wait for three things. None of them holds a lease, a worker or model budget.

| Status | Shown by | Answer with |
| --- | --- | --- |
| `paused` | `approval_required` | `helios approve ID` or `helios deny ID` |
| `awaiting_input` | `input_required` | `helios answer TEXT [--question ID]`, by the person who started the run |
| `awaiting_plan_approval` | `plan_approval_required` | `helios approve-plan ID` or `helios deny-plan ID` |

`helios status` lists the open ids. A request for approval expires after `HELIOS_APPROVAL_TTL_S`, and
`helios resume` renews it. Questions do not expire.

## Monitoring

Install an OpenTelemetry SDK in the process, or pass providers to `Telemetry` and that to `build_app`.
Without an SDK nothing is emitted. Export operational metadata and usage. Keep goals, summaries, arguments and
observations out of telemetry and logs, including in any separate ADK instrumentation.

| Signal | What to alert on |
| --- | --- |
| Replans per completed run | Compare `helios.replans` with `helios.runs` over the same window. A sustained increase warrants checking worker failures and plan quality. |
| Attempt budget exhaustion | Track `helios.attempts` with `outcome=budget_exhausted` as a share of all attempts. Inspect milestone scope and repeated calls when it rises. |
| Gate rejection rate | Track the share of `helios.gate` spans with `helios.outcome=failed`. Watch `error` separately for verifier or artifact service failures. |
| Tokens per successful run | Use `helios.tokens` on successful `helios.run` spans. Check the `helios.tokens` counter by role to locate growth. |
| Approval wait | `helios.approval.wait` is the time from request to decision. Alert on old pending actions as well, which have no decision yet. |
| Intake and plan reviews | `helios.intake` by tier, with `error` when it failed, and `helios.plan.reviews` by result. A critic that fails most plans points at the planner or at the critic's model. |
| Cost | `helios.cost` by role and model, and `helios.run.cost` for successful runs. |
| Model latency | `helios.model.duration` by role and model. |
| Gate quality | `helios.gate.criteria` by kind and result, and `helios.gate.disputes` when votes differ. Many disputes mean that criteria are vague. |
| Recoveries and faults | Alert on any `helios.harness_faults`. A rise in `helios.recoveries` means processes are dying. |
| Terminal failures and tool denials | Track `helios.runs` with `status=failed` and increases in `helios.denials`. Use outcome metadata to distinguish budget pressure from approval policy. |

Keep run and milestone IDs in traces. Use role, status and outcome for metric dimensions.

## Failure response

| Failure | What Helios does | Operator action |
| --- | --- | --- |
| Tool timeout or HTTP 5xx | Uses the configured tool retries, then returns an error observation. | Check downstream health and latency. Tune the affected tool's timeout and retries if its behavior permits. |
| Bad tool arguments | Returns an error observation without retrying the same call. | Inspect the function signature and argument descriptions. Correct the tool documentation or input before trying again. |
| Repeated worker call | Denies further identical calls at `HELIOS_MAX_IDENTICAL_CALLS`. | Check whether the tool response gives the worker enough information to proceed. |
| Attempt budget exhausted | Fails that milestone and can replan within `HELIOS_MAX_REPLANS`. | Split the milestone or reduce the tool work it needs. |
| Worker reports blocked | Fails that milestone and replans with the stated reason. | Restore the missing input, dependency or capability. |
| Worker ends without finishing or hangs | Retries within `HELIOS_MAX_ATTEMPTS`, using the next configured worker model where available. | Check provider and tool latency and confirm the worker can finish within its attempt timeout. |
| Gate rejects output | Passes gate feedback to a retry, then replans if attempts run out. | Inspect the criterion, evidence and artifact. Correct the plan or worker output and rerun. |
| Invalid plan or verdict | Requests a correction containing the validation error, within `HELIOS_MAX_REPAIRS`. | Check the model's structured-output support and the plan or verdict error. |
| Provider outage | LiteLLM retries within `HELIOS_MODEL_RETRIES`, then the attempt errors or the run fails. | Check provider health, credentials and quota. Retry after recovery or configure an available model. |
| Process crash | The sweeper resumes from persisted state. Interrupted attempts count toward `HELIOS_MAX_ATTEMPTS`. | Keep the sweeper running. To take over sooner, use `helios resume --force` once you know the process is dead. |
| Two session writers | Raises `SessionBusy`. | Wait for the live run, cancel it, or retry later. |
| Run token or time limit | Fails the run and reports which budget was exhausted. | Reduce the scope of the work or set a budget appropriate for a new run. |

## Live evaluation

Run this command with an `OPENAI_API_KEY` supplied through the local environment and models
available to that account.

```bash
python -m pytest tests/live -m live -rs -s
```

[`evals/`](../evals/README.md) measures quality and resistance to attacks, and compares it with a baseline:

```bash
python -m evals.run --repeat 3
```

The `Evals` workflow runs it every night when the `OPENAI_API_KEY` secret is set. Record a baseline with `--record` before
the first release and again whenever you change a model. Until then the live metrics have nothing to be compared with.

Load tests need a Postgres user that may create databases:

```bash
HELIOS_TEST_POSTGRES_URL=postgresql+asyncpg://USER:PASSWORD@HOST/DB python -m pytest -m load tests/load
```

`HELIOS_LOAD_RUNS` and `HELIOS_LOAD_SECONDS` make them larger and longer.

Record the model IDs, ADK version, pass rate, token count, replans and attempt and run budget
exhaustions in the pull request. CI runs the offline suite on Python 3.11 and 3.13 with both ADK
2.10.0 and the newest supported ADK release. It enforces 90% line coverage.
