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

| `HELIOS_ENV` | `prod` by default. `dev` lets one local person approve their own requests. |
| `HELIOS_APPROVAL_TTL_S`, `HELIOS_APPROVAL_ROLES`, `HELIOS_WRITE_APPROVALS`, `HELIOS_IRREVERSIBLE_APPROVALS`, `HELIOS_FOUR_EYES` | Who may approve what, how many people it takes and how long a request stays valid. |
| `HELIOS_AUDIT_PATH` | The JSONL audit log that the CLI writes. Pass any `AuditSink` to `HarnessService`. |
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

Wire both services into the application's `HarnessService`. In this example `DATABASE_URL` and
`ARTIFACT_BUCKET` are read by the host application.

```python
import os

from google.adk.artifacts.gcs_artifact_service import GcsArtifactService
from google.adk.sessions import DatabaseSessionService

from helios.app import build_app
from helios.service import HarnessService
from helios.tools.registry import ToolRegistry


async def run_goal(registry: ToolRegistry, user_id: str, session_id: str, goal: str) -> None:
    artifacts = GcsArtifactService(bucket_name=os.environ["ARTIFACT_BUCKET"])
    async with DatabaseSessionService(db_url=os.environ["DATABASE_URL"]) as sessions:
        service = HarnessService(
            build_app(registry=registry), session_service=sessions, artifact_service=artifacts
        )
        async for event in service.start(user_id=user_id, session_id=session_id, goal=goal):
            print(event.type)
```

Pass an `Authenticator` to `HarnessService`. It turns the credential given as `actor` into a verified id,
roles and tenant. Without one, production mode refuses every approval. Never let a client set ADK's
`state_delta` directly: it carries the harness command. Check the audit log with
`helios audit-verify PATH`, and store its last hash somewhere the writer cannot change. Serialize commands per
session. For side-effecting tools, use the provided idempotency key to deduplicate requests in the
downstream system. A crash between the call and its commit can cause another delivery with the
same key.

## Monitoring

Pass configured OpenTelemetry SDK tracer and meter providers to `Telemetry` and assign it to
the app's orchestrator at startup. Helios emits no telemetry through this class with the default
no-op providers. Export operational metadata and usage. Keep goals, summaries, arguments and
observations out of telemetry and logs, including in any separate ADK instrumentation.

| Signal | What to alert on |
| --- | --- |
| Replans per completed run | Compare `helios.replans` with `helios.runs` over the same window. A sustained increase warrants checking worker failures and plan quality. |
| Attempt budget exhaustion | Track `helios.attempts` with `outcome=budget_exhausted` as a share of all attempts. Inspect milestone scope and repeated calls when it rises. |
| Gate rejection rate | Track the share of `helios.gate` spans with `helios.outcome=failed`. Watch `error` separately for verifier or artifact service failures. |
| Tokens per successful run | Use `helios.tokens` on successful `helios.run` spans. Check the `helios.tokens` counter by role to locate growth. |
| Approval wait | Measure elapsed wall time in the host from `approval_required` until the last pending decision. Alert on aged pending actions. `helios.run.duration` measures active run time. |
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
| Process crash | Resumes from persisted state. Interrupted attempts count toward `HELIOS_MAX_ATTEMPTS`. | Resume the same session with its original artifact storage. If an approved call was interrupted before commit, review the pending action before resubmitting that decision. |
| Two session writers | Reports a stale write as `SessionBusy`. | Stop the competing writer, refresh state and submit a command appropriate for the current status. |
| Run token or time limit | Fails the run and reports which budget was exhausted. | Reduce the scope of the work or set a budget appropriate for a new run. |

## Live evaluation

Run this command with an `OPENAI_API_KEY` supplied through the local environment and models
available to that account.

```bash
python -m pytest tests/live -m live -rs -s
```

Record the model IDs, ADK version, pass rate, token count, replans and attempt and run budget
exhaustions in the pull request. CI runs the offline suite on Python 3.11 and 3.13 with both ADK
2.10.0 and the newest supported ADK release. It enforces 90% line coverage.
