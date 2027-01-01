# Production hardening: review and implementation plan

This plan turns the preliminary review ("planner critique") into shipped work. It records what the code
review confirmed, where a recommendation was adjusted and why, which gaps the review had missed, and the
phases that deliver it. `SPEC.md` stays the contract. This file explains the reasoning.

## 1. Verdict

The core is sound and stays as it is: the State Gate, per-agent isolation, approvals on exact arguments,
taint, budgets enforced in code, and commit-before-act recovery. The weaknesses are around that core:

- **Front end.** Every goal paid for a full planner call, nothing could ask a question, and the planner
  chose tools from one-line descriptions.
- **Authority.** Anyone could approve anything, for ever, including their own request.
- **Operations.** No lease, no live budget, no cancel while a worker runs, no audit trail.

## 2. Findings the preliminary review did not list

Found by reading the code against `SPEC.md`. Each one has a regression test.

| ID | Finding | Effect | Phase |
|---|---|---|---|
| G1 | **Taint was lost on retry and approval.** A new attempt took taint only from its ancestors. An attempt that read the web, was rejected or paused, and ran again started clean with the same feedback and results in its brief. | A prompt injection could reach an unapproved WRITE on attempt 2 | 1 |
| G2 | **Taint was lost through the planner.** A replan reads tainted summaries and failure text, but its milestones started clean. | As G1, by way of a replan | 1 |
| G3 | **An approved call could run twice at once.** The commit is a compare-and-swap, but a second `/approve` could load the session while the tool was still running. | Duplicate side effects when the downstream ignores the key | 2 |
| G4 | **A timeout during an approved call left no record** that the call had been made. | Audit gap on a side effect | 1 |
| G5 | **A decided action could be requested again**, giving an endless approval prompt. | Approval fatigue | 1 |
| G6 | **`</untrusted>` inside tool output closed the wrapper.** | The label could be escaped | 1 |
| G7 | **`pattern` in a model-written JSON Schema** runs a model-written regex on model-written text. Section 8.3 bans regex criteria for this reason, but schemas let them back in. | Event loop hangs | 5 |
| G8 | **A tool result that is not JSON raised after the tool had run.** | A completed WRITE was reported as a crash and retried | 1 |
| G9 | **Two of the four control tool names were not reserved.** | A name clash surfaced in production as a retryable worker error | 0 |
| G10 | **Telemetry ignored the global OpenTelemetry SDK**, and `build_app` could not inject one. | No metrics in any standard deployment | 0 |
| G11 | **Provider exceptions arrive as ADK error events**, so type information was lost. | A bug in an adapter looked like an outage and was retried | 0 |
| G12 | **New required `Wire` fields break saved sessions.** | Paused runs could not be resumed after an upgrade | 4 |
| G13 | **A remote image in a reply can carry data out** when the user's client renders it. | Exfiltration without any tool call | 1 |
| G14 | **The verifier never saw calls that ran after approval.** The harness runs them, so they were missing from the next attempt's ledger, and the verifier is told to reject claims that the ledger does not support. | A truthful "message sent" could fail the gate and cause a replan | 5 |
| G15 | **Parallel milestones could both write**, or read what another was changing. | Lost updates that no gate could see | 4 |
| G16 | **A schema could hang the process without a regex**, through references that expand into each other or `uniqueItems` on a large array. | As G7 | 5 |
| G17 | **Replicas that start together on an empty database collided** while ADK created its tables. Found by the load test. | Crashed runs on a first rollout | 6 |
| G18 | **Cancelling a queue worker between two jobs was swallowed**, a defect in this work's own phase 2. | The worker did not stop on SIGTERM, and the test suite could hang | 2 |

## 3. Recommendations: accepted, adjusted, declined

Everything not listed here was accepted as written.

| Recommendation | Decision | Reason |
|---|---|---|
| Re-read the update marker before side effects | **Adjusted** | Every commit already compares and swaps ADK's revision marker, which is stronger than a read. The real window is the time the tool spends running (G3). A lease and a committed claim close it. |
| Lease fields inside `RunState` | **Adjusted** | They live under their own key, `harness:lease`. A heartbeat then writes about 200 bytes instead of the whole run. |
| Retries off for non-idempotent WRITE | **Adjusted** | The registry already refuses a local non-idempotent WRITE, which is stricter, and that stays. The rule applies to MCP tools, which cannot promise idempotency. Those always need approval and are never repeated automatically. |
| Redact email in worker summaries | **Adjusted** | Email is redacted in logs, errors, telemetry and audit. In summaries it is opt-in, because "find Alice's address" must still work. Credentials, cards and accounts are always redacted there. |
| Profile instruction replaces the worker instruction | **Adjusted** | It is added to the harness contract. Replacing it would drop the exit rules and the injection warning. |
| `decisions.jsonl` artifact | **Adjusted** | Decisions are stored in run state, in the same commit as the pass. A second copy could disagree with the first. |
| `Resolve actor` at the service | **Adjusted** | Also applied to `start`. Otherwise a requester known by two names could approve their own action. |
| A2A adapter | **Deferred** | No phase asks for it. A remote agent can be wrapped as a `ToolSpec` today. |
| Two approvers for IRREVERSIBLE | **Accepted** | Applies unless `HELIOS_ENV=dev`. Development needs one approver and allows self-approval. |
| Artifact chunks judged one by one | **Adjusted** | A part cannot be judged alone: what it lacks may be in the next one. Each part yields exact quotes, checked in code, and one call judges them together. |
| Red-team suite on live models | **Extended** | The same attacks also run offline with models that obey the attacker, so that the guarantee does not rest on a model's good behaviour. |
| Stored baseline | **Adjusted** | Offline metrics are recorded. Live ones stay `null` until someone runs them with a key. |
| One pull request per phase | **Adjusted** | One commit per phase on one branch, in order, each green on its own. They can be split into stacked pull requests. |

## 4. Design principles

1. **Fail closed.** No authenticator means no approvals. An audit sink that cannot write stops the action.
2. **Simplest path that works.** Direct answer, then one worker, then a plan.
3. **Advice may fail open, control may not.** If intake or the plan critic breaks, the run takes the full
   path. If a guardrail, the gate or the policy breaks, the run stops.
4. **Old sessions load.** Every new stored field has a default.
5. **No new required dependency.** Postgres and MCP are optional extras. S3 uses `boto3`, which LiteLLM
   already installs.

## 5. Phases

| Phase | Delivers | Main modules |
|---|---|---|
| 0 Housekeeping | Fault families, README | `errors.py` |
| 1 Security and audit | Approval policy, expiry, version pinning, four eyes, redaction, egress, guardrails, hash-chained audit, sticky taint | `approvals.py`, `redaction.py`, `guardrails.py`, `audit.py` |
| 2 Durability and cost | Live budget, price and quota, lease, claim, sweeper, cancel signal, queue, Postgres and object storage, JSON logs, span nesting | `budget.py`, `stores.py`, `sqlstores.py`, `storage.py`, `sweeper.py`, `executor.py`, `logging.py` |
| 3 Front end | Intake router, questions to the user, plan critic, estimate, plan approval | `intake.py`, `plan_review.py`, `steps.py` (model-calling steps, moved out of `orchestrator.py`) |
| 4 Capabilities | Rich tool metadata, skills, profiles, retrieval, decision log, parallel policy, MCP | `capabilities/` |
| 5 Gate quality | Provenance, chunked verification, schema limits, voting | `gate.py`, `schemas.py` |
| 6 Evaluation | Golden sets, red-team suite, regression gate, Postgres load tests | `evals/`, `tests/load/` |

## 6. Definition of done for each phase

1. `SPEC.md` describes the new contract and the tests cover it.
2. The offline suite passes on Python 3.13 with the newest ADK and on Python 3.11 with ADK 2.10.0.
3. `ruff` and `mypy --strict` are clean, and coverage stays at or above 90%.
4. `tests/contract/test_adk_contract.py` is unchanged and green.

## 7. What is not verified

- **Live models.** No key was available. The live suites and the nightly workflow have never run against a provider,
  and their baseline is empty. Prompts were only exercised with scripted models.
- **Real S3 and GCS.** Tested with a fake client.
- **Remote MCP servers over HTTP.** Tested with a real server over stdio.
- **Long soaks.** The load tests ran for under a minute on one host, with Postgres 16.
