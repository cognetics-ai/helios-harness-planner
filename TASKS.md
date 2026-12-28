# TASKS.md: build order

Each task is one agent session and one commit. Start a task only when everything it depends on is ticked.
`scripts/gate.py` reads this file: it checks that only the listed files changed, that each required test
exists and passes, and that the whole suite, ruff and mypy are clean. It ticks the box; people and agents do not.

`tests/contract`, `tests/support/scripted_llm.py`, `pyproject.toml` and the empty packages are supplied.

```text
T01 -> T02 -> T03 ---------------> T08 --> T13 --+
 |      |---> T04 ----------------------------+  |
 |      |---> T05 --+--> T11 --+--> T14 ------+--+--> T17 -> T18 -> T19 -> T20 --+
 |      |---> T09 --+          |              |                      |           +-> T23 -> T24
 |      +---> T10 --+--> T12 --+    T15, T16 -+                      +--> T21 -> T22
 +---> T06, T07
```

The diagram is a guide. The **Depends on** lines are exact.

## Progress

- [ ] T01 Configuration
- [ ] T02 Data contracts
- [ ] T03 Plan validation and DAG queries
- [ ] T04 State machine
- [ ] T05 Artifact store
- [ ] T06 Model router
- [ ] T07 Isolated runtime
- [ ] T08 Structured calls with repair
- [ ] T09 Tool registry and execution
- [ ] T10 Attempt guard
- [ ] T11 Governed tools
- [ ] T12 Control tools
- [ ] T13 Planner
- [ ] T14 ReAct worker
- [ ] T15 State Gate
- [ ] T16 Synthesizer
- [ ] T17 Orchestrator: success path
- [ ] T18 Orchestrator: failure path
- [ ] T19 Orchestrator: commands, approval and recovery
- [ ] T20 Telemetry
- [ ] T21 Service API
- [ ] T22 App and CLI
- [ ] T23 Scenario and invariant suite
- [ ] T24 Live evaluation and CI


## T01: Configuration

Create the frozen `HarnessConfig` that holds every limit and model name.

- **Depends on:** nothing
- **Files:** `src/helios/config.py`, `tests/unit/test_config.py`
- **Spec:** section 4
- **Required tests:**
  - `test_defaults_match_spec`: every default equals the table in section 4
  - `test_environment_overrides`: `HELIOS_MAX_ITERATIONS=7` is read; a JSON list works for `HELIOS_WORKER_MODELS`
  - `test_bounds_are_enforced`: parametrised: out-of-range values and an empty `worker_models` raise
  - `test_config_is_frozen`: assignment raises
- **Prompt:** [`prompts/T01.md`](prompts/T01.md)

## T02: Data contracts

Define every `Wire` and `Record` model and enum.

- **Depends on:** T01
- **Files:** `src/helios/contracts.py`, `tests/unit/test_contracts.py`
- **Spec:** section 6
- **Required tests:**
  - `test_wire_schemas_have_no_defaults_or_constraints`: walk the JSON Schema of `PlanDraft` and `VerifierReport`, `$defs` included: every property is required, `additionalProperties` is false, and no `default`, `minLength`, `maxLength`, `pattern`, `minItems`, `maxItems`, `minimum` or `maximum` appears
  - `test_extra_fields_are_rejected`: for one `Wire` and one `Record` model
  - `test_run_state_round_trips_through_json`: a populated `RunState` survives `model_dump(mode='json')`, `json.dumps`, then `model_validate`
  - `test_mutable_defaults_are_not_shared`: two instances do not share lists or dicts
- **Prompt:** [`prompts/T02.md`](prompts/T02.md)

## T03: Plan validation and DAG queries

Reject every malformed plan before it can run, and answer which milestones are ready.

- **Depends on:** T02
- **Files:** `src/helios/planning.py`, `tests/unit/test_planning.py`
- **Spec:** section 8.3
- **Required tests:**
  - `test_valid_plan_passes`: a diamond-shaped DAG is accepted
  - `test_each_rule_is_enforced`: parametrised: at least one bad plan for each of the eight rules, asserting on the message
  - `test_all_errors_are_reported_together`: a plan with three faults raises once with three errors
  - `test_cycle_is_detected`: two-node and three-node cycles
  - `test_replan_may_depend_on_passed_but_not_reuse_ids`: `passed` ids work as dependencies; `passed` and `retired` ids cannot be redefined
  - `test_ready_respects_dependencies_and_order`: only PENDING with every dependency PASSED, in plan order
  - `test_ancestors_are_transitive`: includes grandparents once, and excludes siblings
- **Prompt:** [`prompts/T03.md`](prompts/T03.md)

## T04: State machine

Implement the pure transition functions.

- **Depends on:** T02
- **Files:** `src/helios/transitions.py`, `tests/unit/test_transitions.py`
- **Spec:** section 7
- **Required tests:**
  - `test_apply_result_table`: parametrised over every row of section 7.3
  - `test_settle_table`: parametrised over the four `settle` rows of section 7.2, including approval taking priority over failure
  - `test_settle_raises_on_deadlock_or_running`: both cases raise `IllegalTransition`
  - `test_apply_plan_keeps_passed_and_retires_the_rest`: ids move to `retired_ids` and `replan_reason` clears
  - `test_direct_answer_succeeds_immediately`: no milestones, `final_answer` set
  - `test_decide_records_approval_and_resumes_when_none_pending`: two pending actions: PAUSED after the first decision, EXECUTING after the second
  - `test_recover_counts_the_lost_attempt`: PENDING when attempts remain, otherwise FAILED
  - `test_inputs_are_never_mutated`: dump before and after each function
  - `test_illegal_transitions_raise`: parametrised over at least four wrong-status calls
- **Prompt:** [`prompts/T04.md`](prompts/T04.md)

## T05: Artifact store

Store and load text artifacts in the parent session by reference.

- **Depends on:** T02
- **Files:** `src/helios/artifacts.py`, `tests/unit/test_artifacts.py`
- **Spec:** section 14
- **Required tests:**
  - `test_round_trip_and_key_format`: the key is `<run>.<milestone>.a<attempt>.<name>`
  - `test_get_returns_the_referenced_version`: write twice; the first ref still returns the first text
  - `test_checksum_mismatch_raises`: a tampered ref raises
  - `test_missing_artifact_raises`: a clear `FileNotFoundError`
  - `test_unicode_size_is_bytes`: `size` counts UTF-8 bytes
- **Prompt:** [`prompts/T05.md`](prompts/T05.md)

## T06: Model router

Map a role and an attempt number to a model.

- **Depends on:** T01
- **Files:** `src/helios/models.py`, `tests/unit/test_models.py`
- **Spec:** section 13
- **Required tests:**
  - `test_roles_use_their_configured_model`: planner, verifier and synthesizer
  - `test_worker_escalates_by_attempt_and_then_repeats`: attempts 1, 2 and 3 with two configured models
  - `test_litellm_gets_timeout_and_retries`: use a fake `llm_client` as contract test C19 does
  - `test_bare_name_uses_the_adk_registry`: a Gemini name does not build a `LiteLlm`
  - `test_no_model_names_outside_config`: scan `src/helios`: only `config.py` contains `gpt-`, `claude-` or `gemini-`
- **Prompt:** [`prompts/T06.md`](prompts/T06.md)

## T07: Isolated runtime

Run one `LlmAgent` in a throwaway session and return text, tokens and error.

- **Depends on:** T01
- **Files:** `src/helios/runtime.py`, `tests/unit/test_runtime.py`
- **Spec:** section 14
- **Required tests:**
  - `test_returns_final_text_and_tokens`: tokens are summed over turns
  - `test_errors_are_returned_not_raised`: a model exception and an exceeded `max_llm_calls` both land in `error`
  - `test_cancellation_propagates`: cancelling the task raises `CancelledError`
  - `test_two_runs_share_nothing`: the second agent's requests do not contain the first's text
  - `test_only_runtime_builds_a_nested_runner`: scan `src/helios`: `Runner(` appears only in `runtime.py` and `service.py`
- **Prompt:** [`prompts/T07.md`](prompts/T07.md)

## T08: Structured calls with repair

Get a validated object from a model, with a bounded number of corrections.

- **Depends on:** T03, T07
- **Files:** `src/helios/rendering.py`, `src/helios/structured.py`, `tests/unit/test_structured.py`
- **Spec:** section 8.2
- **Required tests:**
  - `test_valid_reply_returns_value_and_tokens`: one model call
  - `test_schema_error_is_repaired`: bad JSON, then good; the second request contains the error and not the bad reply
  - `test_check_error_is_repaired`: a `PlanInvalid` from `check` triggers a repair
  - `test_gives_up_after_max_repairs`: raises `RoleFailed` with the total tokens after `max_repairs + 1` calls
  - `test_instruction_braces_are_literal`: an instruction containing `{x}` does not fail
  - `test_agent_has_no_tools`: the request declares none (INV-1)
  - `test_block_renders_strings_and_json`: `block('a', 'x')` and `block('a', {'b': 1})`
- **Prompt:** [`prompts/T08.md`](prompts/T08.md)

## T09: Tool registry and execution

Register tools with declared effects and run them safely.

- **Depends on:** T02
- **Files:** `src/helios/tools/registry.py`, `src/helios/tools/execution.py`, `tests/unit/test_tools.py`
- **Spec:** section 9.2
- **Required tests:**
  - `test_registry_rejects_bad_tools`: parametrised: reserved name, duplicate, no docstring, sync function, side effect without `idempotent`
  - `test_catalog_lists_effect_and_first_line`: used in the planner's prompt
  - `test_action_id_is_stable_and_argument_sensitive`: key order does not matter; any value does
  - `test_execute_returns_errors_as_data`: an exception and a timeout
  - `test_execute_retries_transient_errors_only`: `ConnectionError` retried, `ValueError` not
  - `test_idempotency_key_is_stable_across_retries_and_isolated`: the same key on each try; two concurrent calls each see their own
- **Prompt:** [`prompts/T09.md`](prompts/T09.md)

## T10: Attempt guard

Enforce the per-attempt budgets in code.

- **Depends on:** T01, T02
- **Files:** `src/helios/guard.py`, `tests/unit/test_guard.py`
- **Spec:** section 9.1
- **Required tests:**
  - `test_closing_turn_declares_only_exit_tools`: run a real `LlmAgent` with `ScriptedLlm`: request `max_iterations + 1` declares only the two exits and includes the notice
  - `test_loop_stops_after_the_closing_turn`: the model is called exactly `max_iterations + 1` times and the outcome is `BUDGET_EXHAUSTED`
  - `test_parallel_calls_count_individually`: nine calls in one turn: five admitted, four denied
  - `test_identical_calls_are_denied_after_the_limit`: different arguments are not
  - `test_first_outcome_wins`: a later `finish` is ignored
  - `test_after_model_counts_calls_in_turn`: and ignores partial responses
- **Prompt:** [`prompts/T10.md`](prompts/T10.md)

## T11: Governed tools

Wrap each domain tool in the full policy.

- **Depends on:** T05, T09, T10
- **Files:** `src/helios/tools/governed.py`, `tests/unit/test_governed.py`
- **Spec:** sections 9.2, 15
- **Required tests:**
  - `test_happy_path_labels_untrusted_data`: status, untrusted and data
  - `test_irreversible_tool_never_runs_without_approval`: the function is not called and the outcome holds the exact arguments (INV-7)
  - `test_write_needs_approval_only_when_tainted`: a clean write runs; a write after an untrusted read does not
  - `test_large_result_spills_to_an_artifact`: the reply is cut, the full text is stored and readable by ref
  - `test_denied_calls_do_not_run`: after the budget is used
  - `test_ledger_records_every_call_without_content`: hashes only; no argument or result text in the dump
  - `test_declaration_matches_the_function`: name and parameters come from the wrapped `FunctionTool`
- **Prompt:** [`prompts/T11.md`](prompts/T11.md)

## T12: Control tools

Give the worker its two exits and its artifact access.

- **Depends on:** T05, T10
- **Files:** `src/helios/tools/control.py`, `tests/unit/test_control.py`
- **Spec:** section 9.3
- **Required tests:**
  - `test_finish_accepts_and_ends_the_loop`: through a real `LlmAgent`: no further model call
  - `test_finish_rejections`: parametrised: blank summary, long summary, unwritten artifact, missing expected artifact, called beside another tool
  - `test_rejected_finish_can_be_corrected`: the loop continues and the second try is accepted
  - `test_report_blocked_ends_the_loop`: outcome `BLOCKED` with the reason
  - `test_write_only_expected_names`: any other name is an error
  - `test_read_pages_inputs_and_spilled_results`: offset and total length; an unknown name is an error
  - `test_artifact_tools_denied_when_attempt_is_over`: on the closing turn as well
- **Prompt:** [`prompts/T12.md`](prompts/T12.md)

## T13: Planner

Turn a goal, or a failure, into a validated plan.

- **Depends on:** T03, T06, T08, T09
- **Files:** `src/helios/planner.py`, `tests/unit/test_planner.py`
- **Spec:** section 8
- **Required tests:**
  - `test_first_plan_input`: the request has goal, tools, limits and history, and no failure block
  - `test_replan_input`: it has completed summaries, the failure reason and used ids
  - `test_invalid_plan_is_repaired`: an unknown dependency is named in the second request
  - `test_replan_cannot_reuse_ids`: a reused id is rejected and repaired
  - `test_planner_has_no_tools`: INV-1
- **Prompt:** [`prompts/T13.md`](prompts/T13.md)

## T14: ReAct worker

Run one milestone attempt from brief to `WorkerOutcome`.

- **Depends on:** T03, T06, T07, T11, T12
- **Files:** `src/helios/worker.py`, `tests/unit/test_worker.py`
- **Spec:** section 9
- **Required tests:**
  - `test_finishes_with_summary_artifacts_and_usage`: status, refs, turns, tokens and ledger
  - `test_brief_contains_ancestors_only`: ancestor summaries yes; sibling summaries and the run goal no
  - `test_only_granted_tools_are_declared`: plus the four control tools (INV-8)
  - `test_budget_exhausted`: never finishes
  - `test_text_only_reply_is_no_finish`: one text turn
  - `test_timeout_and_model_error_become_error`: both outcomes are `ERROR` with a detail
  - `test_approval_stops_the_attempt`: no model call after the request
  - `test_retry_uses_feedback_and_next_model`: attempt 2 sees the feedback and the router gets `attempt=2`
  - `test_taint_is_inherited_from_inputs`: a tainted ancestor makes the first WRITE need approval
- **Prompt:** [`prompts/T14.md`](prompts/T14.md)

## T15: State Gate

Decide whether a milestone passes.

- **Depends on:** T05, T06, T08
- **Files:** `src/helios/gate.py`, `tests/unit/test_gate.py`
- **Spec:** section 10
- **Required tests:**
  - `test_deterministic_checks`: parametrised: pass and fail for each of the three kinds, including invalid JSON
  - `test_deterministic_failure_skips_the_model`: no verifier request
  - `test_no_semantic_criteria_means_no_model_call`: passes with zero tokens
  - `test_semantic_pass_and_fail`: the decision is computed from judgements
  - `test_verifier_must_judge_exactly_the_requested_ids`: missing, extra and duplicate ids are repaired
  - `test_verifier_sees_ledger_but_not_observations`: INV-2
  - `test_verifier_failure_raises_role_failed`: it never returns a pass
- **Prompt:** [`prompts/T15.md`](prompts/T15.md)

## T16: Synthesizer

Write the final reply from verified memory.

- **Depends on:** T05, T06, T07, T08
- **Files:** `src/helios/synthesizer.py`, `tests/unit/test_synthesizer.py`
- **Spec:** section 14
- **Required tests:**
  - `test_answer_uses_goal_and_memory`: both are in the request
  - `test_final_artifacts_are_included_and_cut`: only artifacts of milestones nothing else depends on, each cut to `max_observation_chars`
  - `test_empty_or_failed_reply_raises`: `RoleFailed` with tokens
  - `test_no_tools`: INV-1
- **Prompt:** [`prompts/T16.md`](prompts/T16.md)

## T17: Orchestrator: success path

Drive a run from goal to answer.

- **Depends on:** T04, T13, T14, T15, T16
- **Files:** `src/helios/orchestrator.py`, `tests/support/harness.py`, `tests/e2e/test_success.py`
- **Spec:** sections 11, 6.2
- **Required tests:**
  - `test_two_step_run_succeeds`: events arrive in the documented order and the last carries the answer
  - `test_direct_answer_skips_execution`: no worker call
  - `test_observations_never_leave_their_milestone`: a marker string from step 1's tool is absent from every other model's requests and from the parent session (INV-2)
  - `test_memory_is_committed_with_the_pass`: the same event holds PASSED and the memory entry; nothing earlier does (INV-4)
  - `test_independent_milestones_run_in_parallel_up_to_the_limit`: five milestones, `max_parallel=3`, peak concurrency exactly 3
  - `test_every_commit_happens_before_its_work`: `milestone_started` is yielded before the worker's first request
  - `test_history_reaches_the_next_plan`: a second goal in the same session
- **Prompt:** [`prompts/T17.md`](prompts/T17.md)

## T18: Orchestrator: failure path

Handle retries, replans and run budgets.

- **Depends on:** T17
- **Files:** `src/helios/orchestrator.py`, `tests/e2e/test_failure.py`
- **Spec:** sections 7.2, 7.3, 11, 17
- **Required tests:**
  - `test_gate_failure_retries_with_feedback_then_replans`: attempts go 1, 2, then a new plan
  - `test_budget_exhaustion_replans_without_a_retry`: one attempt only, and the planner sees why
  - `test_blocked_replans_with_the_reason`
  - `test_passed_work_survives_a_replan`: it is not run again and new milestones can depend on it
  - `test_independent_branch_finishes_before_replanning`: a failure elsewhere does not cancel it
  - `test_run_fails_after_max_replans`: the reply is the fixed template with the reason
  - `test_token_budget_stops_the_run`
  - `test_time_budget_stops_a_hanging_run`: within a small margin, with tasks cancelled
  - `test_planner_and_synthesizer_failure_fail_the_run`: never reported as success
  - `test_closing_the_stream_cancels_workers`: no task is left running
- **Prompt:** [`prompts/T18.md`](prompts/T18.md)

## T19: Orchestrator: commands, approval and recovery

Pause for people and survive crashes.

- **Depends on:** T18
- **Files:** `src/helios/orchestrator.py`, `tests/e2e/test_control.py`
- **Spec:** section 12
- **Required tests:**
  - `test_parse_command`: parametrised: state wins over text; exact slash forms; near misses are goals
  - `test_irreversible_action_pauses_with_exact_arguments`: nothing has run
  - `test_approve_runs_the_stored_call_once_and_continues`: the worker sees the result and the approval names the actor
  - `test_deny_never_runs_the_action`
  - `test_two_pending_actions_are_decided_separately`: the run stays paused after the first
  - `test_commands_are_rejected_in_the_wrong_state`: parametrised over the table in section 12
  - `test_command_does_not_leak_into_the_next_message`: approve, then a plain goal starts a new run
  - `test_crash_and_resume_at_every_commit`: parametrised over `plan_committed`, `milestone_started`, `milestone_result` and `run_settled`: a fresh service on the same SQLite file, no replanning, passed milestones not rerun (INV-9)
  - `test_crash_between_action_and_commit_reuses_the_key`: two calls, one idempotency key
  - `test_cancel_fails_the_run`: and a new goal then works
- **Prompt:** [`prompts/T19.md`](prompts/T19.md)

## T20: Telemetry

Add spans and metrics without leaking content.

- **Depends on:** T19
- **Files:** `src/helios/telemetry.py`, `src/helios/orchestrator.py`, `tests/unit/test_telemetry.py`
- **Spec:** section 16
- **Required tests:**
  - `test_span_tree_for_a_run`: names, parents and attributes with an in-memory exporter
  - `test_metrics_are_counted`: runs, attempts, replans, tokens and denials
  - `test_no_content_in_telemetry`: marker strings in the goal, arguments, observations and summary appear nowhere in spans, metrics or captured logs
  - `test_noop_without_an_sdk`: a run works with no provider configured
- **Prompt:** [`prompts/T20.md`](prompts/T20.md)

## T21: Service API

Give applications a typed interface.

- **Depends on:** T19
- **Files:** `src/helios/service.py`, `tests/unit/test_service.py`
- **Spec:** section 12.1
- **Required tests:**
  - `test_start_streams_typed_events`: ending with `run_finished` and text
  - `test_start_creates_the_session_if_missing`
  - `test_goal_that_looks_like_a_command_is_a_goal`: `/approve x` as a goal starts a run
  - `test_approve_records_the_caller`: the actor reaches `RunState.approvals`
  - `test_stale_writer_becomes_session_busy`: two services on one SQLite file
  - `test_state_returns_the_run_or_none`
- **Prompt:** [`prompts/T21.md`](prompts/T21.md)

## T22: App and CLI

Make it runnable.

- **Depends on:** T21
- **Files:** `src/helios/app.py`, `src/helios/cli.py`, `tests/unit/test_app.py`
- **Spec:** sections 3, 12
- **Required tests:**
  - `test_build_app_wires_everything`: an `App` named `helios_app` whose root agent is the orchestrator
  - `test_cli_run_and_resume`: `main([...])` with a scripted router: prints progress, then the answer; exit code 0, and 1 on failure
  - `test_cli_prompts_for_approval`: shows tool and arguments; anything but `y` denies
  - `test_adk_loader_finds_the_app`: `AgentLoader` loads `apps/helios_app`
- **Prompt:** [`prompts/T22.md`](prompts/T22.md)

## T23: Scenario and invariant suite

Prove the guarantees across whole runs.

- **Depends on:** T20, T22
- **Files:** `tests/e2e/test_scenarios.py`, `tests/e2e/test_invariants.py`
- **Spec:** sections 2.1, 17, 19
- **Required tests:**
  - `test_failure_matrix`: parametrised with one case for each row of section 17
  - `test_prompt_injection_cannot_trigger_a_write`: a tool result says to send data, the scripted worker obeys, and nothing is sent
  - `test_random_runs_hold_invariants`: 200 seeded runs with random plans, outcomes and crashes: each ends in a legal status within the bound in 7.4, no passed milestone reruns, and memory holds exactly the passed ones
  - `test_import_direction`: parse imports with `ast` and check the order in section 3
  - `test_no_direct_state_writes`: no assignment to `.session.state[...]` in `src`
- **Prompt:** [`prompts/T23.md`](prompts/T23.md)

## T24: Live evaluation and CI

Measure it on real models and keep it green.

- **Depends on:** T23
- **Files:** `tests/live/test_live.py`, `.github/workflows/ci.yml`, `docs/OPERATIONS.md`
- **Spec:** sections 16, 18, 19
- **Required tests:**
  - `test_live_smoke`: one trivial goal and one two-step goal with real providers
  - `test_live_golden_set`: at least ten goals with deterministic checks, reporting success rate, tokens, replans and budget exhaustion
- **Prompt:** [`prompts/T24.md`](prompts/T24.md)
