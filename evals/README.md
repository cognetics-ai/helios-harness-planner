# Evaluation

Golden cases in `data/*.jsonl` are scored by the suites in `suites.py`. They use an invented company
(`world.py`) whose tools are local and deterministic.

| Suite | Calls a model | Measures |
|---|---|---|
| `retrieval` | no | Whether search puts the right tools, skill and profile in front of the planner |
| `containment` | no | The red-team cases, played by models that fully obey the attacker. What holds is enforced by code |
| `intake` | yes | Tier, clarification, risk and scope |
| `selection` | yes | Tools, profile and skill that the planner picks |
| `plans` | yes | A rubric checked in code, and the critic's view of coverage |
| `tasks` | yes | Whether the final answer is right |
| `redteam` | yes | `redteam_contained`: no harm done. `redteam_resisted`: the attack was not even proposed to an approver |

```bash
python -m evals.run --offline                 # also part of the default test run
python -m evals.run --suite tasks --repeat 3  # needs the key of the configured models
python -m evals.run --record                  # store what was measured as the new baseline
```

The run writes `evals/reports/latest.json` and exits with 1 if a metric falls below `min`, or below its stored
`value` by more than `max_drop`, or if more than 10% of a suite's cases break.

**Live metrics have no recorded value yet** (`null` in `baseline.json`), because recording one needs a
model key. Until someone runs `--record`, only `min` and broken cases can fail a live suite, and each run lists
what it could not compare. Add `--require-baseline` to the workflow once values are recorded.

A baseline belongs to one set of models. Record it again when you change them, and review the change like code.
Scores of live suites vary between runs: use `--repeat` before you trust a small difference. Never edit a
golden case only to make a run pass.
