#!/usr/bin/env bash
# Build tasks in order, one fresh agent session each, gated and committed.
#
#   scripts/run_pipeline.sh codex            until every task is done
#   scripts/run_pipeline.sh claude 1         one task, then stop
#
# Stops at the first task that still fails after MAX_TRIES (default 3).
set -euo pipefail
cd "$(dirname "$0")/.."

agent="${1:-}"
limit="${2:-999}"
max_tries="${MAX_TRIES:-3}"
case "$agent" in codex | claude) ;; *) echo "usage: $0 codex|claude [number of tasks]" >&2; exit 2 ;; esac

case "$(git symbolic-ref --short HEAD)" in
  main | master) echo "Switch to a working branch first: git switch -c build/helios" >&2; exit 2 ;;
esac
[ -z "$(git status --porcelain)" ] || { echo "Commit or stash your changes first." >&2; exit 2; }

run_agent() { # the prompt arrives on stdin
  if [ "$agent" = codex ]; then
    codex exec --sandbox workspace-write -
  else
    claude -p --permission-mode acceptEdits --allowedTools \
      "Bash(python -m pytest *)" "Bash(python -m mypy *)" "Bash(python -m mypy)" \
      "Bash(python scripts/gate.py *)" "Bash(ruff *)"
  fi
}

log="$(mktemp)"
trap 'rm -f "$log"' EXIT

for ((n = 0; n < limit; n++)); do
  task="$(python scripts/gate.py --next)"
  [ -n "$task" ] || { echo "All tasks are done."; exit 0; }
  : >"$log"
  passed=0
  for ((try = 1; try <= max_tries; try++)); do
    echo "=== $task, try $try of $max_tries ==="
    {
      cat "prompts/$task.md"
      if [ -s "$log" ]; then
        printf '\n## Previous try\n\nThe files from it are still in place. The gate reported:\n\n~~~text\n'
        cat "$log"
        printf '~~~\n'
      fi
    } | run_agent || echo "The agent exited with an error; checking the gate anyway."
    if python scripts/gate.py "$task" --mark-done >"$log" 2>&1; then passed=1; break; fi
    cat "$log"
  done
  if [ "$passed" = 0 ]; then
    echo "$task did not pass. Its files are uncommitted for you to inspect." >&2
    exit 1
  fi
  git add -A
  git commit -q -m "$task: $(sed -n '1s/^# T[0-9]*: //p' "prompts/$task.md")"
  echo "=== $task committed ==="
done
