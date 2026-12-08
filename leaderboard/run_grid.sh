#!/usr/bin/env bash
# Run a leaderboard grid: one process per framework environment, in parallel,
# all writing to the same run folder (each adapter has its own episodes file).
# The dollar cap is shared: every process stops starting new episodes once the
# spend recorded in the folder by all of them reaches it.
#
# usage: leaderboard/run_grid.sh GRID OUT MAX_USD [CONCURRENCY_PER_ADAPTER]
# needs: leaderboard/envs.sh run first; the provider key in ~/.config/tripwire/foundry.env
set -euo pipefail
cd "$(dirname "$0")/.."
grid=$1; out=$2; max_usd=$3; conc=${4:-4}
env_file=${TRIPWIRE_ENV_FILE:-$HOME/.config/tripwire/foundry.env}

# adapter -> the environment (leaderboard/envs/<env>.in) that has its framework
env_of() {
  case "$1" in
    raw_loop|raw_loop_json_result|raw_loop_observation|langgraph|multi_agent) echo core ;;
    pydantic_ai*) echo pydantic_ai ;;
    openai_agents*) echo openai_agents ;;
    agent_framework*) echo agent_framework ;;
    smolagents*) echo smolagents ;;
    claude_agent_sdk|raw_loop_anthropic) echo claude_agent_sdk ;;
    *) echo "$1" ;;
  esac
}

adapters=$(.venvs/core/bin/python -c "import sys,yaml; print(' '.join(yaml.safe_load(open(sys.argv[1]))['adapters']))" "$grid")
declare -A by_env
for a in $adapters; do e=$(env_of "$a"); by_env[$e]="${by_env[$e]:+${by_env[$e]},}$a"; done

mkdir -p "$out/logs"
pids=()
for e in "${!by_env[@]}"; do
  log="$out/logs/$e.log"
  # CONCURRENCY_PER_ENV is per adapter: an environment that runs two adapters
  # gets twice the workers, so every adapter progresses at the same pace.
  n=$(tr ',' '\n' <<< "${by_env[$e]}" | wc -l)
  echo "starting $e: ${by_env[$e]} (concurrency $((conc * n)), log $log)"
  PYTHONUNBUFFERED=1 ".venvs/$e/bin/python" -m tripwire.leaderboard run --grid "$grid" --out "$out" --adapters "${by_env[$e]}" \
      --env "$e" --max-usd "$max_usd" --concurrency "$((conc * n))" --env-file "$env_file" >> "$log" 2>&1 &
  pids+=($!)
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
.venvs/core/bin/python -m tripwire.leaderboard summarize "$out"
exit $status
