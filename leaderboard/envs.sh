#!/usr/bin/env bash
# Build one pinned virtual environment per framework for the leaderboard.
#
# The latest releases of the frameworks do not install together (CrewAI 1.15
# needs openai<3, the OpenAI Agents SDK 0.26 needs openai>=3), so each one gets
# its own environment: leaderboard/envs/<env>.in lists the framework pins,
# leaderboard/envs/<env>.txt is the full lock (uv pip compile), and the venv
# lives in .venvs/<env> with Tripwire installed editable on top, without deps.
#
# usage: leaderboard/envs.sh [--lock] [env ...]     (default: every env)
#   --lock   re-resolve the .txt locks from the .in files first
set -euo pipefail
cd "$(dirname "$0")/.."
lock=0
if [[ "${1:-}" == "--lock" ]]; then lock=1; shift; fi
envs=("$@")
if [[ ${#envs[@]} -eq 0 ]]; then
  for f in leaderboard/envs/*.in; do b=$(basename "$f" .in); [[ "$b" == _* ]] || envs+=("$b"); done
fi
for env in "${envs[@]}"; do
  in="leaderboard/envs/$env.in"; txt="leaderboard/envs/$env.txt"
  if [[ $lock -eq 1 || ! -f "$txt" ]]; then
    (cd leaderboard/envs && uv pip compile -q -p 3.12 --universal --no-header "$env.in" -o "$env.txt")
  fi
  [[ -d ".venvs/$env" ]] || uv venv -q -p 3.12 ".venvs/$env"
  uv pip sync -q --python ".venvs/$env/bin/python" "$txt"
  uv pip install -q --python ".venvs/$env/bin/python" --no-deps -e .
  echo "$env: $(.venvs/$env/bin/python -c 'import openai; print("openai", openai.__version__)')"
done
