#!/usr/bin/env bash
# Perplexity Orchestrator runs (1 Dec 2026; owner's Perplexity budget 250 USD in all): one chain per model in tmux session plan-<label>,
# same plan steps as the Workers AI chains (scripts/run_model_plan.sh), own ledger per model.
#   scripts/pplx_plan.sh <label> [--temperature T]   labels: haiku-5.5, glm-5.3-flash, ...
#     --temperature T (default 1.0) sets the game temperature of the whole chain (TEMP, read by
#     run_model_plan.sh and run_seeded_llm.sh). A chain at another temperature gets the label
#     <label>-t<T> (own ledger, own result files), so it never mixes with the temperature-1 games.
# Needs the key in PERPLEXITY_API_KEY or ~/.pplx_key (mode 600). Runs until done, its CAP or STOP.
set -euo pipefail
cd "$(dirname "$0")/.."
L=$1; shift
TEMPERATURE=1.0
[ "${1:-}" = "--temperature" ] && { TEMPERATURE=${2:?--temperature needs a value}; shift 2; }
BASE=$L
[ "$TEMPERATURE" != 1.0 ] && [ "$TEMPERATURE" != 1 ] && L=$BASE-t$TEMPERATURE
V="PROVIDER=perplexity STOP=1796598000 RPM=900 PAR=8 FULL=0 MC=0 T0ROWS=0 TIPG=16 GM='24 24 12 12' GH='24 24 12 12' LEDGER=results/pplx_ledger_$L.csv"
case $BASE in
  haiku-5.5)     M=anthropic/claude-haiku-5-5; V="$V CAP=35";;
  glm-5.3-flash) M=perplexity/glm-5.3-flash;   V="$V CAP=50";;
  # added 1 Dec after the pilots; RPM is low while the two full chains run, then pplx_watch.sh
  # restarts these with RPM_HIGH. Plans: full = as above; small = GM 8 8 4 4, GH 2 2 1 1, TIPG 8.
  gpt-6-luna)    M=openai/gpt-6-luna; V="$V CAP=30 RPM=${RPM:-60}";;
  gpt-6-luna-reason) M=openai/gpt-6-luna; V="$V CAP=14 RPM=${RPM:-30} SKIP_T0=1 TIPG=8 GM='8 8 4 4' GH='2 2 1 1' PPLX_EXTRA='{\"openai/gpt-6-luna\":{\"price\":[0.1,0.5],\"options\":{\"reasoning_effort\":\"low\"},\"max_tokens\":1024}}'";;
  sonnet-5-5)    M=anthropic/claude-sonnet-5-5; V="$V CAP=105 RPM=${RPM:-30} T0ROWS=5000 TIPG=8 GM='8 8 4 4' GH='2 2 1 1'";;
  gemini-3.5-flash-lite) M=google/gemini-3.5-flash-lite; V="$V CAP=12 RPM=${RPM:-30} T0ROWS=5000 TIPG=8 GM='8 8 4 4' GH='2 2 1 1'";;
  *) echo "unknown label $BASE"; exit 2;;
esac
V="$V TEMP=$TEMPERATURE"
scripts/cloud_start.sh "plan-$L" "export $V; scripts/run_model_plan.sh $L $M"
