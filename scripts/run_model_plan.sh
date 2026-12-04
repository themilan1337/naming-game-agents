#!/usr/bin/env bash
# One sequential chain per model (one request gate per model: two chains on one model starve each
# other on the per-minute limit). Order = priority: next choice replay (Fig. 3), tipping, seeded
# memory-prompt games, then the same for the history prompt, then the extras.
#   scripts/run_model_plan.sh <label> <model id>
# Env: RPM (gate, requests/min), CAP, LEDGER, T0ROWS (max distinct prompts per replay, 0 = all),
#      FULL (1: logprob name probabilities, extras), MC (samples when no logprobs), PAR,
#      GM / GH ("G15 G18 G18B CM" games for the memory and history prompt), TIPG (tipping games),
#      HIST=0 (skip the history prompt), MEM=0 (skip the memory prompt), SKIP_T0=1 (skip the temperature-0 replay),
#      TEMP (temperature of the games, default 1.0; pplx_plan.sh --temperature sets it).
set -uo pipefail
cd "$(dirname "$0")/.."
L=$1 M=$2
: "${RPM:=60}" "${CAP:=100}" "${LEDGER:=results/cf_ledger_$L.csv}" "${T0ROWS:=0}" "${FULL:=0}" "${MC:=0}"
: "${PAR:=6}" "${GM:=24 24 12 12}" "${GH:=24 24 12 12}" "${TIPG:=8}"
STOP=${STOP:-1796166000}  # default Tue 1 Dec 23:00 UTC (Workers AI); Perplexity runs set their own
SEL="--client ${PROVIDER:-cloudflare}:$M --label $L"
LED="--ledger $LEDGER --spend-cap $CAP"
tries() {  # at most 8 tries, never after the stop; a cap or deadline exit (4) ends the step
  local n=0 rc
  while [ "$(date -u +%s)" -lt $STOP ]; do
    "$@" && return 0
    rc=$?; [ $rc -eq 4 ] && return 1
    n=$((n+1)); [ $n -ge 8 ] && return 1
    echo "retry $n in 60 s (exit $rc)"; sleep 60
  done
  return 1
}
t0() {  # mode
  local x="--root-only --no-logprobs"; [ "$FULL" = 1 ] && x="--mc $MC"
  local r=""; [ "$T0ROWS" != 0 ] && r="--max-roots $T0ROWS"
  tries uv run python scripts/replay_t0_probs.py $SEL --mode $1 $x $r --workers 48 --rpm $RPM $LED
}
seeded() {  # mode games15 games18 games18b cmgames
  tries env MODES=$1 GAMES15=$2 GAMES18=$3 GAMES18B=$4 CMGAMES=$5 RPM=$RPM PAR=$PAR LEDGER=$LEDGER CAP=$CAP STOP=$STOP \
    scripts/run_seeded_llm.sh $L $M
}
tip() {  # mode
  tries uv run python scripts/seeded_runs.py tipping $SEL --mode $1 --temperature ${TEMP:-1.0} --rpm $RPM \
    --parallel-games 4 $LED --n 24 --k 3 4 5 6 7 8 10 --games $TIPG --post-rounds 40 \
    --out results/three_experiments/llm/tip_$L-$1.jsonl
}
for MODE in memory history; do
  [ $MODE = history ] && [ "${HIST:-1}" = 0 ] && continue
  [ $MODE = memory ] && [ "${MEM:-1}" = 0 ] && continue
  [ $MODE = memory ] && G=$GM || G=$GH
  [ "${SKIP_T0:-0}" = 1 ] || t0 $MODE
  tip $MODE
  seeded $MODE $G
done
if [ "$FULL" = 1 ]; then
  for MODE in memory history; do
    tries uv run python scripts/replay_t0_probs.py $SEL --mode $MODE --focus early --mc $MC --workers 48 --rpm $RPM $LED
  done
  for MM in 8 16 20; do for MODE in memory history; do
    tries uv run python scripts/replay_t0_probs.py $SEL --mode $MODE --m $MM --root-only --workers 48 --rpm $RPM $LED
  done; done
fi
echo "PLAN DONE $L $(date -u)"
