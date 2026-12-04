#!/usr/bin/env bash
# Robustness block, GPT-6 Luna with no reasoning, Perplexity API only (owner rule of 2 Dec 2026: never Workers AI).
#   scripts/robustness_plan.sh <variant> <mode>      variant: paraphrase | names | temp0 | temp0.5 | paraphrase-label; mode: memory | history
# One chain per (variant, mode), own ledger results/robustness/ledger_gpt-6-luna-<variant>-<mode>.csv, own labels
# (gpt-6-luna-<variant>) so nothing collides with the main runs. Steps: conv 2015 N=24 and 48 (12 games each),
# critical mass 2018 (18 learners, the k points of the main runs, 8 games), temperature-0 replay of a fixed sample of
# 2,000 rows (not for temp0, whose replay is the main replay, and not for temp0.5).
# Same seeds and pairing stream as the main runs (--rng-name gpt-6-luna), same protocol, parser and max_tokens (16).
# Env: RPM (default 300), PAR (parallel games, 4), CAP (USD for this chain; default 3 memory, 5 history),
#      TOTAL_CAP (USD over every ledger in results/robustness, default 30), DRY=1 (print the commands only),
#      STEPS (default "conv replay cm"; run "conv replay" for every chain first, then "cm").
# Resumable: a finished game is one json line, a rerun asks only for the rest. Run it under caffeinate -i.
set -uo pipefail
cd "$(dirname "$0")/.."
V=${1:?variant} MODE=${2:?mode}
case $MODE in memory|history) ;; *) echo "mode must be memory or history" >&2; exit 2;; esac
BASE=gpt-6-luna
MODEL=openai/$BASE
LABEL=$BASE-$V
case $V in
  paraphrase) X="--variant paraphrase"; T=1.0; REPLAY=1;;
  names)      X="--names neutral";      T=1.0; REPLAY=1;;
  temp0)      X="";                     T=0;   REPLAY=0;;
  temp0.5)    X="";                     T=0.5; REPLAY=0;;
  paraphrase-label) X="--variant paraphrase-label"; T=1.0; REPLAY=0;;  # label control, no replay
  *) echo "unknown variant $V (paraphrase, names, temp0, temp0.5, paraphrase-label)" >&2; exit 2;;
esac
[ "$MODE" = memory ] && : "${CAP:=3}" || : "${CAP:=5}"
: "${RPM:=300}" "${PAR:=4}" "${TOTAL_CAP:=30}" "${STEPS:=conv replay cm}"
OUT=results/robustness
LEDGER=$OUT/ledger_$LABEL-$MODE.csv
# the Workers AI variables are removed from this run's environment; the clients refuse Workers AI anyway
for v in $(env | grep -E '^(CF_|CLOUDFLARE)' | cut -d= -f1); do unset "$v"; done
export NO_WORKERS_AI=1
COMMON="--client perplexity:$MODEL --label $LABEL --rng-name $BASE --mode $MODE --temperature $T $X --rpm $RPM --parallel-games $PAR --ledger $LEDGER --spend-cap $CAP"
spent() {  # USD in all ledgers of this block
  python3 - <<'PY'
import csv, glob
print(sum(float(r["usd_published"]) for f in glob.glob("results/robustness/**/ledger_*.csv", recursive=True) for r in csv.DictReader(open(f))))
PY
}
step() {  # at most 6 tries; exit 4 (cap or deadline) ends the chain; nothing starts past TOTAL_CAP
  local n=0 rc
  if [ -n "${DRY:-}" ]; then echo "uv run python $*"; return 0; fi
  while true; do
    if ! python3 -c "import sys; sys.exit(0 if $(spent) < $TOTAL_CAP else 1)"; then echo "TOTAL_CAP $TOTAL_CAP reached"; return 1; fi
    uv run python "$@" && return 0
    rc=$?; [ $rc -eq 4 ] && return 1
    n=$((n+1)); [ $n -ge 6 ] && return 1
    echo "retry $n in 60 s (exit $rc)"; sleep 60
  done
}
mkdir -p $OUT logs
F=$LABEL-$MODE
has() { case " $STEPS " in *" $1 "*) return 0;; *) return 1;; esac; }
if has conv; then
  step scripts/seeded_runs.py convergence $COMMON --sets 2015 --n 24 48 --games 12 --out $OUT/conv_$F.jsonl || exit 1
fi
if [ $REPLAY = 1 ] && has replay; then
  step scripts/robustness_replay.py --client perplexity:$MODEL --label $LABEL --mode $MODE $X --rpm $RPM --ledger $LEDGER --spend-cap $CAP --out-dir $OUT || exit 1
fi
if has cm; then
  step scripts/seeded_runs.py critmass $COMMON --sets 2018 --learners 18 --k 0 2 3 4 5 6 7 8 10 12 --games 8 --post-rounds 40 --out $OUT/cm_$F.jsonl || exit 1
fi
echo "ROBUSTNESS DONE ($STEPS) $F $(date -u)"
