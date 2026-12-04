#!/usr/bin/env bash
# One command that rebuilds every Fig. 3 / Fig. 4 figure and the summary table (two pdf pages, one per
# provider) from the result
# files, as they are now (partial cells show their game counts). Run it again when the runs end:
#   scripts/refresh_all.sh            (about a minute; needs Chrome for the pdf)
# It also rebuilds the page (with its computed numbers and the Modal appendix) in open-models-page/dist (deploy: see PUBLISH.md, section Page).
# A game can finish between two steps while runs are live, which makes the table check fail once;
# the chain is then repeated (up to 3 times). NOTE.md is not touched (NOTE_TABLE=1 rewrites its
# table, see make_summary_table.py). If it still fails nothing after it runs and the exit
# code is 1: the table is never written when it disagrees with the raw game files.
set -uo pipefail
cd "$(dirname "$0")/.."
ok=0
for try in 1 2 3; do
  if uv run python scripts/analyze_replay_t0.py > /dev/null \
    && uv run python scripts/analyze_sims.py > /dev/null \
    && uv run python scripts/make_paper_figures.py 2>&1 | grep -v -i warn \
    && uv run python scripts/make_summary_table.py; then ok=1; break; fi
  echo "refresh attempt $try failed, retrying"; sleep 5
done
[ $ok -eq 1 ] || { echo "REFRESH FAILED: figures, table and page were not updated"; exit 1; }
# the published page reads the table json, the numbers computed from it, the Modal appendix and the figures
uv run python scripts/robustness_summary.py > /dev/null || { echo "ROBUSTNESS SUMMARY FAILED"; exit 1; }
uv run python scripts/make_modal_appendix.py > /dev/null || { echo "MODAL APPENDIX FAILED"; exit 1; }
mkdir -p open-models-page/public/figures
cp results/three_experiments/summary_table.json open-models-page/src/summary_table.json
cp results/three_experiments/appendix_modal.json open-models-page/src/appendix_modal.json
uv run python scripts/page_claims.py > /dev/null || { echo "PAGE CLAIMS FAILED"; exit 1; }
# the page's own figure variant (no in-image titles, larger text): drawn straight into public/figures,
# the paper keeps the byte copies of results/three_experiments/figures
PAGE_FIGS=1 uv run python scripts/make_paper_figures.py 2>&1 | grep -v -i warn | grep done
# the two-levels summary figure and paper read paper/numbers.json
uv run python paper/make_numbers.py > /dev/null || { echo "PAPER NUMBERS FAILED"; exit 1; }
uv run python scripts/make_thesis_figure.py && PAGE_FIGS=1 uv run python scripts/make_thesis_figure.py
uv run python paper/make_figures.py > /dev/null || { echo "PAPER FIGURES FAILED"; exit 1; }
uv run python paper/build.py > /dev/null || { echo "PAPER BUILD FAILED"; exit 1; }
cp results/three_experiments/summary_table.pdf open-models-page/public/summary_table.pdf
(cd open-models-page && npm run build 2>&1 | tail -3)
uv run python scripts/run_status.py | tail -3 || true
