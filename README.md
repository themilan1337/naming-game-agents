# naming-game-agents

Naming-game simulator, empirical replay, and 17-model LLM benchmark reproducing and extending Guilbeault, Caplan, and Yang, *"A simple threshold captures the social learning of conventions"*, PNAS 123(17):e2508061123 (2026).

- **One-page summary:** [`NOTE.md`](NOTE.md) (PDF: [`results/note/NOTE.pdf`](results/note/NOTE.pdf))
- **Full working paper:** [`paper/paper.pdf`](paper/paper.pdf) (built from [`paper/paper.template.md`](paper/paper.template.md) and [`paper/numbers.json`](paper/numbers.json))
- **Interactive results page:** https://research.gorislavets.com/naming-game-open-models/ (source in `open-models-page/`)

## Main finding

Across 17 language models (18 settings: 12 on Cloudflare Workers AI, 5 through the Perplexity API; Claude Sonnet 5.5 reported separately because of fallback replies), **memory format separates individual choice from group conventions**:

- **Memory prompt** (12 remembered names, newest first): 5 of 8 open models with choice-probability estimates (7 from exact log-probabilities plus Qwen2.5 Coder 32B from 20 temperature-1 samples) exceed the human 95% upper bound at 5 to 7 slots (`0.74` to `0.97` vs. people `0.55` / `0.65` / `0.73`), closer to the optimizing rule than to the Tolerance Principle (TP). Yet at the group level, 13 of 15 non-preliminary settings converge on 2015 seeds near the human pace (`17` to `23.5` median rounds at N = 24; `16` to `20.5` at N = 48), and 6 of 15 tip strictly inside `0.20` to `0.25` (13 of 15 within `0.05` of the human band).
- **History prompt** (last 12 own/partner rounds): 5 of 8 sit within `0.10` of people at 5 to 7 slots and the best 6 of 14 settings beat TP on shared TP rows (`0.905` to `0.916` vs. TP `0.879`). Yet groups converge more slowly in 10 of 11 comparable models (6 of 13 decided settings leave a cell below 50% convergence), and 14 of 14 settings tip above `0.25` unrounded (12 of 14 at `>=0.30` or never flipping).
- **Robustness on GPT-6 Luna (no reasoning):** Five perturbations (unlabeled paraphrase, naming-game label control, neutral pseudo-names, temperatures 0 and 0.5; 240 convergence games, 120-reply recognition probe) preserve the memory-vs-history split. Only removing and restoring the naming-game label shifts memory critical mass by roughly half to one committed player (`8` games per cell).

## Repository layout

- `src/namegame/`: simulator (`agents.py`, `networks.py`, `sim.py`, `empirical.py`, `experiments.py`, `seeded.py`, `variants.py`, `pseudonames.py`, `nameprobs.py`, `released_code_rules.py`, `llm.py`, `charts.py`, `boot.py`, `cli.py`).
- `scripts/`: data fetch (`fetch_data.sh`), analysis and bootstrap intervals (`analyze_replay_t0.py`, `analyze_sims.py`, `table_stats.py`, `robustness_summary.py`), summary tables and figures (`make_summary_table.py`, `make_paper_figures.py`, `make_thesis_figure.py`, `note_table.py`, `build_note.py`, `page_claims.py`), and verification (`check_table_s8.py`, `verify_in_copy.sh`, `refresh_all.sh`).
- `results/`:
  - `results/repro_*.csv`, `results/ext_*.csv`, `results/figures/`: rule-agent reproduction of Guilbeault, Caplan, and Yang (2026) SI Table S8, Fig. 3, and tipping curves.
  - `results/three_experiments/`: full summary tables (`summary_table.{csv,json,md,html,pdf}`), `item2_*.csv`, `item4_*.csv`, `item5_*.csv`, `fig3*_data.csv`, `fig4*_data.csv`, `appendix_modal.json`, and publication figures.
  - `results/robustness/`: `ROBUSTNESS_2026-12-03.md`, `summary.json`, `summary_tables.md`, `recognition_probe_coded.csv`, and game-level robustness JSONLs.
  - `results/note/NOTE.pdf`: one-page summary PDF.
  - *Note on raw traces:* Third-party human game CSVs (`data/cache/`, fetched by `./scripts/fetch_data.sh` from `scaplan/name-game`) and multi-hundred-megabyte raw per-call LLM trace logs (`replay_t0/` and per-call JSONLs) are omitted to keep the repository lightweight; all derived summary tables, figures, and scripts to reproduce every run are included, and raw trace archives are available upon request.
- `paper/`: manuscript source (`paper.template.md`, `make_numbers.py`, `make_figures.py`, `build.py`, `numbers.json`, `claims_manual.md`, `figures/`, and compiled `paper.pdf`).
- `open-models-page/`: React/TypeScript source for the interactive web page.
- `tests/`: unit and consistency tests (no network calls required).

## Quick start

Requires `uv` (Python 3.11+ pinned in `pyproject.toml` / `uv.lock`).

```bash
uv sync --locked
uv run ruff check .
uv run pytest -q
```

To fetch the original human experimental data from `scaplan/name-game` and run the rule-agent reproduction:

```bash
export OMP_NUM_THREADS=2
./scripts/fetch_data.sh
uv run python -m namegame.cli empirical
uv run python -m namegame.cli table-s8
uv run python scripts/check_table_s8.py
```

To rebuild the one-page summary PDF and manuscript PDF (requires `pandoc` and `tectonic` or `weasyprint`):

```bash
uv run python scripts/note_table.py
uv run python scripts/build_note.py
uv run python paper/make_numbers.py
uv run python paper/build.py
```

## License

GNU General Public License v3.0 ([`LICENSE`](LICENSE)), matching the upstream `scaplan/name-game` repository (`src/namegame/released_code_rules.py` implements the tie-breaking and determinism rules derived from that code).
