# naming-game-agents

Open simulator of the naming game of Guilbeault, Caplan and Yang, "A simple threshold captures the social learning of
conventions", *PNAS* 123(17):e2508061123 (2026), with rule-based agents, a replay of the recorded human games and
language-model agents on the same networks.

## What it does

- **Rule agents** (threshold, imitating, optimizing, Luce, two-thirds) on complete networks and other topologies:
  rounds to convergence, and tipping under a committed minority.
- **Empirical replay**: how often each rule predicts the next name people wrote in the recorded games of Centola and
  Baronchelli (2015) and Centola et al. (2018).
- **Language-model agents**: the same games with a model as each player, with two prompt formats (the last 12 names
  met, or the last 12 own and partner rounds; the second format is not in the paper), a next-choice replay with name probabilities, and games seeded from the
  recorded ones. Clients: Anthropic, OpenAI, Cloudflare Workers AI, Perplexity, the `claude` command line client, and a
  stub for tests.

## Run it

Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --locked
uv run pytest -q                                   # no network; tests that need the human data skip without it
./scripts/fetch_data.sh                            # recorded games from scaplan/name-game (GPL-3.0), not committed
uv run python -m namegame.cli empirical            # results/repro_empirical_accuracy.csv
uv run python -m namegame.cli table-s8             # results/repro_tableS8_convergence.csv
uv run python scripts/check_table_s8.py results/repro_tableS8_convergence.csv
uv run python -m namegame.cli tipping              # critical-mass curves
uv run python -m namegame.cli topologies           # other network topologies
uv run python -m namegame.cli llm-game --help      # language-model games; --client stub needs no key
```

Seeded model games and the next-choice replay:

```bash
export CF_API_TOKEN=... CF_ACCOUNT_ID=...          # or PERPLEXITY_API_KEY
uv run python scripts/seeded_runs.py convergence --client cloudflare:@cf/meta/llama-3.3-70b-instruct-fp8-fast \
    --mode memory --temperature 1 --spend-cap 5 --ledger ledger.csv --out conv.jsonl
uv run python scripts/replay_t0_probs.py --client cloudflare:@cf/meta/llama-3.3-70b-instruct-fp8-fast \
    --label llama-3.3-70b --mode memory --spend-cap 5
```

## Results

### Table S8 of the paper

Mean rounds to convergence over 3,000 runs, ours (published in brackets), from
`results/repro_tableS8_convergence.csv`:

| Agent | N = 24 | N = 48 | N = 96 |
|---|---|---|---|
| Threshold (Tolerance Principle) | 21.77 (21.83) | 24.19 (23.81) | 24.44 (24.13) |
| Imitating | 15.59 (15.09) | 16.55 (17.00) | 16.92 (16.99) |
| Luce | 24.40 (24.36) | 31.74 (31.39) | 40.57 (40.17) |
| Optimizing, most-recent ties | 14.61 (14.44) | 15.06 (15.20) | 14.99 (14.89) |
| Optimizing, random ties | 12.80 (14.44) | 13.46 (15.20) | 13.53 (14.89) |

The threshold, imitating, Luce and optimizing (most-recent ties) agents reproduce the published convergence times in
12 of 12 cells, within 0.6 rounds. The paper's text says the optimizing agent breaks ties at random; with random ties
it converges 1.4 to 1.7 rounds faster than published, so the match for that agent holds only with most-recent ties
(`scripts/s8_tie_investigation.py`, `results/three_experiments/s8_tie_investigation.csv`).

### Recorded human games

`results/repro_empirical_accuracy.csv` gives next-choice accuracy by rule beside the published values, for example 0.879
for the threshold agent on the rows where it predicts (published 0.879).

### 17 language models

`results/three_experiments/summary_table.md` (also `.csv`, `.json`, `.html`, `.pdf`) has one row per model and prompt
format, next to people and the rule agents, for three measures: next-choice prediction, rounds to convergence at 24, 48
and 96 players, and critical mass. It covers 17 language models (GPT-6 Luna appears at two reasoning settings), run on
Cloudflare Workers AI and through the Perplexity API, with games at temperature 1 and the next-choice replay at
temperature 0. The footnotes of the table define each column and mark cells with fewer than 8 finished games. The
`item*.csv` and `fig*.csv` files beside it are the intermediate results, and `results/three_experiments/figures/`
has the figures.

## Limitations

- The per-game logs and per-call replies of the model runs are not in the repository, so the model table and figures
  cannot be rebuilt from what is committed; the tests that compare the table with those logs are skipped.
- Hosted models and their sampling defaults belong to the providers and can change; a rerun of a model game is a new
  sample.
- Claude Sonnet 5.5 fell back to the newest remembered name (no usable reply) on 1 to 14 percent of its decisions, by
  file; read its rows with that in mind.
- The Anthropic and OpenAI clients were written from the public API descriptions and have not been run against a live
  endpoint.

## Sources

`refs.bib` lists the published work. The human data and the authors' code are at
https://github.com/scaplan/name-game.

## Licence

GNU General Public License v3.0 (`LICENSE`), matching the upstream `scaplan/name-game` repository
(`src/namegame/released_code_rules.py` implements a rule derived from that code).
