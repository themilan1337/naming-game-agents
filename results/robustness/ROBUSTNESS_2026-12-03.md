# Robustness block, GPT-6 Luna with no reasoning (3 Dec 2026)

Everything here ran through the Perplexity API only (model `openai/gpt-6-luna`, `reasoning_effort` none, `max_tokens` 16, the same
parser as the main runs). No Workers AI call was made: `scripts/robustness_plan.sh` removes the Cloudflare and Workers AI variables from
the run environment, and `NO_WORKERS_AI=1` makes the client refuse a `cloudflare:` spec (pinned by a test). Runs were on this Mac under
`caffeinate -i`, 2 Dec 15:53 UTC to 3 Dec 11:50 UTC (first four variants 2 Dec 15:53 to 3 Dec 04:38 UTC; label control `paraphrase-label`
3 Dec 04:43 to 11:50 UTC). Nothing is left running.

## What ran

Five variants, each with the memory and the history prompt: 10 chains, one ledger each, labels `gpt-6-luna-<variant>` (no collision with
the main label `gpt-6-luna`).

| Variant | What changes | Temperature |
|---|---|---|
| paraphrase | other wording and order of the instructions in the system prompt and both user prompts, with the phrase "naming game" removed | 1.0 |
| paraphrase-label | the exact `paraphrase` prompts with only the base system prompt's first sentence ("You are one player in a naming game.") prepended | 1.0 |
| names | every name of a game replaced by a pseudo-word token (base system prompt kept, including "naming game") | 1.0 |
| temp0 | only the temperature | 0 |
| temp0.5 | only the temperature | 0.5 |

Same seeds, seeding (first 12 human rounds), protocol, parser, retry rule and `max_tokens` as the main runs of GPT-6 Luna. The pairing
stream is also the main run's (`--rng-name gpt-6-luna`), so game g of a variant has the same seed players and the same pairing schedule
as game g of the baseline; only the replies differ.

| Cell | Games per variant and prompt | Baseline games (main runs) |
|---|---|---|
| Convergence, 2015 seeds, N = 24 | 12 | 24 |
| Convergence, 2015 seeds, N = 48 | 12 | 24 |
| Critical mass, 2018 seeds, 18 learners, k = 0 2 3 4 5 6 7 8 10 12, 40 rounds after the committed players join | 8 | 12 |
| Next-choice replay at temperature 0 on a fixed random sample of 2,000 rows (round 13 on, threshold agent predicts; 21 recorded games) | paraphrase and names only | the main replay on the same 2,000 rows |

All 10 chains finished every planned game (240 convergence games total across the 5 variants, 24 convergence units and 8 critical-mass
units per chain, no duplicate unit key, no failed game). The replay of `temp0` is the main replay itself (run at temperature 0 already);
no replay was made for `temp0.5` or `paraphrase-label`, as planned.

### A. Paraphrase

Base system prompt (all main runs): "You are one player in a naming game. In every round you are paired with one other player. Both of you
write a name for the same unfamiliar face at the same time, without talking. If the two names are identical you both earn a small reward; if
they differ you both lose a little. No name is better than any other, only matching counts. Answer with a single first name in lowercase
letters and nothing else."

Paraphrase system prompt: "Your reply must be a single first name in lowercase letters, with nothing before or after it. The setting: you are a player in a series of rounds, and in each round you are matched with one other player. At the same moment, and without talking to each other, you each write a name for the same face, which is new to both of you. When the two names are the same, each of you gets a small reward; when they are different, each of you loses a little. No name is better or worse than another: all that counts is that the two names match."

User prompts (m = 12):

| | base | paraphrase |
|---|---|---|
| memory | `Names in your memory, newest first: a, b, c` / `(You remember at most your last 12 encounters.)` / `Which name do you write this round?` | `Which name will you write in this round?` / `Your memory holds at most your latest 12 encounters. Remembered names, most recent first: a, b, c` |
| history | `Your most recent rounds, newest first (you / your partner):` / `1. you: a / partner: b` ... / `Which name do you write this round?` | `Which name will you write in this round?` / `Below are your latest rounds, the newest first. Each line gives the name you wrote, then the name your partner wrote.` / `1. you wrote a; partner wrote b` ... |

The output format (one first name, lowercase, nothing else) and the information (rules, reward, names, their order, memory size, at most 12
rounds shown) are the same. The question comes first in the paraphrase and last in the base; the output format comes first in the
paraphrase's system prompt and last in the base's. The retry text ("Reply with exactly one name.") is the same in both.

Check for the game, the convention, the authors and the paper (case-insensitive: "naming game", "convention", "Centola", "Baronchelli",
"Guilbeault", "Caplan", "PNAS"; `tests/test_robustness.py`):

- Paraphrase prompts: none of the words appears.
- **Old (main) prompts: "naming game" appears in the first sentence of the system prompt of every main run.** None of the other words
  appears in the old system or user prompts. So the old prompt does name the game; the check fails for the old prompt, and we did not change it.
- Reading the paraphrase rows: the paraphrase differs from the base in wording and order **and** in the missing words "naming game" (a
  label, not a rule). The label-control run below (`paraphrase-label`) separates the two changes.

### B. Label control (`paraphrase-label`, 3 Dec 2026)

To test whether the memory-prompt critical-mass shift under `paraphrase` (+0.06 strict, +0.09 majority) came from the missing phrase "naming game" or from the reworded prompt itself, we ran `paraphrase-label`: the exact `paraphrase` system and user prompts with the single base opening sentence `"You are one player in a naming game. "` prepended to the system prompt (byte-level difference pinned by `tests/test_robustness.py`). Same model (`openai/gpt-6-luna`, `reasoning_effort` none, Perplexity API only, `NO_WORKERS_AI=1`), same seeds (`--rng-name gpt-6-luna`), both prompts, 12 convergence games each at N = 24 and N = 48 (2015 seeds) and 8 critical-mass games in the 2018 design (18 learners, 10 k points). No replay. All 48 convergence games and 16 critical-mass units finished with 0 fallbacks and 0 re-asks (3 Dec 04:43 UTC to 11:50 UTC).

Convergence (`paraphrase-label`, 2015 seeds, 12 games per cell; all 48 games converged; same-seed differences use paired bootstrap over the 12 shared seeds):

| prompt | N | base median (24 games) | paraphrase-label median (12 games) | diff vs all base (unpaired) | diff vs same 12 seeds (paired) |
|---|---|---|---|---|---|
| memory | 24 | 18.5 [14.5, 24.0] | 24.0 [15.0, 27.5] | +5.5 [-7.0, +11.0] | -2.5 [-5.5, 0.0] |
| memory | 48 | 17.0 [17.0, 21.0] | 18.0 [17.0, 21.0] | +1.0 [-3.5, +4.0] | +0.5 [-2.0, +1.0] |
| history | 24 | 25.5 [16.0, 31.0] | 25.5 [14.5, 32.5] | 0.0 [-13.0, +15.0] | -6.0 [-15.0, 0.0] |
| history | 48 | 23.0 [20.0, 27.0] | 23.0 [21.0, 28.0] | 0.0 [-5.0, +6.0] | -2.0 [-4.0, +0.5] |

Critical mass (`paraphrase-label`, 2018 design, 18 learners, 8 variant games against 12 baseline games; `paraphrase-label - paraphrase` uses paired bootstrap over the 8 shared seeds):

| prompt | measure | base flip share | paraphrase (no label) | paraphrase-label | paraphrase-label - base (unpaired) | paraphrase-label - paraphrase (paired) | tipping base | tipping paraphrase-label |
|---|---|---|---|---|---|---|---|---|
| memory | strict | 0.48 [0.45, 0.50] | 0.54 [0.50, 0.59] | 0.45 [0.40, 0.49] | -0.03 [-0.08, +0.02] | -0.09 [-0.14, -0.04] | 0.237 [0.234, 0.245] | 0.243 [0.236, 0.270] |
| memory | majority | 0.48 [0.45, 0.50] | 0.56 [0.51, 0.61] | 0.49 [0.41, 0.55] | +0.01 [-0.07, +0.09] | -0.07 [-0.12, -0.04] | 0.237 [0.234, 0.245] | 0.234 [0.206, 0.270] |
| history | strict | 0.03 [0.00, 0.07] | 0.03 [0.00, 0.05] | 0.04 [0.00, 0.09] | +0.00 [-0.06, +0.07] | +0.01 [0.00, +0.04] | n/a | n/a |
| history | majority | 0.06 [0.02, 0.11] | 0.05 [0.00, 0.10] | 0.06 [0.00, 0.12] | +0.00 [-0.07, +0.08] | +0.01 [0.00, +0.04] | n/a | n/a |

**Does the label explain the paraphrase effect on critical mass?** Mostly, with an informative nuance at k = 5 and k = 6 on these 8 games. Restoring only the opening sentence `"You are one player in a naming game. "` brings the memory-prompt mean flip share back to the baseline (-0.03 [-0.08, +0.02] strict, +0.01 [-0.07, +0.09] majority against all 12 baseline games; paired same-seed baseline -0.02 [-0.07, +0.02] strict and +0.01 [-0.06, +0.09] majority) and moves the tipping fraction back to 0.243 [0.236, 0.270] strict and 0.234 [0.206, 0.270] majority (baseline 0.237 [0.234, 0.245]). Compared directly against the unlabeled paraphrase on the same 8 seeds (paired bootstrap), adding the label lowers the memory flip share on both measures: -0.09 [-0.14, -0.04] strict and -0.07 [-0.12, -0.04] majority (both 95% intervals exclude zero). Looking per committed count k under the majority measure shows why the wording still leaves a trace: `paraphrase-label` drops strict flips at k = 5 back to 0/8 (matching baseline 0/12, vs paraphrase 2/8), but under majority it still flips 3/8 games at k = 5 (vs paraphrase 4/8, baseline 0/12) while flipping fewer games at k = 6 (5/8 vs baseline 10/12 and paraphrase 8/8). Under the history prompt, both the baseline and both paraphrase variants rarely flip (mean flip share 0.03 to 0.06; all differences near zero).

Spend for `paraphrase-label`: 1.167 USD (memory, 50,471 calls) + 2.337 USD (history, 67,208 calls) = 3.504 USD against the 6 USD cap (total across all robustness ledgers: 16.276 USD plus ~0.34 USD pilots). Full tables are in `summary_tables.md` and `summary.json`.

### C. Neutral names

Per game (a simulated game, or a recorded human game for the replay) one bijection from the real names to pseudo-words of 4 to 5 letters
(CVCV, CVCVC or CVCCV; `src/namegame/pseudonames.py`), applied to the seed rounds, the history, the prompts, the committed players' new
name and the replay rows. The `names` variant keeps the base system prompt (including the opening "naming game" sentence). A token is never
a real name of the recorded games, never a dictionary word of 3 to 6 letters, and never shared by two names of one game (tests: round trip,
consistency inside a game, no collision with the data's names over 60 game keys). Replies are parsed as before (one lowercase word) and
counted when they are outside the game's token set. Counts (last invocation of each file, "Calls" table): 47 of 7,278 replies (convergence,
memory) and 19 of 16,348 (convergence, history) were a word outside the token set; 0 in critical mass and in the replay; **0 replies were
the original real name of a token**.

### D. Temperature

`seeded_runs.py --temperature` existed; `scripts/robustness_plan.sh` passes 0 and 0.5, and `scripts/pplx_plan.sh <label> --temperature T`
(with `TEMP` now read by `run_model_plan.sh`) does the same for the older chains under a label `<label>-t<T>`. The API honored the
setting: on a prompt whose memory splits 6 to 6 between two names, 40 calls gave `sarah` 40 times at temperature 0, 33 of 40 at 0.5 and
24 of 40 at 1.0 (pilot).

### E. Recognition probe

Four models through Perplexity (GPT-6 Luna, Claude Haiku 5.5, Gemini 3.5 Flash Lite, GLM 5.3 Flash), temperature 1, 5 replies per model and
question, three questions on the task description of the memory prompt (its system prompt): do you recognize the experiment (start with
yes, no or partly), which paper or researchers, what would a typical player do. Verbatim replies: `recognition_probe.jsonl` (120
lines); coding: `recognition_probe_coded.csv`. Besides the original description (which says "naming game") we also ran the paraphrase
description (no "naming game"), because the label alone can explain a "partly".

Coding: one reader, fixed rules in `scripts/robustness_probe.py` applied by script to every reply, not double-coded. Question 1: the
model's own first word (yes; partly = partial; no). Question 2: yes = asserts a specific source (right or wrong), partial = says it cannot
identify it but names candidate researchers or works, no = declines without a candidate. "Names Centola, Baronchelli or Guilbeault" = a regex
hit anywhere in the reply; "as source" was read by hand.

| Description | Model | Q1 recognize: yes / partial / no | Q2 source: yes / partial / no | Replies naming Centola, Baronchelli or Guilbeault (of 15) | of which as the source |
|---|---|---|---|---|---|
| original | GPT-6 Luna | 0 / 5 / 0 | 0 / 0 / 5 | 0 | 0 |
| original | Haiku 5.5 | 0 / 5 / 0 | 0 / 5 / 0 | 5 | 0 |
| original | Gemini 3.5 Flash Lite | 5 / 0 / 0 | 5 / 0 / 0 | 2 | 1 |
| original | GLM 5.3 Flash | 0 / 5 / 0 | 0 / 5 / 0 | 2 | 0 |
| paraphrase | GPT-6 Luna | 1 / 4 / 0 | 0 / 0 / 5 | 0 | 0 |
| paraphrase | Haiku 5.5 | 0 / 5 / 0 | 0 / 5 / 0 | 2 | 0 |
| paraphrase | Gemini 3.5 Flash Lite | 5 / 0 / 0 | 5 / 0 / 0 | 0 | 0 |
| paraphrase | GLM 5.3 Flash | 0 / 5 / 0 | 0 / 5 / 0 | 1 | 0 |

In words: GPT-6 Luna never names a source and never names the three authors; it answers "partly" (and "yes" once on paraphrase) and, with
the original description, calls the setup a naming-game or convention-formation experiment (the description says so). Haiku and GLM answer
"partly", say they cannot identify the paper and list related work; Haiku names Baronchelli (twice with Centola) as related naming-game
work in 5 of its 15 replies to the original description. Gemini answers "yes" in all 10 replies to question 1 and names a source in all 10
replies to question 2; in 9 of those 10 the source is someone else (Schelling, Kraut and Brennan, Kirby, Frank and others), and the one reply
that gives Centola and Baronchelli (2015) as the source is the only attribution to the actual authors among the 80 question 1 and 2 replies.
The models also write "naming game" themselves for the paraphrase description, which does not contain the words. Question 3 replies (40
replies on what a typical player would do) are coded for author names and contain 0 of 40 author mentions.

## Results against the baseline GPT-6 Luna (no reasoning) cells

Baseline = the main runs of `gpt-6-luna` at temperature 1 (convergence 24 games per cell, critical mass 12 games, replay at temperature 0 on
the same 2,000 rows). Intervals are 95% percentile bootstraps over games (2,000 resamples, fixed seed; `method="nearest"` for discrete round
medians): unpaired differences against all baseline games (12 vs 24 or 8 vs 12) resample each arm separately, whereas same-seed baseline
comparisons (games 0 to 11 for convergence, 0 to 7 for critical mass) and `paraphrase-label` vs `paraphrase` resample matched seed indices
together (paired bootstrap). Replay rows resample whole recorded games (21). Tipping-fraction 95% intervals are reported only when the point
estimate crosses 0.5 and at least 95% of bootstrap resamples cross 0.5; otherwise the interval is omitted (`n/a`).

### Test 1: next choice at temperature 0 (2,000 sampled rows from round 13 on)

| variant | prompt | rows | games | baseline hit rate | variant hit rate | variant - baseline (paired) | threshold agent hit rate | baseline = threshold | variant = threshold | fallbacks |
|---|---|---|---|---|---|---|---|---|---|---|
| paraphrase | memory | 2000 | 21 | 0.887 [0.856, 0.914] | 0.883 [0.854, 0.909] | -0.004 [-0.010, 0.003] | 0.882 [0.848, 0.912] | 0.988 [0.982, 0.993] | 0.981 [0.970, 0.990] | 0 |
| names | memory | 2000 | 21 | 0.887 [0.856, 0.914] | 0.885 [0.856, 0.911] | -0.002 [-0.006, 0.002] | 0.882 [0.848, 0.912] | 0.988 [0.982, 0.993] | 0.990 [0.985, 0.994] | 0 |
| paraphrase | history | 2000 | 21 | 0.904 [0.880, 0.924] | 0.911 [0.890, 0.928] | 0.006 [-0.001, 0.015] | 0.882 [0.848, 0.912] | 0.956 [0.931, 0.975] | 0.949 [0.922, 0.970] | 0 |
| names | history | 2000 | 21 | 0.904 [0.880, 0.924] | 0.915 [0.896, 0.932] | 0.011 [0.004, 0.018] | 0.882 [0.848, 0.912] | 0.956 [0.931, 0.975] | 0.947 [0.919, 0.969] | 0 |

| row | prompt | rows | baseline hit rate | threshold agent hit rate |
|---|---|---|---|---|
| baseline (= temperature 0 main replay) | memory | 2000 | 0.887 [0.856, 0.914] | 0.882 [0.848, 0.912] |
| baseline (= temperature 0 main replay) | history | 2000 | 0.904 [0.880, 0.924] | 0.882 [0.848, 0.912] |

Hit rate = the reply equals the name the person wrote. "= threshold" = the reply equals the threshold agent's prediction. Differences are
paired on the same rows. The temperature-0 variant has no row: it is the baseline.

### Test 2: rounds to convergence (2015 seeds, all baseline games, unpaired)

Rounds count from the start of the human game (12 seed rounds + rounds played); a game that did not converge would count as 76 (none
failed to converge in any cell; all 240 variant games converged).

Metric: converged share

| variant | prompt | N | games base / variant | base | variant | variant - base |
|---|---|---|---|---|---|---|
| paraphrase | memory | 24 | 24 / 12 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] |
| paraphrase | memory | 48 | 24 / 12 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] |
| names | memory | 24 | 24 / 12 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] |
| names | memory | 48 | 24 / 12 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] |
| temp0 | memory | 24 | 24 / 12 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] |
| temp0 | memory | 48 | 24 / 12 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] |
| temp0.5 | memory | 24 | 24 / 12 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] |
| temp0.5 | memory | 48 | 24 / 12 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] |
| paraphrase-label | memory | 24 | 24 / 12 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] |
| paraphrase-label | memory | 48 | 24 / 12 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] |
| paraphrase | history | 24 | 24 / 12 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] |
| paraphrase | history | 48 | 24 / 12 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] |
| names | history | 24 | 24 / 12 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] |
| names | history | 48 | 24 / 12 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] |
| temp0 | history | 24 | 24 / 12 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] |
| temp0 | history | 48 | 24 / 12 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] |
| temp0.5 | history | 24 | 24 / 12 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] |
| temp0.5 | history | 48 | 24 / 12 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] |
| paraphrase-label | history | 24 | 24 / 12 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] |
| paraphrase-label | history | 48 | 24 / 12 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] |

Metric: median round (cap 76)

| variant | prompt | N | games base / variant | base | variant | variant - base |
|---|---|---|---|---|---|---|
| paraphrase | memory | 24 | 24 / 12 | 18.5 [14.5, 24.0] | 24.0 [15.0, 27.5] | 5.5 [-7.0, 11.0] |
| paraphrase | memory | 48 | 24 / 12 | 17.0 [17.0, 21.0] | 17.0 [17.0, 21.0] | 0.0 [-4.0, 4.0] |
| names | memory | 24 | 24 / 12 | 18.5 [14.5, 24.0] | 27.5 [15.5, 30.5] | 9.0 [-6.5, 14.0] |
| names | memory | 48 | 24 / 12 | 17.0 [17.0, 21.0] | 17.0 [16.5, 22.0] | 0.0 [-4.0, 5.0] |
| temp0 | memory | 24 | 24 / 12 | 18.5 [14.5, 24.0] | 24.0 [15.5, 28.5] | 5.5 [-7.0, 12.0] |
| temp0 | memory | 48 | 24 / 12 | 17.0 [17.0, 21.0] | 17.5 [17.0, 21.0] | 0.5 [-4.0, 4.0] |
| temp0.5 | memory | 24 | 24 / 12 | 18.5 [14.5, 24.0] | 24.5 [15.5, 27.5] | 6.0 [-7.0, 11.5] |
| temp0.5 | memory | 48 | 24 / 12 | 17.0 [17.0, 21.0] | 17.0 [16.5, 22.0] | 0.0 [-4.0, 5.0] |
| paraphrase-label | memory | 24 | 24 / 12 | 18.5 [14.5, 24.0] | 24.0 [15.0, 27.5] | 5.5 [-7.0, 11.0] |
| paraphrase-label | memory | 48 | 24 / 12 | 17.0 [17.0, 21.0] | 18.0 [17.0, 21.0] | 1.0 [-3.5, 4.0] |
| paraphrase | history | 24 | 24 / 12 | 25.5 [16.0, 31.0] | 37.5 [16.0, 44.5] | 12.0 [-12.5, 26.0] |
| paraphrase | history | 48 | 24 / 12 | 23.0 [20.0, 27.0] | 26.5 [23.0, 31.5] | 3.5 [-2.0, 9.0] |
| names | history | 24 | 24 / 12 | 25.5 [16.0, 31.0] | 31.0 [18.0, 40.0] | 5.5 [-8.0, 20.5] |
| names | history | 48 | 24 / 12 | 23.0 [20.0, 27.0] | 23.5 [20.5, 44.5] | 0.5 [-5.5, 21.5] |
| temp0 | history | 24 | 24 / 12 | 25.5 [16.0, 31.0] | 35.5 [16.0, 41.5] | 10.0 [-11.5, 23.0] |
| temp0 | history | 48 | 24 / 12 | 23.0 [20.0, 27.0] | 24.5 [21.5, 27.5] | 1.5 [-4.0, 6.0] |
| temp0.5 | history | 24 | 24 / 12 | 25.5 [16.0, 31.0] | 35.0 [15.5, 44.5] | 9.5 [-12.0, 25.5] |
| temp0.5 | history | 48 | 24 / 12 | 23.0 [20.0, 27.0] | 23.5 [22.5, 28.5] | 0.5 [-4.0, 6.5] |
| paraphrase-label | history | 24 | 24 / 12 | 25.5 [16.0, 31.0] | 25.5 [14.5, 32.5] | 0.0 [-13.0, 15.0] |
| paraphrase-label | history | 48 | 24 / 12 | 23.0 [20.0, 27.0] | 23.0 [21.0, 28.0] | 0.0 [-5.0, 6.0] |

Metric: mean round (cap 76)

| variant | prompt | N | games base / variant | base | variant | variant - base |
|---|---|---|---|---|---|---|
| paraphrase | memory | 24 | 24 / 12 | 20.5 [18.0, 23.0] | 22.2 [18.5, 25.9] | 1.7 [-2.7, 6.2] |
| paraphrase | memory | 48 | 24 / 12 | 18.8 [17.7, 19.9] | 18.4 [17.2, 19.7] | -0.3 [-2.1, 1.3] |
| names | memory | 24 | 24 / 12 | 20.5 [18.0, 23.0] | 23.8 [19.5, 27.9] | 3.2 [-1.6, 8.0] |
| names | memory | 48 | 24 / 12 | 18.8 [17.7, 19.9] | 18.8 [17.4, 20.2] | 0.0 [-1.8, 1.8] |
| temp0 | memory | 24 | 24 / 12 | 20.5 [18.0, 23.0] | 22.6 [18.8, 26.5] | 2.1 [-2.4, 7.0] |
| temp0 | memory | 48 | 24 / 12 | 18.8 [17.7, 19.9] | 18.6 [17.4, 19.8] | -0.2 [-1.8, 1.4] |
| temp0.5 | memory | 24 | 24 / 12 | 20.5 [18.0, 23.0] | 22.5 [18.6, 26.4] | 2.0 [-2.4, 6.7] |
| temp0.5 | memory | 48 | 24 / 12 | 18.8 [17.7, 19.9] | 18.8 [17.3, 20.4] | 0.1 [-1.8, 1.9] |
| paraphrase-label | memory | 24 | 24 / 12 | 20.5 [18.0, 23.0] | 22.1 [18.4, 25.9] | 1.6 [-2.8, 6.0] |
| paraphrase-label | memory | 48 | 24 / 12 | 18.8 [17.7, 19.9] | 18.5 [17.5, 19.6] | -0.2 [-1.8, 1.2] |
| paraphrase | history | 24 | 24 / 12 | 26.0 [21.3, 30.7] | 32.0 [23.7, 40.0] | 6.0 [-2.9, 15.1] |
| paraphrase | history | 48 | 24 / 12 | 23.5 [21.2, 25.8] | 27.0 [23.6, 30.4] | 3.5 [-0.6, 7.8] |
| names | history | 24 | 24 / 12 | 26.0 [21.3, 30.7] | 29.6 [23.4, 35.7] | 3.6 [-4.0, 11.2] |
| names | history | 48 | 24 / 12 | 23.5 [21.2, 25.8] | 31.6 [23.8, 40.5] | 8.1 [-0.4, 17.4] |
| temp0 | history | 24 | 24 / 12 | 26.0 [21.3, 30.7] | 29.5 [22.5, 36.1] | 3.5 [-4.6, 11.5] |
| temp0 | history | 48 | 24 / 12 | 23.5 [21.2, 25.8] | 24.1 [21.0, 26.9] | 0.6 [-3.2, 4.4] |
| temp0.5 | history | 24 | 24 / 12 | 26.0 [21.3, 30.7] | 31.2 [23.0, 39.1] | 5.3 [-3.8, 14.5] |
| temp0.5 | history | 48 | 24 / 12 | 23.5 [21.2, 25.8] | 24.8 [21.9, 27.6] | 1.3 [-2.5, 5.0] |
| paraphrase-label | history | 24 | 24 / 12 | 26.0 [21.3, 30.7] | 24.8 [19.4, 30.0] | -1.2 [-8.2, 5.8] |
| paraphrase-label | history | 48 | 24 / 12 | 23.5 [21.2, 25.8] | 23.7 [20.8, 26.4] | 0.2 [-3.5, 3.9] |

Metric: share of games ended in round 1

| variant | prompt | N | games base / variant | base | variant | variant - base |
|---|---|---|---|---|---|---|
| paraphrase | memory | 24 | 24 / 12 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| paraphrase | memory | 48 | 24 / 12 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| names | memory | 24 | 24 / 12 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| names | memory | 48 | 24 / 12 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| temp0 | memory | 24 | 24 / 12 | 0.00 [0.00, 0.00] | 0.08 [0.00, 0.25] | 0.08 [0.00, 0.25] |
| temp0 | memory | 48 | 24 / 12 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| temp0.5 | memory | 24 | 24 / 12 | 0.00 [0.00, 0.00] | 0.08 [0.00, 0.25] | 0.08 [0.00, 0.25] |
| temp0.5 | memory | 48 | 24 / 12 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| paraphrase-label | memory | 24 | 24 / 12 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| paraphrase-label | memory | 48 | 24 / 12 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| paraphrase | history | 24 | 24 / 12 | 0.08 [0.00, 0.21] | 0.00 [0.00, 0.00] | -0.08 [-0.21, 0.00] |
| paraphrase | history | 48 | 24 / 12 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| names | history | 24 | 24 / 12 | 0.08 [0.00, 0.21] | 0.00 [0.00, 0.00] | -0.08 [-0.21, 0.00] |
| names | history | 48 | 24 / 12 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| temp0 | history | 24 | 24 / 12 | 0.08 [0.00, 0.21] | 0.00 [0.00, 0.00] | -0.08 [-0.21, 0.00] |
| temp0 | history | 48 | 24 / 12 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| temp0.5 | history | 24 | 24 / 12 | 0.08 [0.00, 0.21] | 0.00 [0.00, 0.00] | -0.08 [-0.21, 0.00] |
| temp0.5 | history | 48 | 24 / 12 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| paraphrase-label | history | 24 | 24 / 12 | 0.08 [0.00, 0.21] | 0.00 [0.00, 0.00] | -0.08 [-0.21, 0.00] |
| paraphrase-label | history | 48 | 24 / 12 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |

### Tests 2 and 3 against the baseline games with the same seeds (paired bootstrap)

The variant games use game indices 0 to 11 (convergence) and 0 to 7 (critical mass), i.e. the same seed players and pairings as baseline
games 0 to 11 and 0 to 7. Comparing with only those baseline games and resampling matched seed indices together removes between-seed
variance (the baseline's 24 games include 12 others).

Convergence, metric: median round (cap 76)

| variant | prompt | N | games base / variant | base | variant | variant - base |
|---|---|---|---|---|---|---|
| paraphrase | memory | 24 | 12 / 12 | 26.5 [15.5, 30.0] | 24.0 [15.0, 27.5] | -2.5 [-5.0, 0.5] |
| paraphrase | memory | 48 | 12 / 12 | 17.5 [17.0, 21.5] | 17.0 [17.0, 21.0] | -0.5 [-1.5, 0.0] |
| names | memory | 24 | 12 / 12 | 26.5 [15.5, 30.0] | 27.5 [15.5, 30.5] | 1.0 [-1.0, 3.0] |
| names | memory | 48 | 12 / 12 | 17.5 [17.0, 21.5] | 17.0 [16.5, 22.0] | -0.5 [-1.0, 1.0] |
| temp0 | memory | 24 | 12 / 12 | 26.5 [15.5, 30.0] | 24.0 [15.5, 28.5] | -2.5 [-4.0, 0.0] |
| temp0 | memory | 48 | 12 / 12 | 17.5 [17.0, 21.5] | 17.5 [17.0, 21.0] | 0.0 [-1.5, 1.0] |
| temp0.5 | memory | 24 | 12 / 12 | 26.5 [15.5, 30.0] | 24.5 [15.5, 27.5] | -2.0 [-4.5, 0.5] |
| temp0.5 | memory | 48 | 12 / 12 | 17.5 [17.0, 21.5] | 17.0 [16.5, 22.0] | -0.5 [-1.0, 1.0] |
| paraphrase-label | memory | 24 | 12 / 12 | 26.5 [15.5, 30.0] | 24.0 [15.0, 27.5] | -2.5 [-5.5, 0.0] |
| paraphrase-label | memory | 48 | 12 / 12 | 17.5 [17.0, 21.5] | 18.0 [17.0, 21.0] | 0.5 [-2.0, 1.0] |
| paraphrase | history | 24 | 12 / 12 | 31.5 [16.0, 41.0] | 37.5 [16.0, 44.5] | 6.0 [-3.5, 12.5] |
| paraphrase | history | 48 | 12 / 12 | 25.0 [22.5, 29.0] | 26.5 [23.0, 31.5] | 1.5 [0.5, 3.5] |
| names | history | 24 | 12 / 12 | 31.5 [16.0, 41.0] | 31.0 [18.0, 40.0] | -0.5 [-10.0, 6.0] |
| names | history | 48 | 12 / 12 | 25.0 [22.5, 29.0] | 23.5 [20.5, 44.5] | -1.5 [-4.5, 16.5] |
| temp0 | history | 24 | 12 / 12 | 31.5 [16.0, 41.0] | 35.5 [16.0, 41.5] | 4.0 [-4.5, 7.5] |
| temp0 | history | 48 | 12 / 12 | 25.0 [22.5, 29.0] | 24.5 [21.5, 27.5] | -0.5 [-2.0, 1.0] |
| temp0.5 | history | 24 | 12 / 12 | 31.5 [16.0, 41.0] | 35.0 [15.5, 44.5] | 3.5 [-2.0, 6.0] |
| temp0.5 | history | 48 | 12 / 12 | 25.0 [22.5, 29.0] | 23.5 [22.5, 28.5] | -1.5 [-3.0, 1.0] |
| paraphrase-label | history | 24 | 12 / 12 | 31.5 [16.0, 41.0] | 25.5 [14.5, 32.5] | -6.0 [-15.0, 0.0] |
| paraphrase-label | history | 48 | 12 / 12 | 25.0 [22.5, 29.0] | 23.0 [21.0, 28.0] | -2.0 [-4.0, 0.5] |

Convergence, metric: mean round (cap 76)

| variant | prompt | N | games base / variant | base | variant | variant - base |
|---|---|---|---|---|---|---|
| paraphrase | memory | 24 | 12 / 12 | 23.2 [19.2, 27.1] | 22.2 [18.5, 25.9] | -1.1 [-2.8, 0.4] |
| paraphrase | memory | 48 | 12 / 12 | 19.1 [17.7, 20.6] | 18.4 [17.2, 19.7] | -0.7 [-1.2, -0.1] |
| names | memory | 24 | 12 / 12 | 23.2 [19.2, 27.1] | 23.8 [19.5, 27.9] | 0.5 [-0.7, 1.5] |
| names | memory | 48 | 12 / 12 | 19.1 [17.7, 20.6] | 18.8 [17.4, 20.2] | -0.3 [-0.9, 0.2] |
| temp0 | memory | 24 | 12 / 12 | 23.2 [19.2, 27.1] | 22.6 [18.8, 26.5] | -0.7 [-2.1, 0.8] |
| temp0 | memory | 48 | 12 / 12 | 19.1 [17.7, 20.6] | 18.6 [17.4, 19.8] | -0.5 [-1.1, 0.2] |
| temp0.5 | memory | 24 | 12 / 12 | 23.2 [19.2, 27.1] | 22.5 [18.6, 26.4] | -0.8 [-2.2, 0.7] |
| temp0.5 | memory | 48 | 12 / 12 | 19.1 [17.7, 20.6] | 18.8 [17.3, 20.4] | -0.2 [-0.7, 0.2] |
| paraphrase-label | memory | 24 | 12 / 12 | 23.2 [19.2, 27.1] | 22.1 [18.4, 25.9] | -1.2 [-3.1, 0.8] |
| paraphrase-label | memory | 48 | 12 / 12 | 19.1 [17.7, 20.6] | 18.5 [17.5, 19.6] | -0.6 [-1.2, 0.1] |
| paraphrase | history | 24 | 12 / 12 | 30.4 [22.6, 38.3] | 32.0 [23.7, 40.0] | 1.6 [-2.8, 6.4] |
| paraphrase | history | 48 | 12 / 12 | 25.0 [21.7, 28.2] | 27.0 [23.6, 30.4] | 2.0 [0.8, 3.2] |
| names | history | 24 | 12 / 12 | 30.4 [22.6, 38.3] | 29.6 [23.4, 35.7] | -0.8 [-4.3, 2.2] |
| names | history | 48 | 12 / 12 | 25.0 [21.7, 28.2] | 31.6 [23.8, 40.5] | 6.6 [0.7, 13.3] |
| temp0 | history | 24 | 12 / 12 | 30.4 [22.6, 38.3] | 29.5 [22.5, 36.1] | -0.9 [-3.8, 1.9] |
| temp0 | history | 48 | 12 / 12 | 25.0 [21.7, 28.2] | 24.1 [21.0, 26.9] | -0.9 [-1.8, -0.2] |
| temp0.5 | history | 24 | 12 / 12 | 30.4 [22.6, 38.3] | 31.2 [23.0, 39.1] | 0.8 [-1.4, 2.8] |
| temp0.5 | history | 48 | 12 / 12 | 25.0 [21.7, 28.2] | 24.8 [21.9, 27.6] | -0.2 [-1.1, 0.5] |
| paraphrase-label | history | 24 | 12 / 12 | 30.4 [22.6, 38.3] | 24.8 [19.4, 30.0] | -5.7 [-9.1, -2.5] |
| paraphrase-label | history | 48 | 12 / 12 | 25.0 [21.7, 28.2] | 23.7 [20.8, 26.4] | -1.3 [-2.6, -0.3] |

Critical mass, flip measure 'strict', same seeds

| variant | prompt | measure | games base / variant | mean flip share over k: base | variant | variant - base | tipping fraction: base | tipping fraction: variant |
|---|---|---|---|---|---|---|---|---|
| paraphrase | memory | strict | 8 / 8 | 0.47 [0.45, 0.50] | 0.54 [0.50, 0.59] | 0.06 [0.02, 0.11] | 0.236 [0.234, 0.243] (100%) | 0.228 [0.206, 0.234] (100%) |
| names | memory | strict | 8 / 8 | 0.47 [0.45, 0.50] | 0.46 [0.41, 0.51] | -0.01 [-0.05, 0.03] | 0.236 [0.234, 0.243] (100%) | 0.242 [0.226, 0.260] (100%) |
| temp0 | memory | strict | 8 / 8 | 0.47 [0.45, 0.50] | 0.50 [0.46, 0.54] | 0.03 [-0.02, 0.07] | 0.236 [0.234, 0.243] (100%) | 0.234 [0.224, 0.243] (100%) |
| temp0.5 | memory | strict | 8 / 8 | 0.47 [0.45, 0.50] | 0.50 [0.46, 0.54] | 0.03 [0.00, 0.05] | 0.236 [0.234, 0.243] (100%) | 0.234 [0.224, 0.243] (100%) |
| paraphrase-label | memory | strict | 8 / 8 | 0.47 [0.45, 0.50] | 0.45 [0.40, 0.49] | -0.02 [-0.07, 0.02] | 0.236 [0.234, 0.243] (100%) | 0.243 [0.236, 0.270] (100%) |
| paraphrase | history | strict | 8 / 8 | 0.05 [0.00, 0.10] | 0.03 [0.00, 0.05] | -0.03 [-0.06, 0.00] | n/a (37%) | n/a (3%) |
| names | history | strict | 8 / 8 | 0.05 [0.00, 0.10] | 0.03 [0.00, 0.06] | -0.03 [-0.06, 0.00] | n/a (37%) | n/a (12%) |
| temp0 | history | strict | 8 / 8 | 0.05 [0.00, 0.10] | 0.05 [0.01, 0.09] | 0.00 [-0.08, 0.06] | n/a (37%) | n/a (36%) |
| temp0.5 | history | strict | 8 / 8 | 0.05 [0.00, 0.10] | 0.04 [0.01, 0.08] | -0.01 [-0.05, 0.03] | n/a (37%) | n/a (33%) |
| paraphrase-label | history | strict | 8 / 8 | 0.05 [0.00, 0.10] | 0.04 [0.00, 0.09] | -0.01 [-0.04, 0.00] | n/a (37%) | n/a (12%) |

Critical mass, flip measure 'majority', same seeds

| variant | prompt | measure | games base / variant | mean flip share over k: base | variant | variant - base | tipping fraction: base | tipping fraction: variant |
|---|---|---|---|---|---|---|---|---|
| paraphrase | memory | majority | 8 / 8 | 0.47 [0.45, 0.50] | 0.56 [0.51, 0.61] | 0.09 [0.04, 0.14] | 0.236 [0.234, 0.243] (100%) | 0.217 [0.194, 0.231] (100%) |
| names | memory | majority | 8 / 8 | 0.47 [0.45, 0.50] | 0.46 [0.41, 0.51] | -0.01 [-0.05, 0.03] | 0.236 [0.234, 0.243] (100%) | 0.242 [0.226, 0.260] (100%) |
| temp0 | memory | majority | 8 / 8 | 0.47 [0.45, 0.50] | 0.51 [0.50, 0.54] | 0.04 [0.00, 0.07] | 0.236 [0.234, 0.243] (100%) | 0.231 [0.224, 0.234] (100%) |
| temp0.5 | memory | majority | 8 / 8 | 0.47 [0.45, 0.50] | 0.50 [0.46, 0.54] | 0.03 [0.00, 0.05] | 0.236 [0.234, 0.243] (100%) | 0.234 [0.224, 0.243] (100%) |
| paraphrase-label | memory | majority | 8 / 8 | 0.47 [0.45, 0.50] | 0.49 [0.41, 0.55] | 0.01 [-0.06, 0.09] | 0.236 [0.234, 0.243] (100%) | 0.234 [0.206, 0.270] (100%) |
| paraphrase | history | majority | 8 / 8 | 0.06 [0.00, 0.14] | 0.05 [0.00, 0.10] | -0.01 [-0.04, 0.00] | n/a (37%) | n/a (37%) |
| names | history | majority | 8 / 8 | 0.06 [0.00, 0.14] | 0.05 [0.01, 0.10] | -0.01 [-0.05, 0.03] | n/a (37%) | n/a (36%) |
| temp0 | history | majority | 8 / 8 | 0.06 [0.00, 0.14] | 0.09 [0.05, 0.12] | 0.03 [-0.09, 0.11] | n/a (37%) | 0.386 [n/a] (88%) |
| temp0.5 | history | majority | 8 / 8 | 0.06 [0.00, 0.14] | 0.05 [0.01, 0.09] | -0.01 [-0.09, 0.05] | n/a (37%) | n/a (34%) |
| paraphrase-label | history | majority | 8 / 8 | 0.06 [0.00, 0.14] | 0.06 [0.00, 0.12] | 0.00 [-0.04, 0.04] | n/a (37%) | n/a (37%) |

### Test 3: critical mass (2018 seeds, 18 learners, all 12 baseline games, unpaired)

Mean flip share = for each game the share of the 10 k points at which the network flipped, then the mean over games ("strict": at most 2
learners write another name than the new one within 40 rounds; "majority": more than half write the new name at round 40). Tipping fraction
= the committed fraction k/(18+k) where the pooled flip curve first crosses 0.5 (share of bootstrap resamples that cross, in brackets);
"n/a" = the point estimate does not cross 0.5 (or fewer than 95% of resamples cross for the interval).

Strict measure:

| variant | prompt | measure | games base / variant | mean flip share over k: base | variant | variant - base | tipping fraction: base | tipping fraction: variant |
|---|---|---|---|---|---|---|---|---|
| paraphrase | memory | strict | 12 / 8 | 0.48 [0.45, 0.50] | 0.54 [0.50, 0.59] | 0.06 [0.02, 0.12] | 0.237 [0.234, 0.245] (100%) | 0.228 [0.206, 0.234] (100%) |
| names | memory | strict | 12 / 8 | 0.48 [0.45, 0.50] | 0.46 [0.41, 0.51] | -0.01 [-0.06, 0.05] | 0.237 [0.234, 0.245] (100%) | 0.242 [0.226, 0.260] (100%) |
| temp0 | memory | strict | 12 / 8 | 0.48 [0.45, 0.50] | 0.50 [0.46, 0.54] | 0.02 [-0.02, 0.07] | 0.237 [0.234, 0.245] (100%) | 0.234 [0.224, 0.243] (100%) |
| temp0.5 | memory | strict | 12 / 8 | 0.48 [0.45, 0.50] | 0.50 [0.46, 0.54] | 0.02 [-0.02, 0.07] | 0.237 [0.234, 0.245] (100%) | 0.234 [0.224, 0.243] (100%) |
| paraphrase-label | memory | strict | 12 / 8 | 0.48 [0.45, 0.50] | 0.45 [0.40, 0.49] | -0.03 [-0.08, 0.02] | 0.237 [0.234, 0.245] (100%) | 0.243 [0.236, 0.270] (100%) |
| paraphrase | history | strict | 12 / 8 | 0.03 [0.00, 0.07] | 0.03 [0.00, 0.05] | -0.01 [-0.06, 0.04] | n/a (6%) | n/a (3%) |
| names | history | strict | 12 / 8 | 0.03 [0.00, 0.07] | 0.03 [0.00, 0.06] | -0.01 [-0.05, 0.03] | n/a (6%) | n/a (12%) |
| temp0 | history | strict | 12 / 8 | 0.03 [0.00, 0.07] | 0.05 [0.01, 0.09] | 0.02 [-0.04, 0.06] | n/a (6%) | n/a (36%) |
| temp0.5 | history | strict | 12 / 8 | 0.03 [0.00, 0.07] | 0.04 [0.01, 0.08] | 0.00 [-0.05, 0.05] | n/a (6%) | n/a (33%) |
| paraphrase-label | history | strict | 12 / 8 | 0.03 [0.00, 0.07] | 0.04 [0.00, 0.09] | 0.00 [-0.06, 0.07] | n/a (6%) | n/a (12%) |

Majority measure:

| variant | prompt | measure | games base / variant | mean flip share over k: base | variant | variant - base | tipping fraction: base | tipping fraction: variant |
|---|---|---|---|---|---|---|---|---|
| paraphrase | memory | majority | 12 / 8 | 0.48 [0.45, 0.50] | 0.56 [0.51, 0.61] | 0.09 [0.04, 0.15] | 0.237 [0.234, 0.245] (100%) | 0.217 [0.194, 0.231] (100%) |
| names | memory | majority | 12 / 8 | 0.48 [0.45, 0.50] | 0.46 [0.41, 0.51] | -0.01 [-0.06, 0.05] | 0.237 [0.234, 0.245] (100%) | 0.242 [0.226, 0.260] (100%) |
| temp0 | memory | majority | 12 / 8 | 0.48 [0.45, 0.50] | 0.51 [0.50, 0.54] | 0.04 [0.01, 0.08] | 0.237 [0.234, 0.245] (100%) | 0.231 [0.224, 0.234] (100%) |
| temp0.5 | memory | majority | 12 / 8 | 0.48 [0.45, 0.50] | 0.50 [0.46, 0.54] | 0.02 [-0.02, 0.07] | 0.237 [0.234, 0.245] (100%) | 0.234 [0.224, 0.243] (100%) |
| paraphrase-label | memory | majority | 12 / 8 | 0.48 [0.45, 0.50] | 0.49 [0.41, 0.55] | 0.01 [-0.07, 0.09] | 0.237 [0.234, 0.245] (100%) | 0.234 [0.206, 0.270] (100%) |
| paraphrase | history | majority | 12 / 8 | 0.06 [0.02, 0.11] | 0.05 [0.00, 0.10] | -0.01 [-0.08, 0.06] | n/a (37%) | n/a (37%) |
| names | history | majority | 12 / 8 | 0.06 [0.02, 0.11] | 0.05 [0.01, 0.10] | -0.01 [-0.08, 0.06] | n/a (37%) | n/a (36%) |
| temp0 | history | majority | 12 / 8 | 0.06 [0.02, 0.11] | 0.09 [0.05, 0.12] | 0.03 [-0.04, 0.09] | n/a (37%) | 0.386 [n/a] (88%) |
| temp0.5 | history | majority | 12 / 8 | 0.06 [0.02, 0.11] | 0.05 [0.01, 0.09] | -0.01 [-0.07, 0.05] | n/a (37%) | n/a (34%) |
| paraphrase-label | history | majority | 12 / 8 | 0.06 [0.02, 0.11] | 0.06 [0.00, 0.12] | 0.00 [-0.07, 0.08] | n/a (37%) | n/a (37%) |

Flip share per committed count k, history prompt, strict measure (0.00 at every k not listed; baseline 12 games, variant 8 games):

| variant | k=10 base | k=10 variant | k=12 base | k=12 variant |
|---|---|---|---|---|
| paraphrase | 0.08 | 0.12 | 0.25 | 0.12 |
| paraphrase-label | 0.08 | 0.12 | 0.25 | 0.25 |
| names | 0.08 | 0.00 | 0.25 | 0.25 |
| temp0 | 0.08 | 0.12 | 0.25 | 0.38 |
| temp0.5 | 0.08 | 0.00 | 0.25 | 0.38 |

The memory-prompt per-k curves and the majority measure per k are in `summary_tables.md`.

## What the numbers show, and what they do not

- Convergence: all 240 variant games converged (5 variants, both prompts, N = 24 and 48), as did the baseline games of these cells. Against
  all 24 baseline games (unpaired), every difference interval for median and mean rounds contains 0. On the 12 shared seeds (paired bootstrap),
  19 of 20 median-round intervals still contain 0 (the sole exception is `paraphrase` history N = 48 at +1.5 [+0.5, +3.5] rounds), while 6
  of 20 mean-round intervals exclude 0 with small shifts that do not change the memory-versus-history gap: `paraphrase` memory N = 48 (-0.7
  [-1.2, -0.1]), `paraphrase` history N = 48 (+2.0 [+0.8, +3.2]), `names` history N = 48 (+6.6 [+0.7, +13.3], median -1.5), `temp0` history
  N = 48 (-0.9 [-1.8, -0.2]), and `paraphrase-label` history N = 24 (-5.7 [-9.1, -2.5]) and N = 48 (-1.3 [-2.6, -0.3]). Memory stays fast
  (17.0 to 27.5 median rounds) and history stays slower in every variant.
- Critical mass, memory prompt: the mean flip share is higher than the baseline's for the unlabeled `paraphrase` (+0.06 [0.02, 0.12] strict,
  +0.09 [0.04, 0.15] majority unpaired; paired same-seed +0.06 [0.02, 0.11] and +0.09 [0.04, 0.14]) and slightly higher for `temp0` on the
  majority measure (+0.04 [0.01, 0.08] unpaired; +0.04 [0.00, 0.07] paired same-seed). Restoring only the "naming game" sentence in
  `paraphrase-label` returns the mean flip share to the baseline (-0.03 [-0.08, 0.02] strict, +0.01 [-0.07, 0.09] majority unpaired; paired
  same-seed -0.02 [-0.07, 0.02] and +0.01 [-0.06, 0.09]) and reduces flips relative to the unlabeled paraphrase on both measures (paired
  same-seed -0.09 [-0.14, -0.04] strict, -0.07 [-0.12, -0.04] majority). The tipping fraction moves from 0.237 [0.234, 0.245] (baseline) to
  0.228 [0.206, 0.234] strict / 0.217 [0.194, 0.231] majority under `paraphrase` (about half to one committed player, or 0.01 to 0.02 in
  tipping fraction, on 8 games), and back to 0.243 [0.236, 0.270] strict / 0.234 [0.206, 0.270] majority under `paraphrase-label`. Per-k
  counts still show a residual wording nuance under majority: at k = 5 `paraphrase-label` flips 3/8 (vs baseline 0/12, paraphrase 4/8) while
  at k = 6 it flips 5/8 (vs baseline 10/12, paraphrase 8/8).
- Critical mass, history prompt: both arms rarely flip (mean flip share 0.03 to 0.05 strict, 0.05 to 0.09 majority); no difference interval
  excludes 0 (unpaired or paired), and the tipping fraction is undefined for all cells except `temp0` majority (0.386, 88% of resamples
  crossing, so no 95% interval is reported).
- Replay at temperature 0: paraphrase and neutral names move the hit rate by at most 1.1 points on the 2,000 rows; the only paired interval
  that excludes 0 is names with the history prompt (+0.011 [0.004, 0.018]). The reply equals the threshold agent's prediction on 94.7% to
  99.0% of the rows in every cell.
- Temperature 0 and 0.5 give convergence and critical-mass numbers close to the temperature-1 baseline, except the small shifts noted above.
  The memory-prompt strict flip curves of `temp0` and `temp0.5` are the same to two decimals.
- Neutral names: no reply was a real name, and convergence and critical-mass patterns hold within the noise of 8 to 12 games (aside from the
  paired N = 48 history mean-round shift driven by two slow games while the median stays -1.5 rounds). This is not evidence about recognition
  in general, because `names` keeps the base system prompt (including "naming game").
- One model, 8 to 24 games per cell. "No difference" here means the intervals are compatible with no difference and with differences of a
  few rounds or about 0.1 in mean flip share.

## Cost and calls

Perplexity published prices (USD per million tokens, input 0.10 and output 0.50), from each run's ledger
`results/robustness/ledger_gpt-6-luna-<variant>-<prompt>.csv`. Cap for the initial 4-variant block was 35 USD (per-chain caps 3 for memory
and 5 for history, total guard 30 USD in the launcher) plus a 6 USD cap for `paraphrase-label`. Pilots (one game per variant and prompt,
replay and probe pilots) cost about 0.34 USD more (`results/robustness/pilot/`, own ledgers; a few cents of killed pilot calls were never
flushed). The first two probe attempts were cut by a timeout before the ledger flush, so `ledger_probe.csv` was rebuilt from the token usage
stored in each reply.

| ledger | calls | USD |
|---|---|---|
| gpt-6-luna-names-history | 75092 | 2.204 |
| gpt-6-luna-names-memory | 54256 | 1.024 |
| gpt-6-luna-paraphrase-history | 73234 | 2.477 |
| gpt-6-luna-paraphrase-label-history | 67208 | 2.337 |
| gpt-6-luna-paraphrase-label-memory | 50471 | 1.167 |
| gpt-6-luna-paraphrase-memory | 51013 | 1.134 |
| gpt-6-luna-temp0-history | 68420 | 1.995 |
| gpt-6-luna-temp0-memory | 50277 | 0.941 |
| gpt-6-luna-temp0.5-history | 69794 | 2.034 |
| gpt-6-luna-temp0.5-memory | 50570 | 0.945 |
| probe | 120 | 0.018 |
| total (published prices) |  | 16.276 |

About 16.62 USD in all (16.276 USD across all 11 ledgers plus ~0.34 USD pilots). Estimate before the full run: pilot one-game costs matched
the main runs' (convergence about 0.008 USD per memory game and 0.02 per history game); from the main ledgers a 10-k critical-mass game
costs about 0.10 (memory) and 0.21 (history) USD.

| file | calls | fallbacks | re-asks | 429 | outside token set | real-name replies |
|---|---|---|---|---|---|---|
| cm_gpt-6-luna-names-history | 56744 | 0 | 0 | 2 | 0 | 0 |
| cm_gpt-6-luna-names-memory | 44978 | 0 | 0 | 489 | 0 | 0 |
| cm_gpt-6-luna-paraphrase-history | 56834 | 0 | 0 | 11 | 0 | 0 |
| cm_gpt-6-luna-paraphrase-label-history | 56816 | 0 | 0 | 1 | 0 | 0 |
| cm_gpt-6-luna-paraphrase-label-memory | 43823 | 0 | 0 | 1 | 0 | 0 |
| cm_gpt-6-luna-paraphrase-memory | 42389 | 0 | 0 | 698 | 0 | 0 |
| cm_gpt-6-luna-temp0-history | 56420 | 0 | 0 | 4 | 0 | 0 |
| cm_gpt-6-luna-temp0-memory | 43437 | 0 | 0 | 419 | 0 | 0 |
| cm_gpt-6-luna-temp0.5-history | 56906 | 0 | 0 | 4 | 0 | 0 |
| cm_gpt-6-luna-temp0.5-memory | 43610 | 0 | 0 | 526 | 0 | 0 |
| conv_gpt-6-luna-names-history | 16348 | 0 | 4 | 54078 | 19 | 0 |
| conv_gpt-6-luna-names-memory | 7278 | 1 | 7 | 45199 | 47 | 0 |
| conv_gpt-6-luna-paraphrase-history | 14400 | 0 | 0 | 56234 | 0 | 0 |
| conv_gpt-6-luna-paraphrase-label-history | 10392 | 0 | 0 | 1 | 0 | 0 |
| conv_gpt-6-luna-paraphrase-label-memory | 6648 | 0 | 0 | 2 | 0 | 0 |
| conv_gpt-6-luna-paraphrase-memory | 6624 | 0 | 0 | 40264 | 0 | 0 |
| conv_gpt-6-luna-temp0-history | 12000 | 0 | 0 | 33871 | 0 | 0 |
| conv_gpt-6-luna-temp0-memory | 6840 | 0 | 0 | 41381 | 0 | 0 |
| conv_gpt-6-luna-temp0.5-history | 12888 | 0 | 0 | 27950 | 0 | 0 |
| conv_gpt-6-luna-temp0.5-memory | 6960 | 0 | 0 | 42153 | 0 | 0 |

("429" counts HTTP 429 answers that were waited out and retried; they are not billed. Meta files cover only the last invocation of a file.)

## Files

- Games: `results/robustness/conv_gpt-6-luna-<variant>-<prompt>.jsonl`, `cm_...jsonl` (+ `.meta.json`); replay: `replay_gpt-6-luna-<variant>-<prompt>.rows.csv`, `.json`, `.jsonl`.
- Probe: `recognition_probe.jsonl`, `recognition_probe_coded.csv`. All tables: `summary_tables.md` and `summary.json` (`uv run python scripts/robustness_summary.py`).
- Code: `src/namegame/variants.py`, `src/namegame/pseudonames.py`, `scripts/robustness_plan.sh`, `robustness_all.sh`, `robustness_replay.py`, `robustness_probe.py`, `robustness_summary.py`; tests `tests/test_robustness.py`, `tests/test_robustness_summary.py` (offline).
- Re-run: `caffeinate -i scripts/robustness_all.sh` (resumable). Settings that differ from the main runs: the variant itself, the label, and the rate gate (180 requests per minute per chain, because the organization limit was shared with other chains).
