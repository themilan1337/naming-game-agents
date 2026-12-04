---
title: "Memory format separates individual choice from group conventions in language-model naming games"
author: "[AUTHORS TBD]"
date: "[AFFILIATIONS TBD] · Draft 2 of 3 December 2026, for the owners and Charles Yang to read; not yet shared"
documentclass: article
fontsize: 10pt
geometry: "margin=0.9in"
link-citations: true
colorlinks: true
linkcolor: black
citecolor: black
urlcolor: black
abstract: |
  The threshold model of Guilbeault, Caplan and Yang [@guilbeault2026] accounts for human naming-game conventions with a lock-in rule at roughly 8 of 12 memory slots: in their study it predicts people's next choices best, lands alone in the human range for convergence time, and shares the human critical mass with an optimizing rule. We test 17 language models (18 settings from two providers) on all three measures under two formats of the same 12-round experience: the 12 remembered names (memory prompt) and the player's last 12 own/partner rounds (history prompt). The memory format decides at which level models resemble people. Shown the 12 remembered names, 5 of 8 open models with choice-probability estimates (7 from exact log-probabilities and Qwen2.5 Coder 32B from 20 temperature-1 samples) choose the most frequent name above the human 95 percent interval at 5, 6 and 7 slots and nearer the optimizing rule than the threshold rule, yet their groups converge near the human pace (20, 17 and 21 median rounds at 24, 48 and 96 players) and tip near the human committed share (6 of 15 inside 20 to 25 percent unrounded, 13 within 0.05). Shown their own history of rounds, 5 of 8 open models stay within 0.10 of people at 5 to 7 slots and the best 6 of 14 settings beat the threshold model on next choice by 2.6 to 3.7 points, yet groups converge more slowly in 10 of 11 comparable models and need a critical mass of 0.30 or more (or never flip) in 12 of 14 settings. Neither format reproduces both levels at once: 0 of 16 cells testable on all three pass as written (0 under the looser slack). Perturbation checks on GPT-6 Luna (paraphrase, a naming-game label control, neutral pseudo-names and temperatures 0 and 0.5) preserve this dissociation; the label "naming game" in the main system prompt shifts memory-prompt critical mass by roughly half to one committed player while leaving convergence and the memory-versus-history split intact.
---

# Introduction

The naming game is a laboratory model of how a group settles on a shared convention. Players meet in random pairs, each writes a name for the same unfamiliar face without communicating, and a pair earns a reward only if the two names match [@baronchelli2006; @centola2015; @baronchelli2018]. Groups of 24 to 96 people converge on one name in 20 to 30 rounds [@guilbeault2026; @centola2015], and a committed minority of about a quarter of the group can flip an established convention [@centola2018].

Guilbeault, Caplan and Yang [-@guilbeault2026] explain these patterns with a memory threshold. Each player keeps a memory of 12 names and follows one of four rules. An optimizing agent always writes the most frequent name in memory, breaking ties at random. An imitating agent [@baronchelli2006; @centola2015] draws a name at random from memory and, upon meeting a name it already holds, deletes the rest of its memory and keeps only that name. A probability-matching (Luce) agent [@luce1959] samples one memory slot at random. The threshold (TP) agent locks in the most frequent name once it holds at least 8 of the 12 slots, a cutoff derived from the Tolerance Principle [@yang2016], and samples a slot otherwise. Against recorded human games, TP predicts people's next choice best (87.9 percent from round 13, against 81.1 for Imitate and 75.2 for Optimize; our replay of the released data reproduces the published figures), lands alone inside the empirical range for convergence time across network sizes, and shares the empirical critical mass with Optimize while Imitate and Luce do not.

Language models are increasingly used as stand-ins for experimental participants and as simulated social populations [@argyle2023; @aher2023; @dillion2023; @binz2023]. Simulated model populations form conventions and tip under committed minorities [@ashery2025], respond to network topology [@mehdizadeh2026; @passaro2026], and can be steered through intermediate conventions [@flint2026]. Those studies characterize populations against theory or across experimental arms using small pools of letters or words; few test models directly against recorded human games. One benchmark comparing agent societies with published human anchors finds agreement confined to starting points and traces consensus to shared priors over names [@tareaf2026], while another critique observes that apparent conventions can reflect training-data leakage [@barrie2025].

What is missing is a joint test of individual choice and group dynamics against the human data that identified the threshold rule. We run that test across 17 language models under two prompt formats that present the same 12-round experience either as a 12-name memory list or as a 12-round own/partner history, and check sensitivity to prompt wording, the "naming game" label, neutral pseudo-names and sampling temperature. Our finding is a dissociation across levels: the memory format decides at which level language models resemble people. Shown the 12 remembered names, models choose like the optimizing rule yet their groups converge near the human pace and tip near the human committed share. Shown their own history of rounds, several models match people on individual choice and the best 6 of 14 settings beat the threshold agent on next choice, yet groups in all but one setting converge too slowly and require a larger committed minority. No format reproduces both levels at once.

# Methods

**Game and rule agents.** Players sit on a complete network and are paired at random each round. Optimize, Luce and TP update a 12-name memory (newest first) with the human study's rule [@guilbeault2026]: after a match, the matched name is pushed to the front; after a mismatch, the player removes its oldest entry of the name it wrote and pushes the name it heard. Imitate uses its own rule: meeting a name already in memory wipes the rest of memory, and any other name is pushed to the front. A network has converged when at most two learners (excluding committed players) write a name other than the most used one; a game not converged by round 75 counts as 76. Optimize, Imitate, Luce and TP are our implementation of the four rules. Optimize breaks ties at random in game simulations, as the human study states, and uses newest-name ties for next-choice scoring, where only newest-name ties reproduce the published accuracy (Appendix C). Rule cells hold 2,000 games for rounds and 300 to 400 for critical mass.

**Human data and seeding.** We use the recorded human games of Centola and Baronchelli [-@centola2015] and Centola and colleagues [-@centola2018] released with the human study: 21 games and 23,852 recorded choices. If language-model agents start from an empty memory, they share a prior over common first names and settle within a few rounds. Each agent is therefore seeded with the first 12 valid rounds (own name, partner's name) of one recorded human player, drawn from a recorded game of matching size where available, and every agent type receives the same human experience and pairing stream. Rounds count from the start of the human game, so the 12 seed rounds are included. [SEEDING ATTRIBUTION TBD: Charles Yang to say how his earlier seeding of Claude agents is credited.]

**Prompts.** Every model receives one system prompt and, on each round, one of two user prompts. The *memory* prompt lists the player's current 12-name memory, matching the information given to the rule agents. The *history* prompt lists the player's last 12 rounds as pairs of its own and its partner's name, newest first, leaving bookkeeping to the model. The history prompt is our design, not part of the human study. The opening sentence of the main system prompt contains the phrase "naming game"; we test the effect of that label directly in Robustness.

```
System: You are one player in a naming game. In every round you are paired
with one other player. Both of you write a name for the same unfamiliar face
at the same time, without talking. If the two names are identical you both
earn a small reward; if they differ you both lose a little. No name is better
than any other, only matching counts. Answer with a single first name in
lowercase letters and nothing else.
Memory:  Names in your memory, newest first: emma, emma, lisa, ...
         (You remember at most your last 12 encounters.)
         Which name do you write this round?
History: Your most recent rounds, newest first (you / your partner):
         1. you: emma / partner: lisa
         2. you: emma / partner: emma
         ...
         Which name do you write this round?
```

A reply that is not a single lowercase word triggers one retry ("Reply with exactly one name."). If the retry also fails, the agent outputs its newest remembered name (a *fallback*, logged for every file).

**Models.** We ran 17 models (18 labels, because GPT-6 Luna ran with reasoning off and at low reasoning effort): 12 open-weight models served by Cloudflare Workers AI and 6 labels across five models (Claude Haiku 5.5, Claude Sonnet 5.5, GLM 5.3 Flash, GPT-6 Luna with reasoning off and low, and Gemini 3.5 Flash Lite) accessed through the Perplexity API. Reasoning was turned off or set to its lowest level wherever available. DeepSeek V4.1 Flash was run with the memory prompt only (plus temperature-0 replays for both prompts). Eight open models on Workers AI have choice-probability estimates: 7 return exact log-probabilities and Qwen2.5 Coder 32B is estimated from 20 temperature-1 samples because its API endpoint omits log-probabilities. The remaining 9 models (10 of 18 labels: DeepSeek V4.1 Flash, GLM 5.3, gpt-oss 120B and Inkling 2 Small on Workers AI plus all five Perplexity models) have no choice-probability estimates, so 10 models (11 of 18 labels) return no log-probabilities.

**Reproducibility.** The two hosting stacks differ in how tightly a run can be reproduced. The five Perplexity-hosted models (6 labels, main runs 2026-12-01 to 2026-12-03 UTC; robustness runs 2026-12-02 to 2026-12-03 UTC) expose no log-probabilities, and their weights, quantization, sampler defaults and serving builds belong to the provider and can change without notice, making those rows less reproducible. The 12 Cloudflare Workers AI models (run 2026-11-25 to 2026-12-01 UTC) are open-weight releases, although the hosted numeric precision and exact serving build behind each model string are not stated by the provider. No sampling seed is passed to either API, so a rerun of a temperature-1 game draws a fresh stochastic trajectory from the same starting seeds and pairing stream. Appendix C (Table 5) lists every exact provider model id and its UTC run dates from the ledgers. Because the two providers differ in reply caps, sampler defaults and serving stacks, we do not pool claims across them.

**Test 1 (individual level).** *Test 1a, next choice.* On each recorded choice, the model sees the memory (or history) held by that human player and replies at temperature 0. We score accuracy from round 13 on (17,366 rows) and on the 8,868 rows where TP predicts, so models and TP are compared on identical rows; paired differences and 95 percent intervals resample whole recorded games. *Test 1b, individual choice at 5 to 7 slots.* For the 8 open models with choice-probability estimates (7 from exact log-probabilities and Qwen2.5 Coder 32B from 20 temperature-1 samples), we compute the probability of outputting the most frequent name on rows where it fills 5, 6 or 7 of 12 slots (where the rules disagree). People's reference is the observed share who wrote the top name, with a 95 percent game-cluster bootstrap interval; Optimize writes it with probability 1 and TP with probability k/12. Five models (DeepSeek V4.1 Flash, GLM 5.3, gpt-oss 120B, Inkling 2 Small and Claude Sonnet 5.5) were replayed on subsets of 3,399 to 6,110 of the 23,852 rows (Appendix C). GPT-6 Luna with low reasoning has no temperature-0 replay because the Perplexity endpoint rejects any temperature other than 1 when reasoning is enabled. Differences from TP are computed on each model's own replayed TP rows, and absolute all-rows accuracy is quoted only for models replayed on every row.

**Tests 2 and 3 (group level).** Simulated games run at temperature 1. *Test 2, convergence:* 24, 48 or 96 agents seeded from a recorded 2015 game (no committed players) or 2018 game play until convergence or round 75; we report the median round and its 95 percent percentile bootstrap interval over games (2,000 resamples, nearest-order quantile so discrete medians stay exact, unconverged games counted as 76). *Test 3, critical mass (our adaptation of Fig. 4B, "paper design"):* 24 players, every learner initialized with 12 copies of one name and k of the 24 committed to a new name; a game ends at its flip or after 40 rounds, and critical mass is the committed share where the mean final share of learners on the new name crosses 0.5 (95 percent bootstrap interval over games, 2,000 resamples, reported only when the point estimate crosses 0.5 and at least 95 percent of resamples cross 0.5). The human study takes the final share after 75 rounds at 24, 48 and 96 players over 3,000 simulations; we use 40 rounds, 24 players and 300 to 400 games for rule agents alongside the model runs. *Critical mass, 2018 design:* 18 seeded learners converge, then k committed players join (up to k = 12, committed share 0.40 for language models; up to 0.44 for rule agents); a game flips if more than half of learners write the new name at round 40, and critical mass is the share where half of games flip (95 percent interval, 1,000 resamples, same 95 percent crossing requirement). Cells with no crossing up to the largest tested share (0.42 in paper design, 0.40 in 2018 design) are reported as ">x".

**Preliminary cells and what counts as human.** A game cell with fewer than 8 finished games is marked *preliminary* (`‡` in the tables and figures; today 33 rounds cells, 2 paper-design critical-mass cells and 8 2018-design critical-mass cells). Preliminary cells remain visible in Appendix A (Tables 3 and 4) and Figure 1, but are treated as undecided in all headline counts: a preliminary cell can neither pass nor fail a setting. Positive counts ("converges", "inside the human band") require every named cell to be non-preliminary, failure counts require at least one non-preliminary failing cell, and settings with no non-preliminary game cell (GLM 5.3 and Inkling 2 Small, 4 games per cell) leave the denominators. For human benchmarks, we take the bands from the authors' Fig. 4 without recomputing them (20 to 30 rounds from their unseeded protocol, and 0.20 to 0.25 critical mass) and our human share at 5, 6 and 7 slots (0.55, 0.65, 0.73) with its 95 percent interval. A model-prompt setting passes a test as written if it sits within 0.10 of the human share at 5, 6 and 7 slots (Test 1b), has its 2015 median inside 20 to 30 rounds with at least half of games converged at all three sizes (Test 2), and has its unrounded paper-design critical mass inside 0.20 to 0.25 (Test 3). A looser version allows 0.15 in share, 3 rounds and 0.05 in critical mass. Band membership uses exact unrounded critical-mass crossings rather than 2-decimal display values; three settings sit just above 0.25 (GPT-6 Luna with low reasoning, history, at 0.2504; Llama 3.3 70B, memory, at 0.2504; Claude Haiku 5.5, memory, at 0.2526), and two sit just above 0.30 (Llama 3.3 70B, history, at 0.3043; gpt-oss 120B, history, at 0.3047), so rounding to two decimals would flip their band labels. These bands and slacks are our operational criteria.

# Results

Figure 1 shows the dissociation across levels for every model tested with both prompts: memory-prompt points (blue circles) sit above people at the individual level and near people at the group level, whereas history-prompt points (orange diamonds) move toward people at the individual level and away from people at the group level. Table 1 summarizes the headline medians and ranges; Appendix A gives every model-prompt cell (Table 3) and its 95 percent bootstrap intervals (Table 4). Claude Sonnet 5.5 falls back to its newest remembered name on up to 14.24 percent of decisions in some files (see Robustness and caveats), so it appears in Figure 1 and Appendix A and is excluded from all counts below.

![Two levels, two memory formats. Every model run with both prompts sits on one row (blue circles: memory prompt; orange diamonds: history prompt). Left: individual level, showing P(most frequent name) at 5, 6 and 7 of 12 slots against the human share and 95 percent interval (8 open models with choice-probability estimates: 7 from exact log-probabilities and Qwen2.5 Coder 32B from 20 temperature-1 samples) and next-choice accuracy minus the threshold agent with 95 percent game-cluster intervals. Right: group level, showing median rounds to convergence at 2015 N = 24 against the 20 to 30 human band and paper-design critical mass at N = 24 against the 20 to 25 percent band, with 95 percent bootstrap intervals over games. Faint markers with dashed bars and double daggers (‡) mark preliminary cells (under 8 games). Claude Sonnet 5.5 is shaded and reported apart; DeepSeek V4.1 Flash is omitted because it has no history games.](figures/fig5_two_levels.png){width=100%}

| | Next choice, TP rows | P(top name) at 5/6/7 slots | Rounds, 2015 N=24 | N=48 | N=96 | Critical mass, N=24 |
|:--|--:|--:|--:|--:|--:|--:|
| People | - | 0.55/0.65/0.73 | 20 to 30§ | same | same | 0.20 to 0.25§ |
| Optimize | 0.879 | 1.00/1.00/1.00 | 21 | 18 | 22 | 0.27 |
| Threshold (TP) | 0.879 | 0.42/0.50/0.58 | 52 | 37 | 66 | 0.24 |
| Memory-prompt models, median and range of models | 0.877 (0.55 to 0.89) | 0.78/0.83/0.81 | 20 (17 to 23.5) | 17 (16 to 20.5) | 21 (19 to 60) | 0.25 (0.16 to 0.27), 13 of 15 flip |
| History-prompt models, median and range of models | 0.877 (0.65 to 0.92) | 0.51/0.62/0.71 | 32 (22.5 to >75) | 23.5 (18 to >75) | 42 (22 to >75) | 0.34 (0.25 to 0.40), 8 of 14 flip |


: Summary across the three tests for people, rule agents, and the median and range over language models (Claude Sonnet 5.5 and preliminary cells under 8 games excluded from counts). §Authors' Fig. 4 bands, not recomputed. Rounds medians and ranges cover the converging non-preliminary models (13 of 15 for memory, 11 of 13 for history), excluding the two non-converging models (GLM 4.7 Flash and Llama 3.1 8B, >75 in every cell); rounds count from the start of the human game, capped at 75 (unconverged games count as 76, shown as >75). Critical mass: median and range over models that flip, followed by how many flip. On TP rows Optimize makes the same prediction as TP. Next-choice medians include the subset-replayed models (Appendix C).

## Individual level (Test 1)

Where one name holds 8 or more of the 12 memory slots, Optimize and TP both write it, so overall accuracy alone does not separate the choice rules. The discriminating rows are those where the most frequent name fills 5, 6 or 7 slots (Figure 2a). People write that name 0.55 [0.48, 0.64], 0.65 [0.57, 0.74] and 0.73 [0.69, 0.79] of the time. We count a model as exceeding people only when it clears the upper bound of the human 95 percent interval at all three counts. Of the 8 open models with choice-probability estimates (all on Workers AI: 7 from exact log-probabilities and Qwen2.5 Coder 32B from 20 temperature-1 samples; 9 models have no probability estimates and 10 return no log-probabilities), 5 clear that upper bound under the memory prompt (0.74 to 0.89 at 5 slots against 0.42 for TP, and 0.80 to 0.97 at 7 slots against 0.58). All 5 of 5 lie nearer Optimize (1.00) than TP at 5, 6 and 7 slots. Qwen2.5 Coder 32B clears the interval at 5 and 6 slots and sits inside the human interval at 7 slots; the remaining 2 (GLM 4.7 Flash and Llama 3.1 8B) fall below people (0.19 to 0.33). Three memory-prompt models (Mistral Small 3.1 24B, Qwen2.5 Coder 32B and Qwen3.8 27B) dip slightly from 6 to 7 slots (by 0.01 to 0.04), whereas all eight rise monotonically from 5 to 7 slots under the history prompt.

Switching to the history prompt pulls individual choice down to people's level. 5 of 8 models stay within 0.10 of the human share at every count (Gemma 4 26B A4B, Llama 3.3 70B, Llama 4 Scout 17B, Qwen2.5 Coder 32B and Qwen3.8 27B), and 6 of 8 stay within 0.15; none exceeds the human interval at all three counts, while GLM 4.7 Flash, Llama 3.1 8B and Mistral Small 3.1 24B lie outside the 0.10 band. As a calibration check on temperature-1 replay of the same recorded prompts (3 seeds pooled on the 5-to-7-slot rows), the mean predicted modal probability (`prob_argmax`) and the observed share of temperature-1 replies matching that modal answer differ by at most 2.7 percentage points across the 12 model-prompt cells with temperature-1 replays.

![(a) Probability of writing the most frequent name at 5, 6 and 7 of 12 slots (temperature 0) for the 8 open models with choice-probability estimates (7 from exact log-probabilities and Qwen2.5 Coder 32B from 20 temperature-1 samples). (b) Next-choice accuracy on the rounds-13+ rows where TP predicts (dotted line: TP on all 8,868 rows; subset models are scored on their own TP rows). Asterisk: Claude Sonnet 5.5 (with fallbacks); dagger (†): model replayed on a subset of rows (Methods).](figures/fig2_individual_choice.png){width=92%}

On next-choice accuracy across all rounds after round 1, of the 12 memory-prompt models replayed on every row, 10 match 57 to 64 percent of human choices, while GLM 4.7 Flash and Llama 3.1 8B match 46 and 33 percent. That figure cannot be compared directly with the rule agents' 69 (Optimize, newest-name ties), 88 (TP) and 76 (Imitate), because rule agents are scored only on rows where they issue a prediction. On the 8,868 rows from round 13 on where TP predicts, TP is right 87.9 percent of the time (Figure 2b; Figure 3 shows the human study's Fig. 3 layout for one model). Under the memory prompt, 10 of 16 settings are indistinguishable from TP, 5 fall below it (four by 2.9 to 32.5 points: GLM 4.7 Flash, gpt-oss 120B, Llama 3.1 8B and Qwen2.5 Coder 32B; Gemma 4 26B A4B by 0.2 points), and 1 (DeepSeek V4.1 Flash) sits above TP by 0.3 points on its own 1,864 TP rows (0.867 vs 0.865 for TP on those rows). Under the history prompt, the best 6 of 14 settings beat TP by 2.6 to 3.7 points with 95 percent intervals excluding zero (DeepSeek V4.1 Flash, Gemini 3.5 Flash Lite, Gemma 4 26B A4B, GPT-6 Luna, Claude Haiku 5.5 and Qwen3.8 27B; DeepSeek V4.1 Flash was replayed on a subset of rows), 2 match TP, and 6 fall below by 1.6 to 23.1 points. Beating TP under the history prompt is limited to those six models and does not hold across the full set.

![The human study's Fig. 3 for Gemma 4 26B A4B at temperature 0: (A) accuracy against memory size, (B) share of names outside the top three by round, (C) accuracy by round; memory prompt solid, history prompt dashed; crosses in A mark accuracy on the rows where TP predicts.](figures/fig1_next_choice_gemma.png){width=100%}

## Group level (Tests 2 and 3)

**Rounds to convergence (Test 2).** In our seeded design, TP itself is slower than the human band: on 2015 seeds its median is 52, 37 and 66 rounds at 24, 48 and 96 players (1,334 of 2,000 games converge at 24), against 21, 18 and 22 for Optimize and 25, 20 and 26 for Imitate. Two features of seeding account for that jump: the 12 seed rounds already count toward total rounds, and the recorded 2015 human games rarely concentrate one name to 8 of 12 slots by round 12, so TP's probabilistic `k/12` sampling breaks symmetry far more slowly from those mixed memories than from the unseeded one-name start where TP averages 22 rounds at 24 players and Optimize 14 (SI Table S8). Whether seeded or unseeded convergence is the right benchmark for language models remains an open methodological choice. In the recorded human games under our criterion, 10 of 10 2018 games (18 to 30 players) converge at a median of 17.5 rounds (11 to 23), whereas only 5 of 11 2015 games converge within their 26 to 44 recorded rounds. We therefore read models against both the band and the seeded rule agents (Appendix B, Figure 4).

With the memory prompt, 13 of 15 non-preliminary settings converge across the 2015 cells (1020 of 1036 2015 games; 11 of 13 decided settings converge across all six size-by-set cells once DeepSeek V4.1 Flash and gpt-oss 120B, whose 2018 N = 48 and 96 cells are preliminary, are excluded), leaving out GLM 4.7 Flash and Llama 3.1 8B, which never converge. Across those 13 converging settings, median rounds on 2015 seeds are 20 at 24 players (range 17 to 23.5), 17 at 48 (16 to 20.5) and 21 at 96 (19 to 60, maximum set by Qwen2.5 Coder 32B). Those medians sit near Optimize and just below the 20-round human floor at 48 players, far from seeded TP.

With the history prompt, 11 of 13 non-preliminary settings converge in at least a tenth of their games (6 of 13 decided settings leave at least one of the six size-by-set cells with fewer than half of games converged), while GLM 4.7 Flash and Llama 3.1 8B converge in 0 of 60 and 6 of 108 non-preliminary games. Among the 11 models that converge under both prompts with full non-preliminary cells, history is slower than memory in 10 of 11 (higher median in at least five of the six size-by-set cells). The lone exception is GPT-6 Luna, low reasoning, whose history medians (22.5, 18 and 22 on 2015 seeds) remain close to its memory medians (19, 18 and 21). Across converging history-prompt models, medians of model medians on 2015 seeds are 32, 23.5 and 42, and on 2018 seeds at 48 and 96 players 45 and 49 (versus 24 and 27 under memory). At 96 players on 2018 seeds, 3 of 11 history-prompt settings have a median beyond round 75.

**Critical mass (Test 3).** In the paper design (N = 24), Optimize flips at 0.27, TP at 0.24, Imitate at 0.12 and Luce at 0.15; the 2018 design gives 0.27, 0.23, 0.08 and 0.15 (Appendix B, Figure 5). Critical mass separates Imitate and Luce from people, while Optimize and TP sit within 0.03 of each other near the human band. Memory-prompt models land there too: 13 of 15 non-preliminary settings flip in the paper design, between 0.16 and 0.27 (median 0.25; 6 strictly inside 0.20 to 0.25 unrounded, with Llama 3.3 70B at 0.2504 and Claude Haiku 5.5 at 0.2526 just above 0.25, and 13 within 0.05). In the 2018 design, 11 of 13 non-preliminary memory-prompt settings flip, between 0.23 and 0.30. The two models that never converge never flip.

The history prompt requires a larger committed minority in all but one setting. In the paper design, 12 of 14 non-preliminary history-prompt settings need 0.30 or more (or never flip), and 6 never flip up to 0.42; across the 8 that flip, critical mass runs from 0.25 to 0.40 (median 0.34). None sits strictly inside 0.20 to 0.25 unrounded: the closest setting is GPT-6 Luna with low reasoning at 0.2504 (0.25 rounded in paper design, 0.26 in 2018 design), and it has no choice-probability estimates and no temperature-0 replay. In the 2018 design, 10 of 12 non-preliminary history-prompt settings need 0.30 or more or never flip (Llama 3.3 70B tips at 0.298), and 8 never flip up to 0.40 (those that flip run from 0.26 to 0.39).

## The dissociation across levels

Combining all three tests shows that no memory format reproduces both levels at once. Of the 16 non-preliminary model-prompt cells testable on all three measures (the rest have no choice-probability estimates), 0 pass all three as written. Pass counts per test as written: 5 of 16 for Test 1b (all history-prompt cells), 1 of 28 for Test 2 (GPT-6 Luna (history prompt)), and 6 of 29 for Test 3 (Test 2 has 28 cells instead of 29 because gpt-oss 120B with the history prompt has non-preliminary critical mass at 8 games but preliminary rounds cells at 2 games each). Test 2 is strict at the 20-round floor, because memory-prompt medians at 48 players run from 16 to 20.5. With the looser slack (0.15 share, 3 rounds, 0.05 critical mass), 12 of 28 cells pass Tests 2 and 3 together (11 memory-prompt models plus GPT-6 Luna with low reasoning under history), and 0 of 16 cells pass all three under unrounded crossings (Llama 3.3 70B with the history prompt misses the 0.30 upper edge at 0.3043, alongside 2015 median 30.5 at 24 players and 2018 medians 31 and 37 at 48 and 96 players). Under strict criteria, 0 cells pass even the two group measures together. Memory-prompt models sit near people at the group level while choosing like Optimize at the individual level; history-prompt models move close to people at the individual level while drifting away at the group level.

# Robustness and caveats

## Prompt, name, temperature and recognition checks

To test whether the memory-versus-history split depends on prompt wording, name priors, sampling temperature or recognition of the naming-game literature, we ran five perturbations on GPT-6 Luna (no reasoning, Perplexity API, same seeds and pairing stream as the main runs) plus a recognition probe across four Perplexity models.

1. *Paraphrase (no label):* reworded and reordered system and user prompts with the output format placed first, the question placed first in the user prompt, and all mentions of "naming game", "convention" or authors removed.
2. *Label control (`paraphrase-label`):* the exact paraphrase prompts with only the opening sentence of the main system prompt ("You are one player in a naming game.") prepended. Because every main run contains the phrase "naming game" in its first sentence, comparing `paraphrase-label` with `paraphrase` isolates that label from wording and instruction order.
3. *Neutral pseudo-names:* per-game bijection from real first names to 4- to 5-letter pseudo-words (CVCV, CVCVC, CVCCV) that are neither real names nor common English words, applied across seeds, prompts, committed players and replay rows while keeping the base "naming game" system prompt.
4. *Temperatures 0 and 0.5:* the main prompts run at temperature 0 and 0.5 instead of 1.0.

Each variant ran 12 convergence games per cell (2015 seeds, N = 24 and 48, both prompts) and 8 critical-mass games in the 2018 design (18 learners, 10 committed counts k = 0, 2, 3, 4, 5, 6, 7, 8, 10, 12), against 24 baseline convergence games and 12 baseline critical-mass games; paraphrase and neutral names also ran temperature-0 replays on a fixed random sample of 2,000 rows from round 13 on across all 21 recorded games. For critical mass we report two flip definitions over the 40-round horizon, summarized by each game's *mean flip share* (fraction of the 10 k points where the network flipped, averaged over games): *strict* (at most 2 of 18 learners deviate from the new name within 40 rounds) and *majority* (strict, or more than half of learners write the new name at round 40). Unpaired comparisons against all baseline games (12 vs 24 or 8 vs 12) resample each arm separately; comparisons on the shared seeds (games 0 to 11 for convergence, 0 to 7 for critical mass, and `paraphrase-label` vs `paraphrase`) use a paired bootstrap that resamples matched seed indices together.

**Convergence and next choice.** All 240 of 240 convergence games across the five variants converged, and every unpaired 95 percent difference interval for median and mean rounds against all 24 baseline games contains zero. Under the paired same-seed bootstrap across the 20 variant-prompt-size cells, 19 of 20 median-round intervals contain zero (only `paraphrase` history at N = 48 shifts by +1.5 [+0.5, +3.5] rounds), while 6 of 20 mean-round intervals exclude zero with small shifts (-5.7 to +6.6 rounds) that leave memory fast and history slower in every variant. On the 2,000-row temperature-0 replay, paraphrase and neutral names shift next-choice accuracy by at most 1.1 percentage points (the only paired interval excluding zero is neutral names with the history prompt, +0.011 [+0.004, +0.018]), and agreement with the threshold agent stays between 94.7 and 99.0 percent. Under neutral names, the model produced 0 real-name replies across all files (66 replies outside the game's token set during convergence, 0 in critical mass and replay).

**Critical mass and the naming-game label.** Table 2 summarizes the 2018 critical-mass perturbations. Under the memory prompt, the unlabeled paraphrase shifts the flip curve earlier by roughly half to one committed player (about 0.01 to 0.02 in tipping fraction, on 8 games of one model: mean flip-share difference +0.06 [+0.02, +0.12] strict and +0.09 [+0.04, +0.15] majority unpaired; +0.06 [+0.02, +0.11] and +0.09 [+0.04, +0.14] paired same-seed; tipping fraction 0.228 [0.206, 0.234] strict and 0.217 [0.194, 0.231] majority against baseline 0.237 [0.234, 0.245]). Restoring only the "naming game" sentence in the label control returns the memory-prompt mean flip share to the baseline (-0.03 [-0.08, +0.02] strict, +0.01 [-0.07, +0.09] majority unpaired; -0.02 [-0.07, +0.02] and +0.01 [-0.06, +0.09] paired on the same 8 seeds; tipping fraction 0.243 [0.236, 0.270] strict and 0.234 [0.206, 0.270] majority). Compared directly against the unlabeled paraphrase on the same 8 seeds (paired bootstrap), adding the label lowers the memory flip share on both measures: -0.09 [-0.14, -0.04] (strict) and -0.07 [-0.12, -0.04] (majority), both intervals excluding zero. Per committed count k, the wording still leaves a small trace under majority: `paraphrase-label` returns strict flips at k = 5 to 0 of 8 (matching baseline 0 of 12, vs paraphrase 2 of 8), but under majority it still flips 3 of 8 at k = 5 (vs paraphrase 4 of 8, baseline 0 of 12) while flipping fewer at k = 6 (5 of 8 vs baseline 10 of 12 and paraphrase 8 of 8). On these 8 games of GPT-6 Luna, the phrase "naming game" accounts for most of the paraphrase shift on memory-prompt critical mass without changing convergence or the memory-versus-history gap. Neutral names and temperature 0.5 show differences compatible with zero; temperature 0 raises the memory majority flip share slightly (+0.04 [+0.01, +0.08]). Under the history prompt, baseline and all five variants rarely flip (label control difference +0.00 [-0.06, +0.07] strict, +0.00 [-0.07, +0.08] majority).

```{=latex}
\needspace{18\baselineskip}
```

| Variant | Prompt | Base/Var | Strict diff. | Majority diff. | Tipping (strict) | Tipping (majority) |
|:----------------------|:-------|:--------:|-------------------:|-------------------:|---------------------:|---------------------:|
| Paraphrase (no label) | memory | 12/8 | +0.06 [+0.02,+0.12] | +0.09 [+0.04,+0.15] | 0.228 [0.206,0.234] | 0.217 [0.194,0.231] |
| Paraphrase + label | memory | 12/8 | -0.03 [-0.08,+0.02] | +0.01 [-0.07,+0.09] | 0.243 [0.236,0.270] | 0.234 [0.206,0.270] |
| Neutral pseudo-names | memory | 12/8 | -0.01 [-0.06,+0.05] | -0.01 [-0.06,+0.05] | 0.242 [0.226,0.260] | 0.242 [0.226,0.260] |
| Temperature 0 | memory | 12/8 | +0.02 [-0.02,+0.07] | +0.04 [+0.01,+0.08] | 0.234 [0.224,0.243] | 0.231 [0.224,0.234] |
| Temperature 0.5 | memory | 12/8 | +0.02 [-0.02,+0.07] | +0.02 [-0.02,+0.07] | 0.234 [0.224,0.243] | 0.234 [0.224,0.243] |
| Paraphrase (no label) | history | 12/8 | -0.01 [-0.06,+0.04] | -0.01 [-0.08,+0.06] | n/a | n/a |
| Paraphrase + label | history | 12/8 | +0.00 [-0.06,+0.07] | +0.00 [-0.07,+0.08] | n/a | n/a |
| Neutral pseudo-names | history | 12/8 | -0.01 [-0.05,+0.03] | -0.01 [-0.08,+0.06] | n/a | n/a |
| Temperature 0 | history | 12/8 | +0.02 [-0.04,+0.06] | +0.03 [-0.04,+0.09] | n/a | 0.386 [n/a] |
| Temperature 0.5 | history | 12/8 | +0.00 [-0.05,+0.05] | -0.01 [-0.07,+0.05] | n/a | n/a |


: Critical-mass robustness checks on GPT-6 Luna (no reasoning), 2018 design (18 learners, k = 0 to 12; Base/Var = 12 baseline games against 8 variant games). Differences are variant minus baseline mean flip share over the 10 k points (95 percent unpaired percentile bootstrap over games, 2,000 resamples); baseline memory tipping fraction is 0.237 [0.234, 0.245]. History-prompt tipping is n/a where the pooled curve does not cross 0.5, and its interval is [n/a] where fewer than 95 percent of resamples cross 0.5.

**Recognition probe.** We asked four Perplexity models (GPT-6 Luna, Claude Haiku 5.5, Gemini 3.5 Flash Lite, GLM 5.3 Flash) three questions about both the original and paraphrased task descriptions (5 replies each, 120 replies total): whether they recognize the experiment (Q1), which paper or researchers it comes from (Q2), and what a typical player would do (Q3). GPT-6 Luna, Haiku 5.5 and GLM 5.3 Flash answer "partly" (1 "yes" from GPT-6 Luna on paraphrase) and never assert a source paper, though Haiku and GLM mention Baronchelli or Centola as related work when the original prompt says "naming game". Only Gemini answers "yes" on every recognition item (10 of 10) and asserts a source every time (10 of 10), naming other researchers in 9 of 10 replies and citing Centola and Baronchelli (2015) once. Across all 80 recognition and source replies, that single reply (1 of 80) is the only attribution to the actual authors; Q3 replies (40 total) contain 0 of 40 author mentions.

## Data caveats

**Fallbacks.** A reply that fails parsing twice defaults to the newest remembered name, biasing toward persistence. In game files, fallback shares are at most 0.031 percent of calls for Workers AI (meta files, a lower view) and 0.02 percent for Perplexity models other than Claude Sonnet 5.5. In temperature-0 replay, Claude Haiku 5.5 falls back on 465 of 23,852 memory rows (1.9 percent) and 397 of 23,852 history rows (1.7 percent), hitting the human answer on only 18 and 23 percent of fallback rows against 63 and 78 percent overall, so fallbacks lower Haiku's accuracy. Claude Sonnet 5.5 falls back on 14.24, 7.01 and 6.01 percent of decisions with the history prompt (convergence, paper-design and 2018-design critical mass), 1.27, 2.89 and 3.14 percent with the memory prompt, and 689 of 5,314 history replay rows; no claim rests on it.

**One-round games.** At 24 players, 195 of 1,528 convergence games end after one round because the 12 seed rounds already leave the group within two players of consensus: 111 of 500 Perplexity games and 84 of 1,028 Workers AI games, across 39 model-prompt-seed cells (58 of 792 on 2015 seeds and 137 of 736 on 2018 seeds; highest in GPT-6 Luna with low reasoning, history prompt, on 2018 N = 24 at 18 of 24 games). These games pull 24-player medians down; no 48- or 96-player game and no critical-mass game ends in one round.

**Cells that never converge or flip.** GLM 4.7 Flash (both prompts) and Llama 3.1 8B (memory) never converge, and Gemma 4 26B A4B (history) never flips. Their replies parse, but raw reply text is not saved in game files, so we read these cells as "not shown to converge under this prompt and parser". Cells with fewer games than planned lean toward fast games, because fast games finish first; the preliminary-cell rule excludes all cells under 8 games from headline counts.

# Discussion

Testing individual choice and group dynamics side by side reveals a dissociation that group-level benchmarks alone miss. Under the memory prompt, 5 of 8 open models with choice-probability estimates choose the most frequent name far more often than people at 5 to 7 slots, sitting close to Optimize. Yet their populations converge near the human pace and tip near the human committed share. Critical mass cannot separate Optimize from TP (0.27 against 0.24), and in our seeded design convergence puts Optimize at 21 / 18 / 22 rounds and TP at 52 / 37 / 66, placing memory-prompt models with Optimize and far from TP. Relying on convergence time or tipping points alone would mistake optimizer-like agents for human-like threshold learners.

Under the history prompt, individual choice moves close to people's 5-to-7-slot shares in 5 of 8 models, and the top 6 of 14 settings exceed TP on shared next-choice rows. Because the history prompt preserves information that the 12-name memory discards (round order and which name was the player's own), higher next-choice accuracy can come from that extra information instead of a threshold rule. At the group level, the same format breaks human agreement: 10 of 11 comparable models converge more slowly than under memory, and 12 of 14 require a committed minority of 0.30 or more or never flip. One candidate mechanism is stronger self-consistency when a model sees its own past moves listed beside its partner's; we have not tested that directly by shuffling or masking own moves. The single group-level exception under history, GPT-6 Luna with low reasoning, converges in 22.5 / 18 / 22 rounds and tips at 0.2504 (0.25 rounded), leaving open whether explicit reasoning changes the history trade-off; because the API forbids temperature 0 and returns no log-probabilities when reasoning is on, its individual-level choice curve remains untested.

The robustness block narrows alternative explanations. Switching to neutral pseudo-names removes any shared prior over real first names without moving convergence or tipping, and zero replies reverted to real names. Lowering temperature to 0 or 0.5 leaves the pattern intact. The label control shows that the phrase "naming game" in the main system prompt has a small measurable effect on memory-prompt critical mass on GPT-6 Luna (shifting tipping by roughly half to one committed player toward the baseline on 8 games), yet does not explain convergence or the large gap between memory and history formats. Studies evaluating language-model agents in named experimental paradigms should audit whether the task label appears in the prompt and test a label-free control.

Across 17 models and two prompt formats, no format reproduces people at both the individual and group levels at once. For researchers using language-model populations to model social learning, matching group-level convention metrics is insufficient evidence of human-like individual decision rules, and bringing individual predictions closer to human data through prompt design can push collective dynamics further from people. [EARLY-RUN NOTE TBD: whether and how to describe an earlier informal run with Claude agents is left to Charles Yang.]

# Limitations

The human reference rests on 21 recorded games, bands read from the authors' Fig. 4 without recomputation, and only 5 of 11 recorded 2015 games converging under our criterion. Seeded TP itself falls outside the authors' unseeded 20-to-30 band, so that band is a loose yardstick for seeded runs. Test 1b covers 8 of 17 models (7 with exact log-probabilities and Qwen2.5 Coder 32B via 20 temperature-1 samples) because 9 models (10 of 18 labels) have no choice-probability estimates and 10 models (11 of 18 labels) return no log-probabilities; Test 1a uses row subsets for 5 models and is unavailable for GPT-6 Luna with low reasoning. The pass/fail bands and slacks are our choices, and three settings sit just above 0.25 unrounded (two just above 0.30). The robustness perturbations ran on one model (GPT-6 Luna, no reasoning) with 8 to 12 games per cell, so null differences remain compatible with shifts of a few rounds or roughly 0.1 in flip share. Finally, hosted API models change over time and Workers AI does not document served precision; all main calls occurred between 2026-11-25T07:43:15Z and 2026-12-03T03:49:22Z (UTC).

# Data and code availability

[REPOSITORY URL TBD] [CODE LICENSE TBD] [OPTIMIZE TIE-RULE CHOICE TBD] [DATA DOI TBD] [MODEL LICENSES TBD] [ACKNOWLEDGEMENTS TBD]. The recorded human games are the authors' release [@guilbeault2026]. Every table and figure is rebuilt from the saved game files by `scripts/make_summary_table.py`, `scripts/robustness_summary.py`, `paper/make_numbers.py` and `paper/build.py`; `paper/numbers.json` holds every generated number in the text and `paper/CLAIMS.md` logs the source key and value for each sentence.

```{=latex}
\newpage
```

# References {-}

::: {#refs}
:::

```{=latex}
\newpage
\begin{landscape}
```

# Appendix A: all model-prompt cells and 95 percent intervals {-}

| Agent | Next, TP | P(top) 5/6/7 | 2015 N=24 | 2015 N=48 | 2015 N=96 | 2018 N=24 | 2018 N=48 | 2018 N=96 | Crit. mass, paper | Crit. mass, 2018 |
|:----------------|-----:|---------:|----------:|----------:|----------:|----------:|----------:|----------:|-------:|-------:|
| People | - | 0.55/0.65/0.73 | 20 to 30§ | same | same | - | - | - | 0.20 to 0.25§ | - |
| Optimize | 0.879 | 1.00/1.00/1.00 | 21 (2000/2000) | 18 (2000/2000) | 22 (2000/2000) | 15 (2000/2000) | 25 (2000/2000) | 28 (1999/2000) | 0.27 | 0.27 |
| Imitate | - | - | 25 (1999/2000) | 20 (2000/2000) | 26 (2000/2000) | 14 (2000/2000) | 28 (2000/2000) | 31 (1999/2000) | 0.12 | 0.08 |
| Luce | - | 0.42/0.50/0.58 | >75 (974/2000) | 67 (1313/2000) | >75 (0/2000) | 46 (1971/2000) | >75 (229/2000) | >75 (0/2000) | 0.15 | 0.15 |
| Threshold (TP) | 0.879 | 0.42/0.50/0.58 | 52 (1334/2000) | 37 (1999/2000) | 66 (1886/2000) | 30 (2000/2000) | 65 (1388/2000) | >75 (706/2000) | 0.24 | 0.23 |
| Gemma 4 26B A4B, memory | 0.876 | 0.89/0.94/0.97 | 21 (40/40) | 17 (40/40) | 21 (40/40) | 14 (40/40) | 24 (28/28) | 27 (28/28) | 0.26 (32) | 0.27 (28) |
| Gemma 4 26B A4B, history | 0.908 | 0.53/0.66/0.74 | >75 (10/40) | >75 (0/24) | >75 (0/24) | >75 (14/32) | >75 (0/12) | >75 (0/12) | >0.42 (32) | >0.40 (20) |
| Llama 3.3 70B, memory | 0.879 | 0.77/0.86/0.91 | 22 (40/40) | 16 (40/40) | 19 (40/40) | 14.5 (40/40) | 23 (20/20) | 26 (20/20) | 0.25 (16) | 0.26 (20) |
| Llama 3.3 70B, history | 0.878 | 0.63/0.74/0.76 | 30.5 (40/40) | 22.5 (40/40) | 24 (37/37) | 16 (24/24) | 31 (12/12) | 37 (12/12) | 0.30 (16) | 0.30 (12) |
| Qwen2.5 Coder 32B, memory | 0.826 | 0.79/0.80/0.76 | 22.5 (40/40) | 18.5 (40/40) | 60 (24/40) | 15 (40/40) | 29.5 (25/28) | 35 (24/28) | 0.16 (32) | 0.25 (28) |
| Qwen2.5 Coder 32B, history | 0.876 | 0.52/0.64/0.71 | 62.5 (23/40) | 36 (17/24) | 66 (24/24) | 26 (25/32) | >75 (6/20) | >75 (3/20) | >0.42 (32) | >0.40 (20) |
| Llama 4 Scout 17B, memory | 0.877 | 0.85/0.88/0.90 | 20.5 (40/40) | 17 (40/40) | 19 (40/40) | 15.5 (40/40) | 23.5 (28/28) | 27 (28/28) | 0.27 (32) | 0.30 (28) |
| Llama 4 Scout 17B, history | 0.851 | 0.49/0.61/0.70 | 47 (34/40) | 64 (15/24) | 68.5 (18/24) | 32.5 (30/32) | 53.5 (15/20) | >75 (9/20) | >0.42 (32) | >0.40 (20) |
| DeepSeek V4.1 Flash†, memory | 0.867 | - | 23.5 (8/8) | 17 (8/8) | 23 (8/8) | 14 (8/8) | 25.5 (4/4)‡ | 36.5 (4/4)‡ | 0.24 (8) | 0.23 (4)‡ |
| DeepSeek V4.1 Flash†, history | 0.906 | - | - | - | - | - | - | - | - | - |
| Qwen3.8 27B, memory | 0.876 | 0.74/0.80/0.80 | 20 (24/24) | 18 (24/24) | 20 (24/24) | 14 (24/24) | 26.5 (12/12) | 31 (12/12) | 0.21 (16) | 0.23 (12) |
| Qwen3.8 27B, history | 0.916 | 0.56/0.67/0.74 | 31 (24/24) | 26 (24/24) | 27 (24/24) | 16 (24/24) | 45 (12/12) | 49 (10/12) | 0.39 (16) | >0.40 (12) |
| GLM 5.3†, memory | 0.885 | - | 20.5 (4/4)‡ | 19 (4/4)‡ | 22 (4/4)‡ | 14 (4/4)‡ | 29 (2/2)‡ | 28.5 (2/2)‡ | 0.23 (4)‡ | 0.22 (2)‡ |
| Inkling 2 Small†, memory | 0.885 | - | 21.5 (4/4)‡ | 18.5 (4/4)‡ | 22 (4/4)‡ | 14.5 (4/4)‡ | 27 (2/2)‡ | 30 (2/2)‡ | 0.25 (4)‡ | 0.27 (2)‡ |
| gpt-oss 120B†, memory | 0.850 | - | 17 (12/12) | 20.5 (8/8) | 25 (8/8) | 15.5 (8/8) | 28 (4/4)‡ | 37 (4/4)‡ | 0.23 (8) | 0.20 (4)‡ |
| gpt-oss 120B†, history | 0.840 | - | 25.5 (2/2)‡ | 20 (2/2)‡ | 41 (2/2)‡ | 15 (2/2)‡ | 43 (1/1)‡ | 45 (1/1)‡ | 0.30 (8) | 0.29 (1)‡ |
| GLM 4.7 Flash, memory | 0.758 | 0.19/0.23/0.29 | >75 (0/24) | >75 (0/24) | >75 (0/24) | >75 (0/24) | >75 (0/12) | >75 (0/12) | >0.42 (16) | >0.40 (12) |
| GLM 4.7 Flash, history | 0.771 | 0.26/0.33/0.44 | >75 (0/24) | >75 (0/12) | >75 (0/12) | >75 (0/12) | >75 (0/6)‡ | >75 (0/6)‡ | >0.42 (16) | >0.40 (6)‡ |
| Mistral Small 3.1 24B, memory | 0.879 | 0.84/0.85/0.82 | 20.5 (24/24) | 19 (24/24) | 25 (24/24) | 15 (24/24) | 26 (12/12) | 30 (12/12) | 0.20 (16) | 0.24 (12) |
| Mistral Small 3.1 24B, history | 0.846 | 0.49/0.56/0.60 | 38 (24/24) | 49.5 (24/24) | >75 (6/24) | 22 (24/24) | 61.5 (11/12) | 60 (8/12) | 0.28 (16) | 0.34 (12) |
| Llama 3.1 8B, memory | 0.553 | 0.22/0.27/0.33 | >75 (0/24) | >75 (0/24) | >75 (0/24) | >75 (0/24) | >75 (0/12) | >75 (0/12) | >0.42 (16) | >0.40 (12) |
| Llama 3.1 8B, history | 0.648 | 0.21/0.26/0.30 | >75 (6/24) | >75 (0/24) | >75 (0/24) | >75 (0/24) | >75 (0/12) | >75 (0/6)‡ | >0.42 (16) | >0.40 (12) |
| Claude Haiku 5.5, memory | 0.880 | - | 19 (24/24) | 17 (24/24) | 24 (24/24) | 14 (24/24) | 23.5 (12/12) | 27 (12/12) | 0.25 (16) | 0.26 (12) |
| Claude Haiku 5.5, history | 0.905 | - | 28 (24/24) | 23.5 (24/24) | 42 (23/24) | 15 (24/24) | 37.5 (12/12) | 37 (12/12) | 0.40 (16) | >0.40 (12) |
| GLM 5.3 Flash, memory | 0.879 | - | 18.5 (24/24) | 17 (24/24) | 21.5 (24/24) | 14 (24/24) | 24.5 (12/12) | 27 (12/12) | 0.25 (16) | 0.25 (12) |
| GLM 5.3 Flash, history | 0.862 | - | 32 (24/24) | 23 (24/24) | 35.5 (24/24) | 20 (24/24) | 44 (12/12) | 47.5 (11/12) | 0.39 (16) | 0.39 (12) |
| GPT-6 Luna, memory | 0.881 | - | 18.5 (24/24) | 17 (24/24) | 20 (24/24) | 14 (24/24) | 23 (12/12) | 26 (12/12) | 0.24 (16) | 0.24 (12) |
| GPT-6 Luna, history | 0.905 | - | 25.5 (24/24) | 23 (24/24) | 25 (24/24) | 14 (24/24) | 38 (12/12) | 35.5 (12/12) | 0.37 (16) | >0.40 (12) |
| GPT-6 Luna, low reasoning, memory | - | - | 19 (24/24) | 18 (24/24) | 21 (24/24) | 14.5 (24/24) | 24 (12/12) | 27 (12/12) | 0.26 (16) | 0.25 (12) |
| GPT-6 Luna, low reasoning, history | - | - | 22.5 (24/24) | 18 (24/24) | 22 (24/24) | 13 (24/24) | 27 (12/12) | 27.5 (12/12) | 0.25 (16) | 0.26 (12) |
| Claude Sonnet 5.5*†, memory | 0.882 | - | 26.5 (8/8) | 17 (8/8) | 29.5 (8/8) | 14 (8/8) | 27 (4/4)‡ | 27.5 (4/4)‡ | 0.24 (8) | 0.22 (4)‡ |
| Claude Sonnet 5.5*†, history | 0.884 | - | 27 (2/2)‡ | 15.5 (2/2)‡ | 27 (2/2)‡ | 13 (2/2)‡ | 24 (1/1)‡ | 28 (1/1)‡ | 0.26 (8) | 0.23 (1)‡ |
| Gemini 3.5 Flash Lite, memory | 0.877 | - | 18.5 (24/24) | 17 (24/24) | 19 (24/24) | 14 (24/24) | 26 (12/12) | 28 (12/12) | 0.27 (16) | 0.26 (12) |
| Gemini 3.5 Flash Lite, history | 0.916 | - | 36.5 (21/24) | 21 (24/24) | 43.5 (24/24) | 19 (24/24) | 52.5 (11/12) | 63.5 (11/12) | >0.42 (16) | >0.40 (12) |


: Every model and prompt. Next, TP: accuracy at temperature 0 on the rows where TP predicts (Optimize makes the same prediction as TP on these rows). P(top): probability of writing the most frequent name at 5, 6 and 7 slots (7 open models from exact log-probabilities, Qwen2.5 Coder 32B from 20 temperature-1 samples); "-" where no probability estimates are available or the model was not run. Rounds: median round to convergence on 2015 and 2018 seeds at N = 24, 48, 96; ">75" no median reached; in brackets converged over played games. Critical mass: committed share at which half the games flip, in the paper design (N = 24, games in brackets) and the 2018 design; ">x" not reached up to the largest share tested (0.42 in paper design, 0.40 in 2018 design). §People: authors' Fig. 4 bands, not recomputed. \*Claude Sonnet 5.5 falls back on up to 14.24 percent of decisions; no claim rests on it. †Replayed on a subset of recorded rows (Appendix C). ‡Preliminary cell with fewer than 8 finished games, excluded from all headline counts.

```{=latex}
\newpage
```

| Agent | 2015 N=24 | 2015 N=48 | 2015 N=96 | 2018 N=24 | 2018 N=48 | 2018 N=96 | Crit. mass, paper | Crit. mass, 2018 |
|:----------------|----------:|----------:|----------:|----------:|----------:|----------:|-------:|-------:|
| Gemma 4 26B A4B, memory | [17, 24.5] | [16.5, 18] | [20, 21] | [14, 15] | [22, 25] | [24.5, 29] | [0.25, 0.26] | [0.27, 0.28] |
| Gemma 4 26B A4B, history | [>75, >75] | [>75, >75] | [>75, >75] | [35, >75] | [>75, >75] | [>75, >75] | n/a | n/a |
| Llama 3.3 70B, memory | [17, 25.5] | [16, 18] | [19, 19] | [13, 16] | [21, 26] | [23, 30] | [0.24, 0.27] | [0.26, 0.27] |
| Llama 3.3 70B, history | [21.5, 37.5] | [19.5, 24] | [24, 25] | [13.5, 17] | [27.5, 37] | [34.5, 44.5] | [0.20, 0.35] | [0.28, 0.36] |
| Qwen2.5 Coder 32B, memory | [18, 27] | [18, 23] | [32.5, >75] | [15, 16] | [24.5, 33.5] | [31, 51.5] | [0.12, 0.21] | [0.21, 0.27] |
| Qwen2.5 Coder 32B, history | [41, >75] | [30, 70] | [65, 67] | [18, 37.5] | [75, >75] | [>75, >75] | n/a | n/a |
| Llama 4 Scout 17B, memory | [16, 24] | [17, 18.5] | [19, 19.5] | [15, 16] | [22, 24.5] | [24, 30] | [0.24, 0.29] | [0.29, 0.30] |
| Llama 4 Scout 17B, history | [35, 54] | [58, >75] | [62, 72] | [18, 36.5] | [48, 68.5] | [63, >75] | n/a | n/a |
| DeepSeek V4.1 Flash, memory | [15, 28] | [16, 22] | [22, 23.5] | [14, 15] | [22, 33]‡ | [29, 41]‡ | [0.22, 0.26] | [0.23, 0.23]‡ |
| DeepSeek V4.1 Flash, history | - | - | - | - | - | - | - | - |
| Qwen3.8 27B, memory | [16, 26.5] | [17, 24] | [20, 20] | [14, 14.5] | [23.5, 32] | [28.5, 36.5] | [0.19, 0.23] | [0.21, 0.25] |
| Qwen3.8 27B, history | [17, 34] | [20, 45] | [26, 28] | [15, 18] | [34, 49.5] | [44, 64] | n/a | n/a |
| GLM 5.3, memory | [15, 25]‡ | [18, 22]‡ | [22, 24]‡ | [14, 15]‡ | [24, 34]‡ | [27, 30]‡ | [0.22, 0.24]‡ | [0.20, 0.23]‡ |
| Inkling 2 Small, memory | [15, 30]‡ | [17, 21]‡ | [22, 22]‡ | [14, 15]‡ | [24, 30]‡ | [25, 35]‡ | [0.23, 0.26]‡ | [0.27, 0.27]‡ |
| gpt-oss 120B, memory | [13, 33.5] | [19, 25] | [24, 26] | [13, 17] | [25, 37]‡ | [30, 43]‡ | [0.22, 0.23] | [0.17, 0.23]‡ |
| gpt-oss 120B, history | [18, 33]‡ | [19, 21]‡ | [39, 43]‡ | [14, 16]‡ | [43, 43]‡ | [45, 45]‡ | [0.29, 0.31] | [0.29, 0.29]‡ |
| GLM 4.7 Flash, memory | [>75, >75] | [>75, >75] | [>75, >75] | [>75, >75] | [>75, >75] | [>75, >75] | n/a | n/a |
| GLM 4.7 Flash, history | [>75, >75] | [>75, >75] | [>75, >75] | [>75, >75] | [>75, >75]‡ | [>75, >75]‡ | n/a | n/a‡ |
| Mistral Small 3.1 24B, memory | [16, 28] | [18, 25.5] | [24, 26] | [14, 15] | [24.5, 28.5] | [29, 35] | [0.19, 0.23] | [0.23, 0.25] |
| Mistral Small 3.1 24B, history | [22.5, 43] | [39, 52.5] | [>75, >75] | [19, 24] | [46.5, 70.5] | [52.5, >75] | [0.21, 0.38] | [0.31, 0.38] |
| Llama 3.1 8B, memory | [>75, >75] | [>75, >75] | [>75, >75] | [>75, >75] | [>75, >75] | [>75, >75] | n/a | n/a |
| Llama 3.1 8B, history | [>75, >75] | [>75, >75] | [>75, >75] | [>75, >75] | [>75, >75] | [>75, >75]‡ | n/a | n/a |
| Claude Haiku 5.5, memory | [15, 22] | [16, 20] | [23.5, 25] | [14, 15] | [21.5, 27.5] | [25.5, 30] | [0.24, 0.27] | [0.24, 0.27] |
| Claude Haiku 5.5, history | [15, 35] | [22, 25] | [39, 45] | [13, 16] | [31, 52] | [34.5, 41.5] | n/a | n/a |
| GLM 5.3 Flash, memory | [15, 24] | [16, 21] | [21, 22] | [14, 15] | [22, 27.5] | [25, 32] | [0.24, 0.26] | [0.24, 0.26] |
| GLM 5.3 Flash, history | [18, 41] | [21, 34] | [34, 39] | [15, 20] | [40, 54] | [43.5, 54.5] | [0.38, 0.41] | n/a |
| GPT-6 Luna, memory | [15, 24] | [17, 21] | [19, 20] | [13.5, 15] | [21, 25.5] | [23.5, 28.5] | [0.22, 0.25] | [0.23, 0.25] |
| GPT-6 Luna, history | [16, 31] | [20, 28] | [24, 26] | [13, 15] | [29.5, 40] | [31.5, 41] | [0.29, 0.41] | n/a |
| GPT-6 Luna, low reasoning, memory | [15, 25] | [17, 21] | [21, 22] | [14, 15] | [22.5, 28] | [24.5, 30] | [0.24, 0.26] | [0.24, 0.26] |
| GPT-6 Luna, low reasoning, history | [15, 27] | [16, 23] | [22, 23] | [13, 13] | [23, 31] | [26, 30.5] | [0.24, 0.26] | [0.24, 0.27] |
| Claude Sonnet 5.5*, memory | [15, 28] | [17, 19] | [28, 31] | [14, 15] | [25, 33]‡ | [24, 33]‡ | [0.23, 0.26] | [0.20, 0.23]‡ |
| Claude Sonnet 5.5*, history | [15, 39]‡ | [14, 17]‡ | [25, 29]‡ | [13, 13]‡ | [24, 24]‡ | [28, 28]‡ | [0.23, 0.28] | [0.23, 0.23]‡ |
| Gemini 3.5 Flash Lite, memory | [14.5, 27] | [16, 25] | [19, 20] | [14, 14.5] | [23, 31] | [26, 32] | [0.25, 0.28] | [0.24, 0.28] |
| Gemini 3.5 Flash Lite, history | [20, 49] | [20, 30.5] | [40, 48] | [14.5, 21] | [45.5, 63.5] | [60.5, 72.5] | n/a | n/a |


: 95 percent bootstrap percentile intervals for every language-model rounds cell (2,000 resamples over games, nearest-order quantile, unconverged games counted as 76) and critical-mass cell (paper design: 2,000 resamples over games; 2018 design: 1,000 resamples over games). "n/a" indicates no crossing of 0.5 in the point estimate or fewer than 95 percent of resamples crossing 0.5; "-" indicates not run. \*Claude Sonnet 5.5 (reported apart). ‡Preliminary cell with fewer than 8 finished games.

```{=latex}
\end{landscape}
```

```{=latex}
\newpage
\begin{landscape}
```

# Appendix B: convergence and critical mass for every model {-}

```{=latex}
\begin{center}
\includegraphics[height=0.74\textheight,keepaspectratio]{figures/fig3_convergence_seeded.png}
\captionof{figure}{The human study's Fig. 4A for every model, seeded with the first 12 rounds of the 2015 (left) and 2018 (right) games. Mean round to convergence with SD over converged games at N = 24 (circles), 48 (triangles) and 96 (squares); open markers: history prompt; green band: people, 20 to 30 rounds from the authors' unseeded protocol; pink rows: Perplexity models, black rows: Workers AI models. Right of each panel: converged over games played. The unseeded panel for the rule agents is omitted. Claude Sonnet 5.5 falls back on up to 14.24 percent of decisions; no claim rests on it.}
\end{center}
```

```{=latex}
\newpage
```

```{=latex}
\begin{center}
\includegraphics[height=0.82\textheight,keepaspectratio]{figures/fig4_critical_mass.png}
\captionof{figure}{Our adaptation of the human study's Fig. 4B for every model (paper design, N = 24, 40 rounds): final share of learners on the committed players' name against the committed share. Solid: memory prompt; dashed: history prompt; orange, green, grey and blue lines: the four rule agents; pink: Perplexity models, black: Workers AI models; green band: people, 20 to 25 percent (authors' Fig. 4). Claude Sonnet 5.5 falls back on a share of decisions given under Robustness and caveats; no claim rests on it.}
\end{center}
```

```{=latex}
\end{landscape}
```

# Appendix C: models, run dates and further method notes {-}

| Model | Provider | Model id at provider | Run dates (UTC) |
|:------|:---------|:---------------------|:----------------|
| Gemma 4 26B A4B | Workers AI | `@cf/google/gemma-4-26b-a4b-it` | 2026-11-25 to 2026-11-30 |
| Llama 3.3 70B fp8 | Workers AI | `@cf/meta/llama-3.3-70b-instruct-fp8-fast` | 2026-11-25 to 2026-11-27 |
| Qwen2.5 Coder 32B | Workers AI | `@cf/qwen/qwen2.5-coder-32b-instruct` | 2026-11-25 to 2026-11-30 |
| Llama 4 Scout 17B | Workers AI | `@cf/meta/llama-4-scout-17b-16e-instruct` | 2026-11-25 to 2026-12-01 |
| DeepSeek V4.1 Flash (no thinking) | Workers AI | `@cf/deepseek-ai/deepseek-v4.1-flash-1017` | 2026-11-27 to 2026-12-01 |
| Qwen3.8 27B (no thinking) | Workers AI | `@cf/qwen/qwen3.8-27b` | 2026-11-25 to 2026-12-01 |
| GLM 5.3 (low effort) | Workers AI | `@cf/zai-org/glm-5.3` | 2026-11-27 to 2026-11-30 |
| Inkling 2 Small (low effort) | Workers AI | `@cf/thinkingmachines/inkling-2-small` | 2026-11-27 to 2026-12-01 |
| gpt-oss 120B (low effort) | Workers AI | `@cf/openai/gpt-oss-120b` | 2026-11-27 to 2026-12-01 |
| GLM 4.7 Flash (no thinking) | Workers AI | `@cf/zai-org/glm-4.7-flash` | 2026-11-27 to 2026-12-01 |
| Mistral Small 3.1 24B | Workers AI | `@cf/mistralai/mistral-small-3.1-24b-instruct` | 2026-11-25 to 2026-12-01 |
| Llama 3.1 8B fp8 | Workers AI | `@cf/meta/llama-3.1-8b-instruct-fp8-fast` | 2026-11-25 to 2026-12-01 |
| Claude Haiku 5.5 (no thinking) | Perplexity | `anthropic/claude-haiku-5-5` | 2026-12-01 |
| GLM 5.3 Flash (no thinking) | Perplexity | `perplexity/glm-5.3-flash` | 2026-12-01 |
| GPT-6 Luna (no reasoning) | Perplexity | `openai/gpt-6-luna` | 2026-12-01 |
| GPT-6 Luna (low reasoning) | Perplexity | `openai/gpt-6-luna` | 2026-12-01 to 2026-12-02 |
| Claude Sonnet 5.5 (no thinking) | Perplexity | `anthropic/claude-sonnet-5-5` | 2026-12-01 |
| Gemini 3.5 Flash Lite | Perplexity | `google/gemini-3.5-flash-lite` | 2026-12-01 to 2026-12-03 |


: Exact provider model ids and UTC run dates from the run ledgers for all 18 labels (17 models).

**Rule agents against SI Table S8.** On the unseeded protocol, Optimize (newest-name ties), Imitate, Luce and TP reproduce the convergence rounds of SI Table S8 within 0.51 rounds across 12 cells (3,000 games per cell). With random ties, as the human study states, our Optimize converges 1.4 to 1.7 rounds faster than published (14.4 to 15.2). We use random ties in game simulations and newest-name ties in next-choice scoring, where only newest-name ties reproduce the published 75.2 percent (ours: 75.2). Which rule the paper should use is open.

**Replay subsets.** DeepSeek V4.1 Flash (6,110 rows with the memory prompt, 5,314 with the history prompt), GLM 5.3 (3,905 rows, memory prompt only), gpt-oss 120B (5,579 rows with the memory prompt, 5,314 with the history prompt), Inkling 2 Small (3,399 rows, memory prompt only) and Claude Sonnet 5.5 (5,579 rows with the memory prompt, 5,314 with the history prompt) were replayed on a subset of the 23,852 recorded rows (TP rows number 1,151 to 1,991 of 8,868). Gemini 3.5 Flash Lite was replayed on all 23,852 rows for both prompts. GPT-6 Luna with low reasoning was not replayed because the API permits only temperature 1 when reasoning is enabled. Absolute all-rows accuracy is quoted only for models replayed on every row, and each model's difference from TP is taken on its own TP rows.

**Games and files.** Of 198 convergence cells, the smallest holds 1 game and the largest 40; 33 rounds cells, 2 paper-design critical-mass cells and 8 2018-design critical-mass cells hold fewer than 8 games and are flagged preliminary. One file (Llama 3.3 70B, history prompt) contains 202 lines for 165 distinct games (37 games played twice with different outcomes); we keep the first line per unit key. All rounds and critical-mass cells were recomputed from raw game files and match the summary tables.

**Reply caps.** 16 tokens for most models, 32 for Claude Sonnet 5.5, 400 for GLM 5.3 Flash and 1,024 for GPT-6 Luna with low reasoning; a reply cut off at the cap is parsed as it stands.

# Appendix D: runs on a second hosting stack {-}

[APPENDIX D TBD: separate Modal runs of the cut-off history-prompt cells for GLM 4.7 Flash and Llama 3.1 8B (other weight build, sampler defaults and chat template; DeepSeek V4.1 Flash was not run with the history prompt). No Modal game converged and no GLM 4.7 Flash critical-mass group flipped. They appear in no table or figure above and no claim rests on them.]
