# Language models in the naming game: memory format separates individual choice from group conventions

Milan Gorislavets & Kamilya Mukh (3 Dec 2026, for Charles Yang). Results: https://research.gorislavets.com/naming-game-open-models/ | Code: https://github.com/themilan1337/naming-game-agents

**What ran.** The naming game of Guilbeault, Caplan and Yang (PNAS 2026): complete network, 12-name memory, agents seeded with the first 12 rounds of recorded players. 17 language models (18 settings: 12 on Cloudflare Workers AI, 5 through the Perplexity API) play under two formats of the same 12-round experience: `memory` (the 12 remembered names, newest first) and `history` (the last 12 own/partner rounds; our design, not yours). Games run at temperature 1; next-choice replays at temperature 0. Rule agents are our simulation (optimizing with random ties). Table: median rounds from the start of the game (unconverged by round 75 counts as 76, shown `>75`); critical mass in your N = 24 design (`>0.42` = no flip up to 0.42; in the 2018 design on the page, `>0.40`). `*` Claude Sonnet 5.5 (see Limits); `‡` preliminary cell (under 8 games), left out of headline counts.

<!-- table:start -->
| Agent | Rounds 2015, N = 24 / 48 / 96, memory | history | Critical mass, memory | history |
|---|---|---|---|---|
| People | 20 to 30 | | 0.20 to 0.25 | |
| Optimize (rule agent) | 21 / 18 / 22 | | 0.27 | |
| Imitate (rule agent) | 25 / 20 / 26 | | 0.12 | |
| Luce (rule agent) | >75 / 67 / >75 | | 0.15 | |
| Threshold (TP) (rule agent) | 52 / 37 / 66 | | 0.24 | |
| Gemma 4 26B A4B | 21 / 17 / 21 | >75 / >75 / >75 | 0.26 | >0.42 |
| Llama 3.3 70B fp8 | 22 / 16 / 19 | 30.5 / 22.5 / 24 | 0.25 | 0.30 |
| Qwen2.5 Coder 32B | 22.5 / 18.5 / 60 | 62.5 / 36 / 66 | 0.16 | >0.42 |
| Llama 4 Scout 17B | 20.5 / 17 / 19 | 47 / 64 / 68.5 | 0.27 | >0.42 |
| DeepSeek V4.1 Flash (no thinking) | 23.5 / 17 / 23 | - | 0.24 | - |
| Qwen3.8 27B (no thinking) | 20 / 18 / 20 | 31 / 26 / 27 | 0.21 | 0.39 |
| GLM 5.3 (low effort) | 20.5‡ / 19‡ / 22‡ | - | 0.23‡ | - |
| Inkling 2 Small (low effort) | 21.5‡ / 18.5‡ / 22‡ | - | 0.25‡ | - |
| gpt-oss 120B (low effort) | 17 / 20.5 / 25 | 25.5‡ / 20‡ / 41‡ | 0.23 | 0.30 |
| GLM 4.7 Flash (no thinking) | >75 / >75 / >75 | >75 / >75 / >75 | >0.42 | >0.42 |
| Mistral Small 3.1 24B | 20.5 / 19 / 25 | 38 / 49.5 / >75 | 0.20 | 0.28 |
| Llama 3.1 8B fp8 | >75 / >75 / >75 | >75 / >75 / >75 | >0.42 | >0.42 |
| Claude Haiku 5.5 (no thinking) | 19 / 17 / 24 | 28 / 23.5 / 42 | 0.25 | 0.40 |
| GLM 5.3 Flash (no thinking) | 18.5 / 17 / 21.5 | 32 / 23 / 35.5 | 0.25 | 0.39 |
| GPT-6 Luna (no reasoning) | 18.5 / 17 / 20 | 25.5 / 23 / 25 | 0.24 | 0.37 |
| GPT-6 Luna (low reasoning) | 19 / 18 / 21 | 22.5 / 18 / 22 | 0.26 | 0.25 |
| Claude Sonnet 5.5 (no thinking)* | 26.5 / 17 / 29.5 | 27‡ / 15.5‡ / 27‡ | 0.24 | 0.26 |
| Gemini 3.5 Flash Lite | 18.5 / 17 / 19 | 36.5 / 21 / 43.5 | 0.27 | >0.42 |
<!-- table:end -->

**1. Dissociation across levels.** Neither prompt matches people at both levels. Shown the 12 remembered names (`memory`), models choose like your optimizing rule at 5 to 7 slots (5 of 8 open models with choice-probability estimates, 7 from exact log-probabilities and Qwen2.5 Coder 32B from 20 temperature-1 samples, sit above the human 95% interval at 0.74 to 0.97 vs people 0.55 / 0.65 / 0.73), yet groups converge near the human pace and tip near 0.20 to 0.25. Shown their own `history` of rounds, 5 of 8 sit within 0.10 of people at 5 to 7 slots and the best 6 of 14 settings beat TP on next choice by 2.6 to 3.7 points, yet groups converge more slowly in 10 of 11 comparable models and tip later or never.

**2. Next choice (Fig. 3) and rounds (Fig. 4A).** On the 8,868 rounds-13+ choices where TP predicts, TP is right 0.879; at temperature 0, 15 of 30 settings (Sonnet excluded) score within 0.02 of that (0.553 to 0.916). With `memory`, 13 of 15 non-preliminary settings converge on 2015 seeds (17 to 23.5 rounds at N = 24, 16 to 20.5 at N = 48; 11 of 13 decided settings converge across all six size-by-set cells), like Optimize (21 / 18 / 22); GLM 4.7 Flash and Llama 3.1 8B never converged. With `history`, 6 of 13 decided settings leave a cell below 50% convergence; only GPT-6 Luna (no reasoning) sits inside 20 to 30 at all three sizes. Seeded TP is slower (52 / 37 / 66) because the 12 seed rounds count in total rounds and start from mixed memories below 8 of 12 slots.

**3. Critical mass (Fig. 4B) and robustness.** Under unrounded crossings in your N = 24 design, 6 of 15 `memory` settings tip strictly inside 0.20 to 0.25 (Llama 3.3 70B at 0.2504 and Haiku 5.5 at 0.2526 sit just above; 13 of 15 within 0.05; Optimize 0.27, TP 0.24). With `history`, 14 of 14 settings tip above 0.25 unrounded (12 at 0.30 or higher; 6 do not flip; GPT-6 Luna low reasoning is closest at 0.2504, with no probabilities or T = 0 replay). Five perturbations on GPT-6 Luna (unlabeled paraphrase, label control restoring "You are one player in a naming game.", neutral pseudo-names, temperatures 0 and 0.5; 240 convergence games, 120-reply recognition probe) preserve the memory-vs-history split: only the naming-game label shifts memory critical mass by roughly half to one committed player (8 games).

**Limits.** Sonnet 5.5 falls back to the newest remembered name on 1 to 14% of decisions and is outside all counts. Preliminary cells (`‡`, under 8 games: GLM 5.3, Inkling 2 Small, gpt-oss 120B history, DeepSeek 2018 N = 48/96) neither pass nor fail a setting. At N = 24, 195 of 1,528 convergence games ended in one round (111 of 500 Perplexity, 84 of 1,028 Workers AI). Unconverged cells mean not shown to converge under this prompt and parser. Cut-off Workers AI history cells (GLM 4.7 Flash, Llama 3.1 8B) finished on Modal and sit only in the page appendix; DeepSeek V4.1 Flash has no history games. People cells are your Fig. 4 bands, not recomputed.

References: Guilbeault, Caplan, Yang, PNAS 123(17):e2508061123 (2026); Centola and Baronchelli, PNAS 112(7):1989 (2015); Centola, Becker, Brackbill, Baronchelli, Science 360(6393):1116 (2018).
