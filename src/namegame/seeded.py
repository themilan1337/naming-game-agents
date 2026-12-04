"""Games whose players start from the first rounds of the recorded human games.

Yang (call of 25 Nov 2026): without seeding, all language-model agents share one prior and settle
on one default name in two rounds. His fix: load each agent's memory with roughly the first 10 to 12
rounds of names from the human games, then let the agents play.

* ``human_seed_bank``: per recorded game, the first ``n_pairs`` valid (own name, heard name) pairs
  of every non-committed player. Rounds in which either player gave no answer ("na") are not
  pairs. A player with fewer than ``n_pairs`` valid pairs is left out.
* ``draw_seeds``: the seeds of a simulated game of N players, taken from ONE recorded game of about
  that size (its valid players within 20 percent of N) when there is one, else from several games
  put together; missing seats are filled by drawing players again from the same games.
* ``seed_agents``: every agent is loaded by replaying the same pairs through its own memory rule
  (``agent.update``), so a threshold, an imitating, an optimizing and a language-model agent start
  from the same human experience. A language-model agent also gets the pairs as its history.
* ``play_seeded``: rounds on a complete network until the network converges (at most ``tol``
  players, among those that are not committed, write another name than the most used one, as in
  SI Table S8) or ``max_rounds`` rounds have been played; ``new_name`` makes the same check for a
  committed minority's name (a flip).
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from collections.abc import Sequence
from concurrent.futures import Executor
from dataclasses import dataclass, field

from .agents import Agent, ConfederateAgent
from .empirical import Interaction
from .networks import Network
from .sim import RoundStats, _play_round

Pairs = list[tuple[str, str]]  # (own name, heard name), oldest first


def human_seed_bank(
    experiments: dict[str, list[Interaction]], source: str, n_pairs: int = 12
) -> dict[str, list[Pairs]]:
    """exp_id -> one pair list per non-committed player of the games of ``source``
    (``"CB2015"`` or ``"CBBB2018"``)."""
    bank: dict[str, list[Pairs]] = {}
    for exp_id, rows in experiments.items():
        if not rows or rows[0].source != source:
            continue
        per: dict[str, Pairs] = defaultdict(list)
        for r in rows:
            for pid, name, other, confed in (
                (r.a_id, r.a_name, r.b_name, r.a_confed),
                (r.b_id, r.b_name, r.a_name, r.b_confed),
            ):
                if confed or "na" in (name, other) or len(per[pid]) >= n_pairs:
                    continue
                per[pid].append((name, other))
        bank[exp_id] = [v for v in per.values() if len(v) == n_pairs]
    return bank


def draw_seeds(
    bank: dict[str, list[Pairs]], n: int, rng: random.Random
) -> tuple[list[str], list[Pairs]]:
    """Seeds for ``n`` players: (ids of the recorded games used, one pair list per player)."""
    ids = sorted(bank)
    near = [i for i in ids if abs(len(bank[i]) - n) <= 0.2 * n]
    if near:
        used = [rng.choice(near)]
    else:
        order = ids[:]
        rng.shuffle(order)
        used, total = [], 0
        for i in order:
            used.append(i)
            total += len(bank[i])
            if total >= n:
                break
    players = [p for i in used for p in bank[i]]
    if len(players) >= n:
        picked = rng.sample(players, n)
    else:
        picked = players + rng.choices(players, k=n - len(players))
    return used, picked


def seed_agents(agents: Sequence[Agent], seeds: Sequence[Pairs]) -> None:
    for agent, pairs in zip(agents, seeds, strict=True):
        for own, heard in pairs:
            agent.update(own, heard)


@dataclass
class SeededRun:
    rounds: list[RoundStats] = field(default_factory=list)
    converged_round: int | None = None  # first round after the seeds with <= tol deviating learners
    final_names: Counter = field(default_factory=Counter)  # names of learners in the last round

    @property
    def n_rounds(self) -> int:
        return len(self.rounds)


def play_seeded(
    agents: Sequence[Agent | ConfederateAgent],
    net: Network,
    rng: random.Random,
    max_rounds: int,
    tol: int = 2,
    executor: Executor | None = None,
    new_name: str | None = None,
    stop_at_convergence: bool = True,
) -> SeededRun:
    """Play rounds; with ``new_name`` the target is that name (a flip) instead of any one name."""
    run = SeededRun()
    for t in range(1, max_rounds + 1):
        names, n_pairs, matches = _play_round(agents, net, rng, executor)
        counts = Counter(names)
        n_new = counts.get(new_name, 0) if new_name else 0
        target = n_new if new_name else (counts.most_common(1)[0][1] if counts else 0)
        run.rounds.append(
            RoundStats(
                top_share=max(counts.values()) / len(names) if names else 0.0,
                n_names=len(counts),
                success_rate=matches / n_pairs if n_pairs else 0.0,
                new_share=n_new / len(names) if names else 0.0,
            )
        )
        run.final_names = counts
        if run.converged_round is None and names and len(names) - target <= tol:
            run.converged_round = t
            if stop_at_convergence:
                break
    return run
