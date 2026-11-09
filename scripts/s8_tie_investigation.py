"""Why does the optimizing agent with random ties converge faster than SI Table S8?

The paper's text says the optimizing agent breaks ties at random, but the match with Table S8 holds
only with most-recent ties. This script reruns the Table S8 setting for the optimizing agent with
every tie rule and, for random ties, one change at a time (memory size, size of the first-name pool,
convergence tolerance), 3,000 runs per cell, and counts how often the agent faces a tie.
Nothing is tuned: each row is one setting, printed next to the published mean.

  uv run python scripts/s8_tie_investigation.py [--sims 3000] [--processes 4]
"""

from __future__ import annotations

import argparse
import csv
import random
import statistics as st
from multiprocessing import Pool
from pathlib import Path

from namegame.agents import OptimizingAgent, _top_names
from namegame.experiments import TABLE_S8
from namegame.networks import make_network
from namegame.sim import run_emergence

ROOT = Path(__file__).resolve().parents[1]
STATS = {"choices": 0, "ties": 0}


class TieAgent(OptimizingAgent):
    """Optimizing agent with a tie rule: random, recent (newest copy wins), oldest, alpha."""

    def __init__(self, m: int, tie: str) -> None:
        super().__init__(m, (), "random")
        self.tie = tie

    def choose(self, rng: random.Random) -> str:
        top = _top_names(self.memory)  # tied names, newest copy first
        STATS["choices"] += 1
        if len(top) == 1:
            return top[0]
        STATS["ties"] += 1
        if self.tie == "random":
            return rng.choice(top)
        if self.tie == "recent":
            return top[0]
        if self.tie == "oldest":
            return top[-1]
        if self.tie == "alpha":
            return min(top)
        raise ValueError(self.tie)


def task(args: tuple) -> dict:
    name, tie, m, w, tol, n, sims = args
    net = make_network("complete", n)
    rng = random.Random(f"s8-tie|{name}|{tie}|{m}|{w}|{tol}|{n}")
    STATS["choices"] = STATS["ties"] = 0
    rounds = []
    for _ in range(sims):
        r = run_emergence(
            lambda _i, _rng: TieAgent(m, tie), net, m, rng, max_rounds=75, tol=tol, w=w
        ).converged_round
        if r is not None:
            rounds.append(r)
    pub = TABLE_S8[("optimize", n)]
    mean = st.mean(rounds)
    return {
        "setting": name, "tie_rule": tie, "M": m, "W_first_names": w, "tol": tol, "N": n,
        "n_sims": sims, "n_converged": len(rounds), "mean_rounds": round(mean, 2),
        "sd_rounds": round(st.pstdev(rounds), 2), "published_mean": pub[0],
        "diff": round(mean - pub[0], 2), "se": round(st.stdev(rounds) / len(rounds) ** 0.5, 2),
        "mean_if_counted_from_0": round(mean - 1, 2),
        "tie_share_of_choices": round(STATS["ties"] / max(1, STATS["choices"]), 4),
    }  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=3000)
    ap.add_argument("--processes", type=int, default=4)
    ap.add_argument(
        "--out", default=str(ROOT / "results/three_experiments/s8_tie_investigation.csv")
    )
    a = ap.parse_args()
    settings = [("base", t, 12, 10, 2) for t in ("random", "recent", "oldest", "alpha")]
    settings += [(f"M={m}", "random", m, 10, 2) for m in (10, 11, 13, 14)]
    settings += [(f"W={w}", "random", 12, w, 2) for w in (5, 20)]
    settings += [(f"tol={t}", "random", 12, 10, t) for t in (0, 1, 3)]
    tasks = [
        (f"{nm}", t, m, w, tol, n, a.sims) for nm, t, m, w, tol in settings for n in (24, 48, 96)
    ]
    with Pool(a.processes) as pool:
        rows = pool.map(task, tasks, chunksize=1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(
            r["setting"],
            r["tie_rule"],
            r["N"],
            r["mean_rounds"],
            "vs",
            r["published_mean"],
            r["diff"],
        )


if __name__ == "__main__":
    main()
