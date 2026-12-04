"""Items 4 and 5 tables: rounds to convergence and critical mass, rule agents and language models.

Reads ``results/three_experiments/rules/*.csv`` (rule agents) and
``results/three_experiments/llm/{conv,cm}_*.jsonl`` (``seeded_runs.py``), and the recorded human
games, and writes ``results/three_experiments/item4_convergence.csv``,
``item4_human_reference.csv``, ``item5_critmass.csv`` (flip probability per committed count) and
``item5_tipping_points.csv`` (the committed fraction at which half of the games flip, with a
95 percent interval that resamples whole games).

Rounds are counted from the start of the human game: ``total_round`` = 12 seed rounds + rounds
played. A game that has not converged within 75 rounds counts as 76 for medians.
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from namegame import empirical as emp

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/three_experiments"
DATA = ROOT / "data/cache/ref/NameGame-2015-2018-all.tsv"
RULE_NAMES = {
    "threshold": "Threshold",
    "imitate": "Imitating",
    "optimize": "Optimizing (random ties)",
    "optimize_recent_tie": "Optimizing (newest-name ties)",
    "luce": "Luce",
}
CAP = 76  # rounds counted for a game that did not converge within 75


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def load_llm(prefix: str) -> list[dict]:
    rows, seen = [], set()
    for p in sorted((OUT / "llm").glob(f"{prefix}_*.jsonl")):
        for line in p.read_text().splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec["unit"] in seen:
                continue
            seen.add(rec["unit"])
            rows += rec["rows"]
    return rows


def tag(r: dict) -> tuple:
    """(type, display name, prompt, temperature) of a result row."""
    if r["agent"] in RULE_NAMES and "prompt" not in r:
        return "rule", RULE_NAMES[r["agent"]], "", ""
    return "llm", r["agent"], r["prompt"], str(r["temperature"])


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / d
    return c - h, c + h


def median_ci(x: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    meds = np.median(x[rng.integers(0, len(x), size=(n_boot, len(x)))], axis=1)
    lo, hi = np.quantile(meds, [0.025, 0.975], method="nearest")
    return float(np.median(x)), float(lo), float(hi)


def convergence_table(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for r in rows:
        groups[(*tag(r), r["set"], int(r["n"]))].append(r)
    out = []
    for (typ, agent, prompt, temp, src, n), rs in sorted(groups.items()):
        tot = np.array([int(r["total_round"]) if r["total_round"] != "" else CAP for r in rs])
        conv = np.array([r["total_round"] != "" for r in rs])
        lo_c, hi_c = wilson(int(conv.sum()), len(rs))
        med, lo, hi = median_ci(tot)
        out.append(
            {
                "type": typ,
                "agent": agent,
                "prompt": prompt,
                "temperature": temp,
                "set": src,
                "N": n,
                "n_games": len(rs),
                "n_converged": int(conv.sum()),
                "converged_share": round(conv.mean(), 3),
                "converged_lo": round(lo_c, 3),
                "converged_hi": round(hi_c, 3),
                "median_total_round": med,
                "median_lo": lo,
                "median_hi": hi,
                "mean_total_round_converged": round(float(tot[conv].mean()), 1)
                if conv.any()
                else "",
                "q25": float(np.quantile(tot, 0.25)),
                "q75": float(np.quantile(tot, 0.75)),
            }  # fmt: skip
        )
    return out


def human_reference() -> list[dict]:
    ex = emp.load_interactions(DATA)
    out = []
    for src_name, src in (("2015", "CB2015"), ("2018", "CBBB2018")):
        per_game = []
        for eid, rows in ex.items():
            if rows[0].source != src:
                continue
            by = defaultdict(list)
            players = set()
            for r in rows:
                for pid, rd, nm, cf in (
                    (r.a_id, r.a_round, r.a_name, r.a_confed),
                    (r.b_id, r.b_round, r.b_name, r.b_confed),
                ):
                    players.add(pid)
                    if not cf and nm != "na":
                        by[rd].append(nm)
            first = None
            for rd in sorted(by):
                c = Counter(by[rd])
                if len(by[rd]) >= 10 and len(by[rd]) - c.most_common(1)[0][1] <= 2:
                    first = rd
                    break
            window = max((rd for rd in by if len(by[rd]) >= 10), default=0)
            per_game.append((eid, len(players), first, window))
        for eid, n, first, window in per_game:
            out.append({"set": src_name, "game": eid, "players": n, "recorded_rounds": window,
                        "converged_round": first if first is not None else ""})  # fmt: skip
    return out


def paired_with_humans(rows: list[dict], human: list[dict]) -> list[dict]:
    """For every recorded game that seeded simulated games alone: did the people converge within
    the rounds that were recorded, and what share of the simulated games seeded from that game
    converged within the same number of rounds, per agent."""
    hum = {h["game"].split("-")[1]: h for h in human}
    groups = defaultdict(list)
    for r in rows:
        if "+" in r["seed_games"]:
            continue
        groups[(*tag(r), r["set"], int(r["n"]), r["seed_games"])].append(r)
    out = []
    for (typ, agent, prompt, temp, src, n, gid), rs in sorted(groups.items()):
        h = hum.get(gid)
        if h is None or len(rs) < 5:
            continue
        win = int(h["recorded_rounds"])
        within = np.mean([r["total_round"] != "" and int(r["total_round"]) <= win for r in rs])
        out.append({"type": typ, "agent": agent, "prompt": prompt, "temperature": temp, "set": src,
                    "N": n, "seed_game": gid, "human_players": h["players"],
                    "recorded_rounds": win, "human_converged": int(h["converged_round"] != ""),
                    "human_round": h["converged_round"], "sim_games": len(rs),
                    "sim_share_converged_in_window": round(float(within), 3)})  # fmt: skip
    return out


def curve(games: dict, ks: list[int]) -> list[float]:
    """Flip probability per k for a list of games ({k: flipped})."""
    return [float(np.mean([g[k] for g in games])) for k in ks]


def crossing(xs: list[float], ys: list[float], level: float = 0.5) -> float | None:
    for x0, x1, y0, y1 in zip(xs, xs[1:], ys, ys[1:], strict=False):
        if y0 < level <= y1:
            return x0 + (level - y0) * (x1 - x0) / (y1 - y0)
    return xs[0] if ys and ys[0] >= level else None


HORIZON = 40  # rounds after the committed players join (the language-model runs stop there)


def add_flip_measures(rows: list[dict]) -> None:
    """``strict``: at most 2 learners write another name than the new one within HORIZON rounds;
    ``majority``: more than half of the learners write the new name at round HORIZON (a flip is
    absorbing, so a game that was stopped at its flip counts as 1)."""
    for r in rows:
        fr = r["flip_round"]
        r["strict"] = int(fr != "" and int(fr) <= HORIZON)
        t = json.loads(r["new_share_by_round"])
        r["majority"] = int(r["strict"] or (len(t) >= HORIZON and t[HORIZON - 1] > 0.5))


def critmass_tables(rows: list[dict], measure: str) -> tuple[list[dict], list[dict]]:
    groups = defaultdict(list)
    for r in rows:
        groups[(*tag(r), r["set"], int(r["learners"]))].append(r)
    curves, tips = [], []
    for (typ, agent, prompt, temp, src, L), rs in sorted(groups.items()):
        ks = sorted({int(r["k_committed"]) for r in rs})
        by_game = defaultdict(dict)
        for r in rs:
            by_game[int(r["game"])][int(r["k_committed"])] = int(r[measure])
        games = [g for g in by_game.values() if all(k in g for k in ks)]
        if not games:
            continue
        fr = {int(r["k_committed"]): float(r["fraction"]) for r in rs}
        for k in ks:
            n = len(games)
            hits = sum(g[k] for g in games)
            lo, hi = wilson(hits, n)
            curves.append(
                {
                    "measure": measure,
                    "type": typ,
                    "agent": agent,
                    "prompt": prompt,
                    "temperature": temp,
                    "set": src,
                    "learners": L,
                    "k_committed": k,
                    "fraction": fr[k],
                    "n_games": n,
                    "p_flip": round(hits / n, 3),
                    "p_lo": round(lo, 3),
                    "p_hi": round(hi, 3),
                }  # fmt: skip
            )
        xs = [fr[k] for k in ks]
        est = crossing(xs, curve(games, ks))
        rng = np.random.default_rng(0)
        boots = []
        for _ in range(1000):
            pick = rng.integers(0, len(games), len(games))
            c = crossing(xs, curve([games[i] for i in pick], ks))
            boots.append(np.nan if c is None else c)
        boots = np.array(boots, dtype=float)
        ok = boots[~np.isnan(boots)]
        has_ci = est is not None and len(ok) / len(boots) >= 0.95
        tips.append(
            {
                "measure": measure,
                "type": typ,
                "agent": agent,
                "prompt": prompt,
                "temperature": temp,
                "set": src,
                "learners": L,
                "n_games": len(games),
                "max_fraction": round(xs[-1], 4),
                "tipping_fraction": "" if est is None else round(est, 4),
                "lo": round(float(np.quantile(ok, 0.025)), 4) if has_ci else "",
                "hi": round(float(np.quantile(ok, 0.975)), 4) if has_ci else "",
                "bootstrap_share_with_crossing": round(len(ok) / len(boots), 3),
                "p_flip_at_max_fraction": round(curve(games, ks)[-1], 3),
            }  # fmt: skip
        )
    return curves, tips


def write(name: str, rows: list[dict]) -> None:
    if not rows:
        return
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print("wrote", name, len(rows))


def main() -> None:
    conv = (
        read_csv(OUT / "rules/convergence_rules.csv")
        if (OUT / "rules/convergence_rules.csv").exists()
        else []
    ) + load_llm("conv")
    write("item4_convergence.csv", convergence_table(conv))
    human = human_reference()
    write("item4_human_reference.csv", human)
    write("item4_paired_with_humans.csv", paired_with_humans(conv, human))
    cm = (
        read_csv(OUT / "rules/critmass_rules.csv")
        if (OUT / "rules/critmass_rules.csv").exists()
        else []
    ) + load_llm("cm")
    add_flip_measures(cm)
    curves, tips = [], []
    for measure in ("majority", "strict"):
        c, t = critmass_tables(cm, measure)
        curves += c
        tips += t
    write("item5_critmass.csv", curves)
    write("item5_tipping_points.csv", tips)


if __name__ == "__main__":
    main()
