# ruff: noqa: E501
"""Thin-cell flag and bootstrap intervals for the summary table (numpy only, no model calls).

A cell is (model, prompt, test, game set, N). With fewer than ``THIN_GAMES`` finished games it is
"preliminary": it stays in the table and is marked, and headline counts leave it out.

Intervals are 95% bootstrap percentile intervals: ``N_BOOT`` resamples over games, a fixed seed, the
first line per unit key of a game file (QA_2026-12-02.md, section 2). The rounds interval is the one of
scripts/analyze_sims.median_ci (same draws), with games that did not converge counted as ``CAP``. The
critical-mass interval resamples whole games of the paper design (N = 24, temperature 1) and recomputes
the 0.5 crossing of the mean-final-share curve each time, as analyze_sims.critmass_tables does for the
2018 design; an interval is reported only when the point estimate crosses 0.5 and at least 95% of
resamples cross 0.5.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

THIN_GAMES = 8
N_BOOT = 2000
SEED = 0
CAP = 76  # a game that did not converge by round 75 counts as 76 (the table's rule)
METHOD = (
    f"95% bootstrap percentile interval over games, {N_BOOT} resamples, first line per unit key"
)
MIN_CROSSING_SHARE = (
    0.95  # an interval requires a finite point estimate and >=95% of resamples crossing 0.5
)


def is_preliminary(n_games: int) -> bool:
    return n_games < THIN_GAMES


def first_rows(llm_dir: Path, prefix: str) -> list[dict]:
    """Rows of every ``<prefix>_*.jsonl`` in file order; a repeated unit key is skipped (first line wins)."""
    seen: set[str] = set()
    rows: list[dict] = []
    for p in sorted(Path(llm_dir).glob(f"{prefix}_*.jsonl")):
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


def round_values(total_rounds: list) -> np.ndarray:
    """total_round per game; "" or None (not converged by round 75) counts as CAP."""
    return np.array([CAP if t in ("", None) else int(t) for t in total_rounds])


def rounds_interval(total_rounds: list, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    x = round_values(total_rounds)
    n = len(x)
    rng = np.random.default_rng(seed)
    meds = np.median(x[rng.integers(0, n, size=(n_boot, n))], axis=1)
    lo, hi = np.quantile(meds, [0.025, 0.975], method="nearest")
    return {
        "median": float(np.median(x)), "lo": float(lo), "hi": float(hi),
        "n_games": n, "n_converged": sum(t not in ("", None) for t in total_rounds),
        "preliminary": is_preliminary(n), "n_boot": n_boot, "seed": seed,
    }  # fmt: skip


def crossing(xs: list[float], ys: list[float], level: float = 0.5) -> float | None:
    """First linear crossing of ``level`` (the rule of analyze_sims.crossing)."""
    for x0, x1, y0, y1 in zip(xs, xs[1:], ys, ys[1:], strict=False):
        if y0 < level <= y1:
            return x0 + (level - y0) * (x1 - x0) / (y1 - y0)
    return xs[0] if ys and ys[0] >= level else None


def _curve_crossing(share: np.ndarray, pick: np.ndarray, xs: np.ndarray) -> float | None:
    """Crossing of the mean-share curve over the games in ``pick``; fractions no picked game has are left out."""
    s = share[pick]
    have = ~np.isnan(s)
    cnt = have.sum(axis=0)
    ok = cnt > 0
    mean = np.where(have, s, 0.0).sum(axis=0)[ok] / cnt[ok]
    return crossing(xs[ok].tolist(), mean.tolist())


def critical_mass_paper(rows: list[dict], n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """(model, prompt) -> critical mass of the paper design (N = 24, temperature 1) with its interval.

    ``rows`` are tip_*.jsonl rows (one per game and committed fraction). ``n_games`` is the number of games
    at the best covered fraction (what the table prints in brackets); ``n_games_min`` the least covered one.
    """
    cells: dict = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        if int(r["N"]) == 24 and str(r["temperature"]) in ("1", "1.0"):
            cells[(r["agent"], r["prompt"])][r["game"]].setdefault(
                float(r["fraction"]), float(r["final_new_share"])
            )
    out = {}
    for key, games in sorted(cells.items()):
        ids = sorted(games)
        xs = np.array(sorted({f for g in games.values() for f in g}))
        share = np.full((len(ids), len(xs)), np.nan)
        for i, gid in enumerate(ids):
            for f, v in games[gid].items():
                share[i, int(np.searchsorted(xs, f))] = v
        per_fraction = (~np.isnan(share)).sum(axis=0)
        est = _curve_crossing(share, np.arange(len(ids)), xs)
        rng = np.random.default_rng(seed)
        boots = []
        for _ in range(n_boot):
            c = _curve_crossing(share, rng.integers(0, len(ids), len(ids)), xs)
            boots.append(np.nan if c is None else c)
        b = np.array(boots, dtype=float)
        b = b[~np.isnan(b)]
        has_ci = est is not None and len(b) / n_boot >= MIN_CROSSING_SHARE
        n_games = int(per_fraction.max())
        out[key] = {
            "value": est, "top_fraction": float(xs[-1]),
            "lo": float(np.quantile(b, 0.025)) if has_ci else None,
            "hi": float(np.quantile(b, 0.975)) if has_ci else None,
            "share_with_crossing": len(b) / n_boot,
            "n_games": n_games, "n_games_min": int(per_fraction.min()),
            "preliminary": is_preliminary(n_games), "n_boot": n_boot, "seed": seed,
        }  # fmt: skip
    return out


def cell_record(
    agent: str, prompt: str, test: str, game_set: str, n: int, column: str, st: dict
) -> dict:
    """One entry of summary_table.json "cell_stats" from a rounds_interval or critical_mass_paper result."""
    rec = {
        "agent": agent, "prompt": prompt, "test": test, "set": game_set, "N": n, "column": column,
        "n_games": st["n_games"], "preliminary": st["preliminary"],
        "estimate": st["median"] if "median" in st else st["value"],
        "lo": st["lo"], "hi": st["hi"], "interval": st.get("method", METHOD),
    }  # fmt: skip
    for extra in ("n_converged", "n_games_min", "share_with_crossing"):
        if extra in st:
            rec[extra] = st[extra]
    return rec
