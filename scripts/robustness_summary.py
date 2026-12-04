"""Robustness block: variant against the baseline GPT-6 Luna (no reasoning) cells, three tests.

Baseline = the main runs (``results/three_experiments/llm/{conv,cm}_gpt-6-luna-<prompt>.jsonl`` at
temperature 1, and ``replay_t0/gpt-6-luna-<prompt>.rows.csv`` at temperature 0). A variant is read
from ``results/robustness/``. Every interval is a 95 percent percentile bootstrap over games
(2,000 resamples, fixed seed); unpaired comparisons against all baseline games (12 vs 24 or 8 vs 12)
resample each arm separately, whereas same-seed comparisons and ``paraphrase-label`` vs
``paraphrase`` resample matched seed indices together; replay rows resample whole recorded games
(``namegame.boot.cluster_ratio``).

  uv run python scripts/robustness_summary.py      # writes results/robustness/summary_tables.md
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_sims import CAP, add_flip_measures, crossing  # noqa: E402

from namegame.boot import cluster_ratio  # noqa: E402

BASE_LLM = ROOT / "results/three_experiments/llm"
BASE_T0 = ROOT / "results/three_experiments/replay_t0"
ROB = ROOT / "results/robustness"
BASE = "gpt-6-luna"
VARIANTS = ("paraphrase", "names", "temp0", "temp0.5", "paraphrase-label")
MODES = ("memory", "history")
KS = [0, 2, 3, 4, 5, 6, 7, 8, 10, 12]
N_BOOT = 2000


def read_units(path: Path) -> list[dict]:
    """Rows of a games file, first line per unit (the files never repeat a unit)."""
    rows, seen = [], set()
    if not path.exists():
        return rows
    for line in path.read_text().splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec["unit"] not in seen:
            seen.add(rec["unit"])
            rows += rec["rows"]
    return rows


def ci(vals: np.ndarray, stat, seed: int = 0) -> tuple[float, float, float]:
    """(estimate, low, high) of ``stat`` over games with games resampled."""
    vals = np.asarray(vals)
    if len(vals) == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(vals), size=(N_BOOT, len(vals)))
    boots = np.array([stat(vals[p]) for p in pick])
    q_kw = {"method": "nearest"} if stat is np.median else {}
    return float(stat(vals)), *map(float, np.quantile(boots, [0.025, 0.975], **q_kw))


def diff_ci(a: np.ndarray, b: np.ndarray, stat, seed: int = 1) -> tuple[float, float, float]:
    """variant ``a`` minus baseline ``b``; each arm resamples its own games (unpaired)."""
    a, b = np.asarray(a), np.asarray(b)
    if len(a) == 0 or len(b) == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    pa = rng.integers(0, len(a), size=(N_BOOT, len(a)))
    pb = rng.integers(0, len(b), size=(N_BOOT, len(b)))
    boots = np.array([stat(a[x]) - stat(b[y]) for x, y in zip(pa, pb, strict=True)])
    q_kw = {"method": "nearest"} if stat is np.median else {}
    return float(stat(a) - stat(b)), *map(float, np.quantile(boots, [0.025, 0.975], **q_kw))


def paired_diff_ci(a: np.ndarray, b: np.ndarray, stat, seed: int = 1) -> tuple[float, float, float]:
    """variant ``a`` minus baseline ``b``; resamples matched game-seed indices together."""
    a, b = np.asarray(a), np.asarray(b)
    if len(a) == 0 or len(b) == 0:
        return (float("nan"),) * 3
    assert len(a) == len(b), (len(a), len(b))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(N_BOOT, len(a)))
    boots = np.array([stat(a[p]) - stat(b[p]) for p in idx])
    q_kw = {"method": "nearest"} if stat is np.median else {}
    return float(stat(a) - stat(b)), *map(float, np.quantile(boots, [0.025, 0.975], **q_kw))


def f(x, d=2) -> str:
    return "n/a" if x is None or x != x else f"{x:.{d}f}"


def fci(t, d=2) -> str:
    return f"{f(t[0], d)} [{f(t[1], d)}, {f(t[2], d)}]"


# ------------------------------------------------------------------ convergence


def conv_arm(rows: list[dict], n: int) -> dict:
    rs = sorted(
        (r for r in rows if r["set"] == "2015" and int(r["n"]) == n),
        key=lambda r: int(r["game"]),
    )
    tot = np.array([int(r["total_round"]) if r["total_round"] != "" else CAP for r in rs], float)
    conv = np.array([r["total_round"] != "" for r in rs], float)
    one = np.array([int(r["rounds_played"]) == 1 for r in rs], float)
    games = [int(r["game"]) for r in rs]
    return {"n": len(rs), "games": games, "tot": tot, "conv": conv, "one": one}


CONV_METRICS = (
    ("converged share", "conv", np.mean, 2),
    ("median round (cap 76)", "tot", np.median, 1),
    ("mean round (cap 76)", "tot", np.mean, 1),
    ("share of games ended in round 1", "one", np.mean, 2),
)


def conv_table(mode: str, variant: str, same_seeds: bool = False) -> dict[str, list[list[str]]]:
    """metric -> rows [variant, prompt, N, games base / variant, base, variant, variant - base]."""
    base = read_units(BASE_LLM / f"conv_{BASE}-{mode}.jsonl")
    if same_seeds:  # only the baseline games with the seeds and pairings the variant games had
        base = [r for r in base if int(r["game"]) < 12]
    var = read_units(ROB / f"conv_{BASE}-{variant}-{mode}.jsonl")
    out: dict[str, list[list[str]]] = {m[0]: [] for m in CONV_METRICS}
    for n in (24, 48):
        b, v = conv_arm(base, n), conv_arm(var, n)
        if not v["n"]:
            continue
        if same_seeds:
            assert b["games"] == v["games"], (mode, variant, n, b["games"], v["games"])
        df = paired_diff_ci if same_seeds else diff_ci
        for name, key, stat, d in CONV_METRICS:
            out[name].append(
                [
                    variant, mode, str(n), f"{b['n']} / {v['n']}", fci(ci(b[key], stat), d),
                    fci(ci(v[key], stat), d), fci(df(v[key], b[key], stat), d),
                ]
            )  # fmt: skip
    return out


# ------------------------------------------------------------------ critical mass


def cm_games(rows: list[dict], measure: str) -> list[dict]:
    """One dict {k: flipped} per game (sorted by game id) that has every k of the grid."""
    add_flip_measures(rows)
    by = defaultdict(dict)
    for r in rows:
        if r["set"] == "2018" and int(r["learners"]) == 18:
            by[int(r["game"])][int(r["k_committed"])] = int(r[measure])
    return [by[gid] for gid in sorted(by) if all(k in by[gid] for k in KS)]


def mean_flip(games: np.ndarray) -> float:
    """Mean over games of the share of k points at which the network flipped."""
    return float(games.mean())


def cm_arrays(rows, measure, max_game: int | None = None):
    if max_game is not None:
        rows = [r for r in rows if int(r["game"]) < max_game]
    games = cm_games(rows, measure)
    mat = np.array([[g[k] for k in KS] for g in games], float).reshape(len(games), len(KS))
    return mat


def tipping(mat: np.ndarray, fr: list[float]) -> float:
    c = crossing(fr, list(mat.mean(axis=0)))
    return float("nan") if c is None else float(c)


def boot_tip_stats(mat: np.ndarray, fr: list[float]) -> dict:
    """Tipping fraction with 95% bootstrap CI only if est is finite and >=95% of resamples cross."""
    rng = np.random.default_rng(2)
    vals = [tipping(mat[rng.integers(0, len(mat), len(mat))], fr) for _ in range(1000)]
    ok = np.array([v for v in vals if v == v])
    est = tipping(mat, fr)
    has_ci = est == est and len(ok) / len(vals) >= 0.95
    lo, hi = map(float, np.quantile(ok, [0.025, 0.975])) if has_ci else (None, None)
    return {
        "estimate": None if est != est else float(est),
        "lo": lo,
        "hi": hi,
        "cross_share": len(ok) / len(vals),
    }


def fmt_boot_tip(t: dict) -> str:
    if t["estimate"] is None:
        return f"n/a ({t['cross_share']:.0%})"
    if t["lo"] is None or t["hi"] is None:
        return f"{t['estimate']:.3f} [n/a] ({t['cross_share']:.0%})"
    return f"{t['estimate']:.3f} [{t['lo']:.3f}, {t['hi']:.3f}] ({t['cross_share']:.0%})"


def cm_table(
    mode: str, variant: str, measure: str, same_seeds: bool = False
) -> tuple[list[str], list[list[str]], list[str]]:
    base = cm_arrays(
        read_units(BASE_LLM / f"cm_{BASE}-{mode}.jsonl"), measure, 8 if same_seeds else None
    )
    var = cm_arrays(read_units(ROB / f"cm_{BASE}-{variant}-{mode}.jsonl"), measure)
    if not len(var):
        return [], [], []
    fr = [round(k / (18 + k), 4) for k in KS]
    per_k = [
        [f"{variant}", mode, measure, f"k={k}", f"{b:.2f}", f"{v:.2f}"]
        for k, b, v in zip(KS, base.mean(axis=0), var.mean(axis=0), strict=True)
    ]
    df = paired_diff_ci if same_seeds else diff_ci
    summary = [
        variant, mode, measure, f"{len(base)} / {len(var)}",
        fci(ci(base.mean(axis=1), np.mean)), fci(ci(var.mean(axis=1), np.mean)),
        fci(df(var.mean(axis=1), base.mean(axis=1), np.mean)),
    ]  # fmt: skip
    bt, vt = boot_tip_stats(base, fr), boot_tip_stats(var, fr)
    summary += [fmt_boot_tip(bt), fmt_boot_tip(vt)]
    return summary, per_k, []


# ------------------------------------------------------------------ replay


def replay_table(mode: str, variant: str) -> list[str] | None:
    p = ROB / f"replay_{BASE}-{variant}-{mode}.rows.csv"
    if not p.exists():
        return None
    with p.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    g = [r["exp_id"] for r in rows]
    var = np.array([int(r["llm_hit"]) for r in rows], float)
    base = np.array([int(r["baseline_hit"]) for r in rows], float)
    thr = np.array([int(r["threshold_hit"]) for r in rows], float)
    eqv = np.array([int(r["llm_eq_threshold"]) for r in rows], float)
    eqb = np.array([int(r["baseline_eq_threshold"]) for r in rows], float)
    fb = sum(int(r["fallback"]) for r in rows)
    return [
        variant, mode, str(len(rows)), str(len(set(g))),
        fci(cluster_ratio(g, base, n_boot=N_BOOT), 3), fci(cluster_ratio(g, var, n_boot=N_BOOT), 3),
        fci(cluster_ratio(g, var - base, n_boot=N_BOOT), 3),
        fci(cluster_ratio(g, thr, n_boot=N_BOOT), 3),
        fci(cluster_ratio(g, eqb, n_boot=N_BOOT), 3), fci(cluster_ratio(g, eqv, n_boot=N_BOOT), 3),
        str(fb),
    ]  # fmt: skip


def baseline_sample_hit(mode: str) -> list[str] | None:
    """Temperature-0 baseline on the fixed sample (also the 'temperature 0' replay)."""
    for v in ("paraphrase", "names"):
        p = ROB / f"replay_{BASE}-{v}-{mode}.rows.csv"
        if p.exists():
            with p.open(newline="") as fh:
                rows = list(csv.DictReader(fh))
            g = [r["exp_id"] for r in rows]
            base = np.array([int(r["baseline_hit"]) for r in rows], float)
            thr = np.array([int(r["threshold_hit"]) for r in rows], float)
            return [
                "baseline (= temperature 0 main replay)", mode, str(len(rows)),
                fci(cluster_ratio(g, base, n_boot=N_BOOT), 3),
                fci(cluster_ratio(g, thr, n_boot=N_BOOT), 3),
            ]  # fmt: skip
    return None


def table(head: list[str], rows: list[list[str]]) -> str:
    if not rows:
        return "(no rows)\n"
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def meta_rows() -> list[list[str]]:
    out = []
    for p in sorted(ROB.glob("*.meta.json")):
        m = json.loads(p.read_text())
        out.append(
            [
                p.name.removesuffix(".jsonl.meta.json"),
                str(m["calls"]),
                str(m["fallbacks"]),
                str(m["retries"]),
                str(m["rate_limited_429"]),
                str(m.get("replies_outside_token_set", "")),
                str(m.get("replies_that_are_real_names", "")),
            ]  # fmt: skip
        )
    return out


def spend_rows() -> list[list[str]]:
    out, total = [], 0.0
    for p in sorted(ROB.glob("ledger_*.csv")):
        with p.open(newline="") as fh:
            rs = list(csv.DictReader(fh))
        usd = sum(float(r["usd_published"]) for r in rs)
        total += usd
        out.append(
            [p.stem.removeprefix("ledger_"), str(sum(int(r["calls"]) for r in rs)), f"{usd:.3f}"]
        )
    out.append(["total (published prices)", "", f"{total:.3f}"])
    return out


def write_summary_json() -> dict:
    """Structured robustness metrics (recomputed from the raw files) for the page and paper."""
    conv_all: list[dict] = []
    conv_same: list[dict] = []
    for same, dest in ((False, conv_all), (True, conv_same)):
        df = paired_diff_ci if same else diff_ci
        for mode in MODES:
            base = read_units(BASE_LLM / f"conv_{BASE}-{mode}.jsonl")
            if same:
                base = [r for r in base if int(r["game"]) < 12]
            for variant in VARIANTS:
                var = read_units(ROB / f"conv_{BASE}-{variant}-{mode}.jsonl")
                for n in (24, 48):
                    b, v = conv_arm(base, n), conv_arm(var, n)
                    if not v["n"]:
                        continue
                    if same:
                        assert b["games"] == v["games"], (mode, variant, n, b["games"], v["games"])
                    dest.append(
                        {
                            "variant": variant,
                            "prompt": mode,
                            "N": n,
                            "base_games": b["n"],
                            "variant_games": v["n"],
                            "paired": same,
                            "converged_base": int(b["conv"].sum()),
                            "converged_variant": int(v["conv"].sum()),
                            "median_base": list(ci(b["tot"], np.median)),
                            "median_variant": list(ci(v["tot"], np.median)),
                            "median_diff": list(df(v["tot"], b["tot"], np.median)),
                            "mean_base": list(ci(b["tot"], np.mean)),
                            "mean_variant": list(ci(v["tot"], np.mean)),
                            "mean_diff": list(df(v["tot"], b["tot"], np.mean)),
                        }
                    )

    cm_all: list[dict] = []
    cm_same: list[dict] = []
    fr = [round(k / (18 + k), 4) for k in KS]
    for same, dest in ((False, cm_all), (True, cm_same)):
        df = paired_diff_ci if same else diff_ci
        for measure in ("strict", "majority"):
            for mode in MODES:
                base = cm_arrays(
                    read_units(BASE_LLM / f"cm_{BASE}-{mode}.jsonl"), measure, 8 if same else None
                )
                for variant in VARIANTS:
                    var = cm_arrays(read_units(ROB / f"cm_{BASE}-{variant}-{mode}.jsonl"), measure)
                    if not len(var):
                        continue
                    dest.append(
                        {
                            "variant": variant,
                            "prompt": mode,
                            "measure": measure,
                            "base_games": len(base),
                            "variant_games": len(var),
                            "paired": same,
                            "flip_base": list(ci(base.mean(axis=1), np.mean)),
                            "flip_variant": list(ci(var.mean(axis=1), np.mean)),
                            "flip_diff": list(df(var.mean(axis=1), base.mean(axis=1), np.mean)),
                            "tip_base": boot_tip_stats(base, fr),
                            "tip_variant": boot_tip_stats(var, fr),
                        }
                    )

    label_vs_paraphrase: dict[str, dict] = {}
    for measure in ("strict", "majority"):
        for mode in MODES:
            pl = cm_arrays(read_units(ROB / f"cm_{BASE}-paraphrase-label-{mode}.jsonl"), measure)
            pa = cm_arrays(read_units(ROB / f"cm_{BASE}-paraphrase-{mode}.jsonl"), measure)
            if len(pl) and len(pa):
                label_vs_paraphrase[f"{mode}_{measure}"] = {
                    "paraphrase_games": len(pa),
                    "paraphrase_label_games": len(pl),
                    "paired": True,
                    "flip_diff": list(paired_diff_ci(pl.mean(axis=1), pa.mean(axis=1), np.mean)),
                }

    replay: list[dict] = []
    for mode in MODES:
        for variant in ("paraphrase", "names"):
            p = ROB / f"replay_{BASE}-{variant}-{mode}.rows.csv"
            if not p.exists():
                continue
            with p.open(newline="") as fh:
                rows = list(csv.DictReader(fh))
            g = [r["exp_id"] for r in rows]
            var = np.array([int(r["llm_hit"]) for r in rows], float)
            base = np.array([int(r["baseline_hit"]) for r in rows], float)
            thr = np.array([int(r["threshold_hit"]) for r in rows], float)
            eqv = np.array([int(r["llm_eq_threshold"]) for r in rows], float)
            eqb = np.array([int(r["baseline_eq_threshold"]) for r in rows], float)
            replay.append(
                {
                    "variant": variant,
                    "prompt": mode,
                    "rows": len(rows),
                    "games": len(set(g)),
                    "base_hit": list(cluster_ratio(g, base, n_boot=N_BOOT)),
                    "variant_hit": list(cluster_ratio(g, var, n_boot=N_BOOT)),
                    "diff_hit": list(cluster_ratio(g, var - base, n_boot=N_BOOT)),
                    "threshold_hit": list(cluster_ratio(g, thr, n_boot=N_BOOT)),
                    "base_eq_threshold": list(cluster_ratio(g, eqb, n_boot=N_BOOT)),
                    "variant_eq_threshold": list(cluster_ratio(g, eqv, n_boot=N_BOOT)),
                    "fallbacks": sum(int(r["fallback"]) for r in rows),
                }
            )

    # Recognition probe counts from recognition_probe_coded.csv
    probe_path = ROB / "recognition_probe_coded.csv"
    probe: list[dict] = []
    if probe_path.exists():
        with probe_path.open(newline="") as fh:
            prows = list(csv.DictReader(fh))
        keys = sorted({(r["desc"], r["model"]) for r in prows})
        for desc, model in keys:
            sub = [r for r in prows if r["desc"] == desc and r["model"] == model]
            q1 = [r for r in sub if r["question"] == "recognise"]
            q2 = [r for r in sub if r["question"] == "source"]
            q3 = [r for r in sub if r["question"] == "typical"]
            probe.append(
                {
                    "desc": desc,
                    "model": model,
                    "q1_yes": sum(r["recognises"] == "yes" for r in q1),
                    "q1_partial": sum(r["recognises"] == "partial" for r in q1),
                    "q1_no": sum(r["recognises"] == "no" for r in q1),
                    "q2_yes": sum(r["recognises"] == "yes" for r in q2),
                    "q2_partial": sum(r["recognises"] == "partial" for r in q2),
                    "q2_no": sum(r["recognises"] == "no" for r in q2),
                    "q3_replies": len(q3),
                    "q3_names_authors": sum(r["names_authors"] == "yes" for r in q3),
                    "names_authors": sum(r["names_authors"] == "yes" for r in sub),
                    "names_as_source": sum(r["names_as"] == "source" for r in sub),
                    "replies": len(sub),
                }
            )

    # Neutral names: replies outside token set & real-name replies from meta files
    names_meta = {}
    for p in sorted(ROB.glob("*names*.meta.json")):
        m = json.loads(p.read_text())
        names_meta[p.name.removesuffix(".jsonl.meta.json")] = {
            "calls": m["calls"],
            "outside_token_set": m.get("replies_outside_token_set", 0),
            "real_name_replies": m.get("replies_that_are_real_names", 0),
        }

    # Spend and date range across ledgers
    spend: dict[str, dict] = {}
    stamps: list[str] = []
    for p in sorted(ROB.glob("ledger_*.csv")):
        with p.open(newline="") as fh:
            rs = list(csv.DictReader(fh))
        stamps += [r["time_utc"] for r in rs]
        spend[p.stem.removeprefix("ledger_")] = {
            "calls": sum(int(r["calls"]) for r in rs),
            "usd": round(sum(float(r["usd_published"]) for r in rs), 4),
        }

    out = {
        "conv_all": conv_all,
        "conv_same": conv_same,
        "cm_all": cm_all,
        "cm_same": cm_same,
        "label_vs_paraphrase": label_vs_paraphrase,
        "replay": replay,
        "probe": probe,
        "names_meta": names_meta,
        "spend": spend,
        "total_usd": round(sum(v["usd"] for v in spend.values()), 3),
        "first_utc": min(stamps) if stamps else None,
        "last_utc": max(stamps) if stamps else None,
    }
    (ROB / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    print("wrote results/robustness/summary.json")
    return out


def main() -> None:
    parts = []
    parts.append("## Test 2: rounds to convergence (2015 seeds)\n")
    for name, *_ in CONV_METRICS:
        rows = [r for m in MODES for v in VARIANTS for r in conv_table(m, v)[name]]
        parts += [
            f"Metric: {name}\n",
            table(
                [
                    "variant",
                    "prompt",
                    "N",
                    "games base / variant",
                    "base",
                    "variant",
                    "variant - base",
                ],
                rows,
            ),
        ]
    for measure in ("strict", "majority"):
        summ, per_k = [], []
        for m in MODES:
            for v in VARIANTS:
                s, pk, _ = cm_table(m, v, measure)
                if s:
                    summ.append(s)
                    per_k += pk
        parts += [
            f"## Test 3: critical mass, flip measure '{measure}' (2018 seeds, 18 learners)\n",
            table(
                [
                    "variant",
                    "prompt",
                    "measure",
                    "games base / variant",
                    "mean flip share over k: base",
                    "variant",
                    "variant - base",
                    "tipping fraction: base",
                    "tipping fraction: variant",
                ],
                summ,
            ),  # fmt: skip
            "Flip share per committed count k (games pooled):\n",
            table(["variant", "prompt", "measure", "k", "base", "variant"], per_k),
        ]
    parts.append(
        "## Same-seed baseline: only the baseline games with the variant's seeds "
        "(conv games 0-11, cm games 0-7)\n"
    )
    for name in ("median round (cap 76)", "mean round (cap 76)"):
        rows = [r for m in MODES for v in VARIANTS for r in conv_table(m, v, True)[name]]
        parts += [
            f"Convergence, metric: {name}\n",
            table(
                [
                    "variant",
                    "prompt",
                    "N",
                    "games base / variant",
                    "base",
                    "variant",
                    "variant - base",
                ],
                rows,
            ),
        ]
    for measure in ("strict", "majority"):
        summ = [s for m in MODES for v in VARIANTS if (s := cm_table(m, v, measure, True)[0])]
        parts += [
            f"Critical mass, flip measure '{measure}', same seeds\n",
            table(
                [
                    "variant",
                    "prompt",
                    "measure",
                    "games base / variant",
                    "mean flip share over k: base",
                    "variant",
                    "variant - base",
                    "tipping fraction: base",
                    "tipping fraction: variant",
                ],
                summ,
            ),  # fmt: skip
        ]
    rep = [r for m in MODES for v in VARIANTS if (r := replay_table(m, v))]
    parts += [
        "## Test 1: next choice at temperature 0, fixed sample of rows from round 13 on\n",
        table(
            [
                "variant",
                "prompt",
                "rows",
                "games",
                "baseline hit rate",
                "variant hit rate",
                "variant - baseline (paired)",
                "threshold agent hit rate",
                "baseline = threshold",
                "variant = threshold",
                "fallbacks",
            ],
            rep,
        ),  # fmt: skip
        table(
            ["row", "prompt", "rows", "baseline hit rate", "threshold agent hit rate"],
            [r for m in MODES if (r := baseline_sample_hit(m))],
        ),
        "## Calls, fallbacks and replies outside the token set (last invocation of each file)\n",
        table(
            [
                "file",
                "calls",
                "fallbacks",
                "re-asks",
                "429",
                "outside token set",
                "real-name replies",
            ],
            meta_rows(),
        ),
        "## Spend by ledger (published prices)\n",
        table(["ledger", "calls", "USD"], spend_rows()),
    ]
    (ROB / "summary_tables.md").write_text("\n".join(parts))
    print("wrote results/robustness/summary_tables.md")
    write_summary_json()


if __name__ == "__main__":
    main()
