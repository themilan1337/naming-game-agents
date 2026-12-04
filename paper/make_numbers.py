# ruff: noqa: E501
"""Every number in the paper, computed from the result files.

    python3 paper/make_numbers.py          # writes paper/numbers.json

Sources (all under results/three_experiments/ unless noted):
  summary_table.json        the table of the three results (cell strings parsed here, then
                            cross-checked against the raw files below; a mismatch stops the script)
  fig3A_data.csv            next choice at M = 12
  item2_agreement.csv       next choice on the rows where the threshold agent predicts, with intervals
  item2_name_probs.csv      P(top name) at 5, 6, 7 of 12 slots
  item4_convergence.csv     rounds to convergence per cell
  item4_human_reference.csv recorded human games
  item5_tipping_points.csv  critical mass, 2018 design
  llm/conv_*.jsonl          raw convergence games (median and one-round games recomputed here)
  llm/tip_*.jsonl           raw critical-mass games, paper design (crossing recomputed here)
  llm/*.meta.json           call and fallback counts (last invocation of each file only)
  replay_t0/*.rows.csv      temperature-0 replay rows (row counts)
  ../QA_2026-12-02.md       caveat figures that were audited elsewhere (checked to be present in the note)

Preliminary cells (3 Dec 2026): a cell with fewer than 8 finished games (``cell_stats`` of the table) stays in
``cells`` with ``"preliminary": true`` and is marked, but the derived counts and ranges treat it as not run (see
``view_without_preliminary``): it can neither pass nor fail a setting, so a positive claim needs every cell it
names to be non-preliminary, a negative claim needs one non-preliminary cell that fails, and a setting with no
non-preliminary cell is left out of the denominators (STATS_2026-12-03.md, sections 2 to 4).

Nothing here calls a model. Python standard library only.
"""

from __future__ import annotations

import csv
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "three_experiments"
PAPER = ROOT / "paper"
CAP = 76  # a game that did not converge by round 75 counts as 76
SIZES = (24, 48, 96)
PROMPTS = ("memory", "history")

# Tolerances for the "does a model match people" check (see paper, Results). Two levels, so the
# paper can say what holds under both. The people's bands are the authors' (parsed below).
TOL = {
    "strict": {"p_top": 0.10, "rounds": 0, "cm": 0.00},
    "loose": {"p_top": 0.15, "rounds": 3, "cm": 0.05},
}

# Figures from the QA note that were audited elsewhere (VM logs, ledgers); not recomputed here.
# Each tuple is (key, value, text that must appear in the QA note so a typo here is caught).
QA_AUDITED = [
    ("sonnet_fallback_history_conv_pct", 14.24, "14.24"),
    ("sonnet_fallback_history_tip_pct", 7.01, "7.01"),
    ("sonnet_fallback_history_cm_pct", 6.01, "6.01"),
    ("sonnet_fallback_memory_cm_pct", 3.14, "3.14"),
    ("sonnet_fallback_memory_tip_pct", 2.89, "2.89"),
    ("sonnet_fallback_memory_conv_pct", 1.27, "1.27"),
    ("sonnet_replay_history_fallback_rows", 689, "689 of 5,314"),
    ("sonnet_replay_history_rows", 5314, "689 of 5,314"),
    ("pplx_other_fallback_max_pct", 0.02, "at or below 0.02 percent"),
    ("cf_open_fallback_max_pct", 0.031, "0.031 percent"),
    ("modal_runs_count", 3, "GLM 4.7 Flash"),  # placeholder check; see appendix text
]


def rcsv(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def fnum(x: str) -> float | None:
    return None if x in ("", "-", None) else float(x)


def median(xs: list[float]) -> float:
    return float(statistics.median(xs))


def crossing(xs: list[float], ys: list[float], level: float = 0.5) -> float | None:
    """First linear crossing of ``level`` (the same rule as scripts/analyze_sims.crossing)."""
    for x0, x1, y0, y1 in zip(xs, xs[1:], ys, ys[1:], strict=False):
        if y0 < level <= y1:
            return x0 + (level - y0) * (x1 - x0) / (y1 - y0)
    return xs[0] if ys and ys[0] >= level else None


# ----------------------------------------------------------------------------------------------
# 1. The summary table, parsed
# ----------------------------------------------------------------------------------------------
def parse_summary() -> tuple[dict, dict, dict]:
    s = json.loads((OUT / "summary_table.json").read_text())
    cols = s["columns"]
    name_to_label = {m["name"]: m["label"] for m in s["models"]}
    models = {m["label"]: m for m in s["models"]}
    cells, rules, people = {}, {}, {}
    for row in s["rows"]:
        rec = dict(zip(cols, row, strict=True))
        head = rec["Agent"]
        if head.startswith("People"):
            people = rec
        elif ", memory prompt" in head or ", history prompt" in head:
            name, prompt = head.rsplit(", ", 1)
            cells[(name_to_label[name], prompt.split()[0])] = rec
        else:
            rules[head] = rec
    return models, {"cells": cells, "rules": rules, "people": people}, s


def parse_rounds(cell: str) -> dict:
    m = re.fullmatch(r"(>?)([\d.]+) \((\d+)/(\d+)\)", cell)
    assert m, cell
    return {"median": float(m[2]) if not m[1] else CAP, "never": bool(m[1]),
            "converged": int(m[3]), "games": int(m[4])}  # fmt: skip


def parse_cm_paper(cell: str) -> dict | None:
    if cell == "-":
        return None
    m = re.fullmatch(r"(>?)([\d.]+) \((\d+)\)", cell)
    assert m, cell
    return {"value": None if m[1] else float(m[2]), "above": float(m[2]) if m[1] else None,
            "games": int(m[3])}  # fmt: skip


def parse_cm_2018(cell: str) -> dict | None:
    if cell == "-":
        return None
    m = re.fullmatch(r"(>?)([\d.]+)(?: \[([\d.]+), ([\d.]+)\])? \((\d+)\)", cell)
    assert m, cell
    return {"value": None if m[1] else float(m[2]), "above": float(m[2]) if m[1] else None,
            "lo": float(m[3]) if m[3] else None, "hi": float(m[4]) if m[4] else None,
            "games": int(m[5])}  # fmt: skip


def preliminary_set(s_raw: dict) -> set[tuple]:
    """{(label, prompt, column)} of the language-model cells with fewer than 8 games (cell_stats)."""
    return {
        (r["agent"], r["prompt"], r["column"])
        for r in s_raw["cell_stats"]
        if r["preliminary"] and r["prompt"]
    }


PRELIM_NOTE = (
    "A cell with fewer than 8 finished games is preliminary. It stays in the table and is marked, but it can "
    "neither pass nor fail a setting: a count of settings that meet a claim needs every cell the claim names to "
    "be non-preliminary, a count of settings that fail needs one non-preliminary cell that fails, and a setting "
    "with no non-preliminary cell is left out of the denominators."
)


def view_without_preliminary(c: dict) -> dict:
    """Shallow copy of a model-prompt cell in which every preliminary game cell reads None (as 'not run')."""
    v = dict(c)
    for k in [
        k
        for k in c
        if k.startswith("rounds_") and isinstance(c[k], dict) and c[k].get("preliminary")
    ]:
        v[k] = None
    for k in ("cm_paper", "cm_2018"):
        if isinstance(c[k], dict) and c[k].get("preliminary"):
            v[k] = None
    return v


# ----------------------------------------------------------------------------------------------
# 2. Raw-file recomputation (cross-checks and the numbers the table does not hold)
# ----------------------------------------------------------------------------------------------
def conv_games() -> dict:
    """(label, prompt, set, N) -> list of (converged_round_or_None, total_round_or_None, rounds_played).
    The first line per unit key is kept (QA note, section 2.1)."""
    out: dict = defaultdict(list)
    for p in sorted((OUT / "llm").glob("conv_*.jsonl")):
        seen = set()
        for line in p.read_text().splitlines():
            rec = json.loads(line)
            if rec["unit"] in seen:
                continue
            seen.add(rec["unit"])
            for r in rec["rows"]:
                tr = r["total_round"]
                out[(r["agent"], r["prompt"], str(r["set"]), int(r["n"]))].append(
                    (None if tr in ("", None) else int(tr), int(r["rounds_played"]))
                )
    return out  # fmt: skip


def tip_curves() -> dict:
    """(label, prompt) -> {curve: [(fraction, mean final share on the new name)], games: max games}
    for the paper design (N = 24), as scripts/make_summary_table.llm_b1_curves."""
    cells: dict = defaultdict(list)
    seen: set[str] = set()
    for p in sorted((OUT / "llm").glob("tip_*.jsonl")):
        for line in p.read_text().splitlines():
            rec = json.loads(line)
            if rec["unit"] in seen:
                continue
            seen.add(rec["unit"])
            for r in rec["rows"]:
                if str(r["temperature"]) in ("1", "1.0") and int(r["N"]) == 24:
                    cells[(r["agent"], r["prompt"], float(r["fraction"]))].append(
                        float(r["final_new_share"])
                    )
    out: dict = {}
    for (agent, prompt, fr), v in cells.items():
        d = out.setdefault((agent, prompt), {"pts": [], "games": 0})
        d["pts"].append((fr, statistics.fmean(v)))
        d["games"] = max(d["games"], len(v))
    res = {}
    for k, d in out.items():
        pts = sorted(d["pts"])
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        res[k] = {"cm": crossing(xs, ys), "top_fraction": xs[-1], "games": d["games"]}
    return res


def meta_fallbacks() -> dict:
    """label -> {file kind -> (calls, fallbacks)} from the meta files (last invocation only)."""
    out: dict = defaultdict(dict)
    for p in sorted((OUT / "llm").glob("*.jsonl.meta.json")):
        m = re.fullmatch(r"(conv|cm|tip)_(.+)-(memory|history)\.jsonl\.meta\.json", p.name)
        if not m:
            continue
        d = json.loads(p.read_text())
        out[(m[2], m[3])][m[1]] = (d.get("calls", 0), d.get("fallbacks", 0))
    return out


def replay_counts() -> dict:
    rows = rcsv(OUT / "replay_t0" / "haiku-5.5-memory.rows.csv")
    return {"rows": len(rows), "games": len({r["exp_id"] for r in rows}),
            "rounds13_rows": sum(1 for r in rows if int(r["round"]) >= 13),
            "tp_rows": sum(1 for r in rows if int(r["round"]) >= 13 and r["threshold_pred"] != "")}  # fmt: skip


def replay_cell_counts(label: str, prompt: str) -> dict | None:
    """Rows, threshold-prediction rows (rounds 13+) and fallback rows of one temperature-0 replay file."""
    f = OUT / "replay_t0" / f"{label}-{prompt}.rows.csv"
    if not f.exists():
        return None
    rows = rcsv(f)
    return {"rows": len(rows),
            "tp_rows": sum(1 for r in rows if int(r["round"]) >= 13 and r["threshold_pred"] != ""),
            "fallback_rows": sum(1 for r in rows if r["fallback"] in ("1", "True", "true")),
            "fallback_hits": sum(1 for r in rows if r["fallback"] in ("1", "True", "true") and r["llm_hit"] in ("1", "True", "true")),
            "hits": sum(1 for r in rows if r["llm_hit"] in ("1", "True", "true"))}  # fmt: skip


# ----------------------------------------------------------------------------------------------
def main() -> None:  # noqa: C901
    models, summ, s_raw = parse_summary()
    qa_text = (RES / "QA_2026-12-02.md").read_text()
    for key, _, needle in QA_AUDITED:
        assert needle in qa_text, f"QA note no longer contains {needle!r} (key {key})"

    fig3a = {(r["agent"], r["prompt"]): r for r in rcsv(OUT / "fig3A_data.csv") if r["M"] == "12"}
    agree = [
        r
        for r in rcsv(OUT / "item2_agreement.csv")
        if r["set"] == "all" and r["subset"] == "threshold"
    ]
    probs = [r for r in rcsv(OUT / "item2_name_probs.csv") if r["top_slots"] in ("5", "6", "7")]
    conv = {(r["agent"], r["prompt"], r["set"], int(r["N"])): r
            for r in rcsv(OUT / "item4_convergence.csv") if r["type"] == "llm"}  # fmt: skip
    rule_conv = {(r["agent"], r["set"], int(r["N"])): r
                 for r in rcsv(OUT / "item4_convergence.csv") if r["type"] == "rule"}  # fmt: skip
    tips = {(r["agent"], r["prompt"]): r for r in rcsv(OUT / "item5_tipping_points.csv")
            if r["measure"] == "majority" and r["set"] == "2018" and r["learners"] == "18"}  # fmt: skip
    rule_tips = {r["agent"]: r for r in rcsv(OUT / "item5_tipping_points.csv")
                 if r["measure"] == "majority" and r["type"] == "rule" and r["set"] == "2018"
                 and r["learners"] == "18"}  # fmt: skip
    raw_conv = conv_games()
    raw_tip = tip_curves()
    fb = meta_fallbacks()
    name_to_label = {m["name"]: lab for lab, m in models.items()}
    prelim = preliminary_set(s_raw)
    cols_ = s_raw["columns"]

    # --- people's bands, parsed from the table's reference row -------------------------------
    people = summ["people"]
    r_lo, r_hi = map(float, re.findall(r"[\d.]+", people["Rounds, 2015 N=24"])[:2])
    cm_lo, cm_hi = (
        float(x) / 100
        for x in re.findall(r"[\d.]+", people["Critical mass, paper design (N=24)"])[:2]
    )
    human_p, human_ci = {}, {}
    for r in probs:
        if r["model"] == "Gemma 4 26B A4B" and r["prompt"] == "memory":
            human_p[int(r["top_slots"])] = float(r["human_share_top_name"])
            human_ci[int(r["top_slots"])] = (
                float(r["human_share_top_name_lo"]),
                float(r["human_share_top_name_hi"]),
            )
    ref_rows = rcsv(OUT / "item4_human_reference.csv")
    hum: dict = {"band_rounds_lo": r_lo, "band_rounds_hi": r_hi, "band_cm_lo": cm_lo, "band_cm_hi": cm_hi,
                 "p_top5": human_p[5], "p_top6": human_p[6], "p_top7": human_p[7]}  # fmt: skip
    for k in (5, 6, 7):
        hum[f"p_top{k}_lo"], hum[f"p_top{k}_hi"] = human_ci[k]
    for src in ("2015", "2018"):
        g = [r for r in ref_rows if r["set"] == src]
        cr = [int(r["converged_round"]) for r in g if r["converged_round"] != ""]
        hum[f"recorded_{src}_games"] = len(g)
        hum[f"recorded_{src}_converged"] = len(cr)
        hum[f"recorded_{src}_median_converged_round"] = median(cr) if cr else None
        hum[f"recorded_{src}_min_converged_round"] = min(cr) if cr else None
        hum[f"recorded_{src}_max_converged_round"] = max(cr) if cr else None
        hum[f"recorded_{src}_players_min"] = min(int(r["players"]) for r in g)
        hum[f"recorded_{src}_players_max"] = max(int(r["players"]) for r in g)
        hum[f"recorded_{src}_rounds_min"] = min(int(r["recorded_rounds"]) for r in g)
        hum[f"recorded_{src}_rounds_max"] = max(int(r["recorded_rounds"]) for r in g)

    # --- rules ---------------------------------------------------------------------------------
    rule_keys = {
        "Optimize": "optimize",
        "Imitate": "imitate",
        "Luce": "luce",
        "Threshold (TP)": "threshold",
    }
    rule_item4 = {
        "optimize": "Optimizing (random ties)",
        "imitate": "Imitating",
        "luce": "Luce",
        "threshold": "Threshold",
    }
    rules: dict = {}
    for head, key in rule_keys.items():
        rec = summ["rules"][head]
        d: dict = {"next_all": float(fig3a[(key, "")]["accuracy"])}
        for src in ("2015", "2018"):
            for n in SIZES:
                r = rule_conv[(rule_item4[key], src, n)]
                parsed = parse_rounds(rec[f"Rounds, {src} N={n}"])
                assert float(r["median_total_round"]) == parsed["median"], (key, src, n)
                d[f"rounds_{src}_{n}"] = {"median": parsed["median"], "never": parsed["never"],
                                          "converged": int(r["n_converged"]), "games": int(r["n_games"])}  # fmt: skip
        d["cm_paper"] = float(
            rec["Critical mass, paper design (N=24)"]
        )  # rules: no ">" and no game count
        t = rule_tips[rule_item4[key]]
        d["cm_2018"] = float(t["tipping_fraction"])
        d["cm_2018_lo"], d["cm_2018_hi"] = float(t["lo"]), float(t["hi"])
        pt = rec["P(top name) at 5 / 6 / 7 of 12 slots"]
        d["p_top"] = None if pt == "-" else [float(x) for x in pt.split(" / ")]
        rules[key] = d
    emp = {(r["model"], r["subset"]): r for r in rcsv(RES / "repro_empirical_accuracy.csv")}
    for key, mk in (
        ("imitate", "imitate"),
        ("optimize", "optimize_recent_tie"),
        ("threshold", "threshold"),
    ):
        rules[key]["next_13plus"] = float(emp[(mk, "rounds > 12")]["accuracy"])
        rules[key]["next_13plus_published"] = float(emp[(mk, "rounds > 12")]["published_accuracy"])
    rules["threshold"]["next_tp"] = float(
        summ["rules"]["Threshold (TP)"]["Next choice, rounds 13+, rows where TP predicts"]
    )
    # the threshold and Luce agents write the top name k/12 of the time; the optimizing agent always
    rules["optimize"]["p_top"] = [1.0, 1.0, 1.0]
    rules["threshold"]["p_top"] = [5 / 12, 6 / 12, 7 / 12]
    assert [round(x, 2) for x in rules["threshold"]["p_top"]] == [0.42, 0.5, 0.58]

    # --- model cells ---------------------------------------------------------------------------
    cells: dict = {}
    for (label, prompt), rec in sorted(summ["cells"].items()):
        pretty = models[label]["name"]
        c: dict = {
            "label": label,
            "prompt": prompt,
            "name": pretty,
            "provider": models[label]["provider"],
        }
        # next choice
        a = fig3a.get((label, prompt))
        c["next_all"] = float(a["accuracy"]) if a else None
        tp = next((r for r in agree if r["model"] == pretty and r["prompt"] == prompt), None)
        if tp:
            c["next_tp"] = float(tp["llm_t0"])
            c["next_tp_rule"] = float(tp["rule"])
            c["next_tp_diff"] = float(tp["diff_t0"])
            c["next_tp_diff_lo"] = float(tp["diff_t0_lo"])
            c["next_tp_diff_hi"] = float(tp["diff_t0_hi"])
            c["next_tp_rows"] = int(tp["n_rows"])
        else:
            c["next_tp"] = None
        if a:
            assert f"{c['next_all']:.3f}" == rec["Next choice (Fig. 3A, M=12)"], (label, prompt)
        if tp:
            assert (
                f"{c['next_tp']:.3f}" == rec["Next choice, rounds 13+, rows where TP predicts"]
            ), (label, prompt)
        # P(top name)
        sel = {
            int(r["top_slots"]): r for r in probs if r["model"] == pretty and r["prompt"] == prompt
        }
        if len(sel) == 3:
            c["p_top"] = [float(sel[k]["model_prob_top_name"]) for k in (5, 6, 7)]
            assert (
                " / ".join(f"{x:.2f}" for x in c["p_top"])
                == rec["P(top name) at 5 / 6 / 7 of 12 slots"]
            )
        else:
            c["p_top"] = None
        # rounds
        for src in ("2015", "2018"):
            for n in SIZES:
                cell = rec[f"Rounds, {src} N={n}"]
                if cell == "-":
                    c[f"rounds_{src}_{n}"] = None
                    continue
                parsed = parse_rounds(cell)
                r = conv[(label, prompt, src, n)]
                raw = raw_conv[(label, prompt, src, n)]
                vals = [t if t is not None else CAP for t, _ in raw]
                assert len(raw) == int(r["n_games"]) == parsed["games"], (
                    label,
                    prompt,
                    src,
                    n,
                    len(raw),
                    r["n_games"],
                )
                assert median(vals) == float(r["median_total_round"]) == parsed["median"], (
                    label,
                    prompt,
                    src,
                    n,
                )
                assert (
                    sum(t is not None for t, _ in raw)
                    == parsed["converged"]
                    == int(r["n_converged"])
                )
                parsed["one_round_games"] = sum(1 for _, rp in raw if rp == 1)
                parsed["q25"], parsed["q75"] = fnum(r["q25"]), fnum(r["q75"])
                parsed["preliminary"] = (label, prompt, f"Rounds, {src} N={n}") in prelim
                c[f"rounds_{src}_{n}"] = parsed
        # critical mass
        cp = parse_cm_paper(rec["Critical mass, paper design (N=24)"])
        if cp:
            raw = raw_tip[(label, prompt)]
            assert raw["games"] == cp["games"], (label, prompt)
            got = raw["cm"]
            if cp["value"] is None:
                assert got is None, (label, prompt, got)
            else:
                assert got is not None and f"{got:.2f}" == f"{cp['value']:.2f}", (
                    label,
                    prompt,
                    got,
                    cp,
                )
            cp["raw_value"] = got
            cp["preliminary"] = (label, prompt, cols_[10]) in prelim
        c["cm_paper"] = cp
        c2 = parse_cm_2018(rec["Critical mass, 2018 design (18 learners + k)"])
        t = tips.get((label, prompt))
        if c2 and t:
            assert c2["games"] == int(t["n_games"])
            v = fnum(t["tipping_fraction"])
            assert (v is None) == (c2["value"] is None)
            if v is not None:
                assert f"{v:.2f}" == f"{c2['value']:.2f}"
            c2["raw_value"] = v
            c2["p_flip_at_max"] = float(t["p_flip_at_max_fraction"])
        if c2:
            c2["preliminary"] = (label, prompt, cols_[11]) in prelim
        c["cm_2018"] = c2
        # fallback view (meta files, last invocation of each file only)
        c["fallback_share_by_file"] = {
            k: (f / n if n else 0.0) for k, (n, f) in fb.get((label, prompt), {}).items()
        }
        c["replay_counts"] = replay_cell_counts(label, prompt)
        rj = OUT / "replay_t0" / f"{label}-{prompt}.json"
        if rj.exists():
            j = json.loads(rj.read_text())
            c["replay"] = {"observations": j["observations"], "logprobs": bool(j["logprobs"]),
                           "mc_samples": j["mc_samples"], "fallbacks": j["fallbacks"]}  # fmt: skip
        c["match"] = {}  # filled by derive(); shared with the view that derive reads
        cells[f"{label}/{prompt}"] = c
    cells_view = {k: view_without_preliminary(c) for k, c in cells.items()}

    # --- derived: claims (headline numbers leave out Sonnet 5.5; owner, 2 Dec) -----------------
    def derive(
        excl: frozenset, cells: dict = cells_view
    ) -> dict:  # cells: preliminary game cells read None
        def cs(prompt: str, only_p: bool = False) -> list[dict]:
            return [c for c in cells.values() if c["prompt"] == prompt and c["label"] not in excl
                    and (c["p_top"] is not None or not only_p)]  # fmt: skip

        d: dict = {}
        # P(top name) vs people
        hp = [hum["p_top5"], hum["p_top6"], hum["p_top7"]]
        for prompt in PROMPTS:
            grp = cs(prompt, only_p=True)
            d[f"p_top_{prompt}_n"] = len(grp)
            d[f"p_top_{prompt}_above_people_all3"] = sorted(
                c["label"] for c in grp if all(m > h for m, h in zip(c["p_top"], hp, strict=True))
            )
            d[f"p_top_{prompt}_above_people_all3_n"] = len(d[f"p_top_{prompt}_above_people_all3"])
            d[f"p_top_{prompt}_below_people_all3"] = sorted(
                c["label"] for c in grp if all(m < h for m, h in zip(c["p_top"], hp, strict=True))
            )
            d[f"p_top_{prompt}_below_people_all3_n"] = len(d[f"p_top_{prompt}_below_people_all3"])
            for lvl, tol in TOL.items():
                ok = sorted(
                    c["label"]
                    for c in grp
                    if all(abs(m - h) <= tol["p_top"] for m, h in zip(c["p_top"], hp, strict=True))
                )
                d[f"p_top_{prompt}_within_{lvl}"] = ok
                d[f"p_top_{prompt}_within_{lvl}_n"] = len(ok)
            up = [c for c in grp if all(m > h for m, h in zip(c["p_top"], hp, strict=True))]
            for k in range(3):
                xs = [c["p_top"][k] for c in up]
                d[f"p_top_{prompt}_above_group_min_{k + 5}"] = min(xs) if xs else None
                d[f"p_top_{prompt}_above_group_max_{k + 5}"] = max(xs) if xs else None
            allp = [c for c in grp]
            for k in range(3):
                xs = [c["p_top"][k] for c in allp]
                d[f"p_top_{prompt}_min_{k + 5}"] = min(xs)
                d[f"p_top_{prompt}_max_{k + 5}"] = max(xs)
            d[f"p_top_{prompt}_mean_gap_to_people"] = statistics.fmean(
                statistics.fmean(m - h for m, h in zip(c["p_top"], hp, strict=True)) for c in grp)  # fmt: skip
        # above the upper end of the human 95% interval at every count (a model counts as "above people" only then)
        hhi = [hum["p_top5_hi"], hum["p_top6_hi"], hum["p_top7_hi"]]
        tpk = rules["threshold"]["p_top"]
        for prompt in PROMPTS:
            grp = cs(prompt, only_p=True)
            up = [c for c in grp if all(m > h for m, h in zip(c["p_top"], hhi, strict=True))]
            d[f"p_top_{prompt}_above_hi_all3"] = sorted(c["label"] for c in up)
            d[f"p_top_{prompt}_above_hi_all3_n"] = len(up)
            for k in range(3):
                xs = [c["p_top"][k] for c in up]
                d[f"p_top_{prompt}_above_hi_min_{k + 5}"] = min(xs) if xs else None
                d[f"p_top_{prompt}_above_hi_max_{k + 5}"] = max(xs) if xs else None
                d[f"p_top_{prompt}_above_hi_nearer_opt_{k + 5}_n"] = sum(
                    1 for c in up if (1 - c["p_top"][k]) < (c["p_top"][k] - tpk[k])
                )
            d[f"p_top_{prompt}_partly_above_hi"] = sorted(
                c["label"]
                for c in grp
                if c not in up and any(m > h for m, h in zip(c["p_top"], hhi, strict=True))
            )
        # next choice vs TP on the same rows
        for prompt in PROMPTS:
            grp = [c for c in cs(prompt) if c["next_tp"] is not None]
            d[f"next_tp_{prompt}_n"] = len(grp)
            d[f"next_tp_{prompt}_above"] = sorted(
                c["label"] for c in grp if c["next_tp_diff_lo"] > 0
            )
            d[f"next_tp_{prompt}_above_n"] = len(d[f"next_tp_{prompt}_above"])
            d[f"next_tp_{prompt}_below"] = sorted(
                c["label"] for c in grp if c["next_tp_diff_hi"] < 0
            )
            d[f"next_tp_{prompt}_below_n"] = len(d[f"next_tp_{prompt}_below"])
            d[f"next_tp_{prompt}_same"] = sorted(
                c["label"] for c in grp if c["next_tp_diff_lo"] <= 0 <= c["next_tp_diff_hi"]
            )
            d[f"next_tp_{prompt}_same_n"] = len(d[f"next_tp_{prompt}_same"])
            ab = [c for c in grp if c["next_tp_diff_lo"] > 0]
            d[f"next_tp_{prompt}_above_min"] = min((c["next_tp"] for c in ab), default=None)
            d[f"next_tp_{prompt}_above_max"] = max((c["next_tp"] for c in ab), default=None)
            d[f"next_tp_{prompt}_diff_min"] = min((c["next_tp_diff"] for c in ab), default=None)
            d[f"next_tp_{prompt}_diff_max"] = max((c["next_tp_diff"] for c in ab), default=None)
            d[f"next_tp_{prompt}_within_half_pt"] = sorted(
                c["label"] for c in grp if abs(c["next_tp_diff"]) <= 0.005
            )
            d[f"next_tp_{prompt}_within_half_pt_n"] = len(d[f"next_tp_{prompt}_within_half_pt"])
            full = max(x["replay_counts"]["rows"] for x in cells.values() if x["replay_counts"])
            d[f"next_tp_{prompt}_above_subset"] = sorted(
                c["label"]
                for c in grp
                if c["next_tp_diff_lo"] > 0 and c["replay_counts"]["rows"] < full
            )
            d[f"next_tp_{prompt}_above_subset_n"] = len(d[f"next_tp_{prompt}_above_subset"])
            big = [c for c in grp if c["next_tp_diff_hi"] < 0 and c["next_tp_diff"] <= -0.01]
            small = [c for c in grp if c["next_tp_diff_hi"] < 0 and c["next_tp_diff"] > -0.01]
            d[f"next_tp_{prompt}_below_big"] = sorted(c["label"] for c in big)
            d[f"next_tp_{prompt}_below_big_n"] = len(big)
            d[f"next_tp_{prompt}_below_big_min"] = min(
                (-c["next_tp_diff"] for c in big), default=None
            )
            d[f"next_tp_{prompt}_below_big_max"] = max(
                (-c["next_tp_diff"] for c in big), default=None
            )
            d[f"next_tp_{prompt}_below_small"] = sorted(c["label"] for c in small)
            d[f"next_tp_{prompt}_below_small_n"] = len(small)
            d[f"next_tp_{prompt}_below_small_max"] = max(
                (-c["next_tp_diff"] for c in small), default=None
            )
        for prompt in PROMPTS:
            grp = [c for c in cs(prompt) if c["next_tp"] is not None]
            xs = [c["next_tp"] for c in grp]
            (
                d[f"next_tp_{prompt}_median"],
                d[f"next_tp_{prompt}_min"],
                d[f"next_tp_{prompt}_max"],
            ) = median(xs), min(xs), max(xs)
            pg = cs(prompt, only_p=True)
            for k in range(3):
                d[f"p_top_{prompt}_median_{k + 5}"] = median([c["p_top"][k] for c in pg])
        full_rows = max(x["replay_counts"]["rows"] for x in cells.values() if x["replay_counts"])
        mem_full = [
            c
            for c in cs("memory")
            if c["next_all"] is not None and c["replay_counts"]["rows"] == full_rows
        ]
        mem_all = [c["next_all"] for c in mem_full if c["next_all"] > 0.5]
        d["next_all_memory_full_rows_total_n"] = len(mem_full)
        d["next_all_memory_min_excl_weak"] = min(mem_all)
        d["next_all_memory_max"] = max(mem_all)
        d["next_all_memory_full_rows_n"] = len(mem_all)
        d["weak_models"] = ["glm-4.7-flash", "llama-3.1-8b-fp8"]
        d["next_all_weak_min"] = min(cells[f"{m}/memory"]["next_all"] for m in d["weak_models"])
        d["next_all_weak_max"] = max(cells[f"{m}/memory"]["next_all"] for m in d["weak_models"])
        d["next_tp_weak_min"] = min(
            cells[f"{m}/{p}"]["next_tp"] for m in d["weak_models"] for p in PROMPTS
        )
        d["next_tp_weak_max"] = max(
            cells[f"{m}/{p}"]["next_tp"] for m in d["weak_models"] for p in PROMPTS
        )

        # rounds to convergence
        def med(c: dict, src: str, n: int) -> float | None:
            r = c[f"rounds_{src}_{n}"]
            return None if r is None else r["median"]

        def conv_share(c: dict) -> tuple[int, int]:
            rs = [
                c[f"rounds_{s}_{n}"]
                for s in ("2015", "2018")
                for n in SIZES
                if c[f"rounds_{s}_{n}"]
            ]
            return sum(r["converged"] for r in rs), sum(r["games"] for r in rs)

        # 6-cell convergence count (matches page's "all six size-by-set cells" metric)
        def _conv_all6(c: dict) -> bool:
            rs = [c[f"rounds_{s}_{n}"] for s in ("2015", "2018") for n in SIZES]
            return all(r is not None and r["converged"] * 2 >= r["games"] for r in rs)

        def _fails_any6(c: dict) -> bool:
            rs = [c[f"rounds_{s}_{n}"] for s in ("2015", "2018") for n in SIZES]
            return any(r is not None and r["converged"] * 2 < r["games"] for r in rs)

        for prompt in PROMPTS:
            grp_all = cs(prompt)
            d[f"conv_{prompt}_all6_converging_n"] = sum(_conv_all6(c) for c in grp_all)
            d[f"conv_{prompt}_all6_decided_n"] = sum(
                _conv_all6(c) or _fails_any6(c) for c in grp_all
            )
            d[f"conv_{prompt}_all6_failing_n"] = sum(_fails_any6(c) for c in grp_all)
        for prompt in PROMPTS:
            grp = [c for c in cs(prompt) if c["rounds_2015_24"] is not None]
            d[f"conv_{prompt}_n_cells"] = len(grp)
            non = [c["label"] for c in grp if conv_share(c)[0] / conv_share(c)[1] < 0.1]
            d[f"conv_{prompt}_nonconverging"] = sorted(non)
            d[f"conv_{prompt}_nonconverging_n"] = len(non)
            d[f"conv_{prompt}_nonconverging_shares"] = {
                c["label"]: list(conv_share(c)) for c in grp if c["label"] in non
            }
            ok = [c for c in grp if c["label"] not in non]
            d[f"conv_{prompt}_converging_n"] = len(ok)
            for src in ("2015", "2018"):
                for n in SIZES:
                    xs = [x for x in (med(c, src, n) for c in ok) if x is not None]
                    d[f"conv_{prompt}_{src}_{n}_min"] = min(xs)
                    d[f"conv_{prompt}_{src}_{n}_max"] = max(xs)
                    d[f"conv_{prompt}_{src}_{n}_median"] = median(xs)
            # within 3 rounds of the optimizing agent in all six cells
            close = []
            for c in ok:
                if all(
                    med(c, s, n) is not None
                    and abs(med(c, s, n) - rules["optimize"][f"rounds_{s}_{n}"]["median"]) <= 10
                    for s in ("2015", "2018")
                    for n in SIZES
                ):
                    close.append(c["label"])
            d[f"conv_{prompt}_within10_of_optimize"] = sorted(close)
            d[f"conv_{prompt}_within10_of_optimize_n"] = len(close)
            # fraction of games converged across the 2015 cells
            tot = [
                (
                    sum(c[f"rounds_2015_{n}"]["converged"] for n in SIZES if c[f"rounds_2015_{n}"]),
                    sum(c[f"rounds_2015_{n}"]["games"] for n in SIZES if c[f"rounds_2015_{n}"]),
                )
                for c in ok
            ]
            d[f"conv_{prompt}_2015_games"] = sum(t for _, t in tot)
            d[f"conv_{prompt}_2015_converged"] = sum(k for k, _ in tot)
        # history slower than memory (same model, all six cells with both)
        slower, tot_pairs, models_both = [], 0, []
        for lab in models:
            if lab in excl:
                continue
            m, h = cells.get(f"{lab}/memory"), cells.get(f"{lab}/history")
            if not m or not h or m["rounds_2015_24"] is None or h["rounds_2015_24"] is None:
                continue
            if m["label"] in d["conv_memory_nonconverging"]:
                continue
            pairs = [
                (med(m, s, n), med(h, s, n))
                for s in ("2015", "2018")
                for n in SIZES
                if med(h, s, n) is not None and med(m, s, n) is not None
            ]
            if len(pairs) < 2 * len(SIZES):
                continue  # a preliminary cell on either side: the comparison needs all six pairs, so it is not decided
            models_both.append(lab)
            tot_pairs += len(pairs)
            if sum(hh > mm for mm, hh in pairs) >= len(pairs) - 1:
                slower.append(lab)
        d["history_slower_models"] = sorted(slower)
        d["history_slower_n"] = len(slower)
        d["history_slower_of_n"] = len(models_both)
        d["history_not_slower_models"] = sorted(set(models_both) - set(slower))
        h15 = [
            c
            for c in cs("history")
            if c["rounds_2015_24"] is not None and c["label"] not in d["conv_history_nonconverging"]
        ]
        h15 = [c for c in h15 if all(c[f"rounds_2015_{n}"] for n in SIZES)]
        d["history_converging_models"] = sorted(c["label"] for c in h15)
        d["history_converging_n"] = len(h15)
        # share of history cells (2015 N=96) not reached by round 75
        hist_cells = [c for c in cs("history") if c["rounds_2015_24"] is not None]
        d["history_cells_with_games_n"] = len(hist_cells)
        for src in ("2015", "2018"):
            for n in SIZES:
                rs = [c[f"rounds_{src}_{n}"] for c in hist_cells if c[f"rounds_{src}_{n}"]]
                d[f"history_{src}_{n}_never_n"] = sum(1 for r in rs if r["never"])
                d[f"history_{src}_{n}_cells_n"] = len(rs)
        # critical mass (band checks use exact unrounded raw_value for paper design and raw tipping_fraction for 2018)
        for prompt in PROMPTS:
            grp = [c for c in cs(prompt) if c["cm_paper"]]
            d[f"cm_{prompt}_cells_n"] = len(grp)
            reached = [c for c in grp if c["cm_paper"]["raw_value"] is not None]
            d[f"cm_{prompt}_paper_reached_n"] = len(reached)
            d[f"cm_{prompt}_paper_min"] = min(c["cm_paper"]["raw_value"] for c in reached)
            d[f"cm_{prompt}_paper_max"] = max(c["cm_paper"]["raw_value"] for c in reached)
            d[f"cm_{prompt}_paper_median"] = median([c["cm_paper"]["raw_value"] for c in reached])
            not_reached = sorted(c["label"] for c in grp if c["cm_paper"]["raw_value"] is None)
            d[f"cm_{prompt}_paper_never"] = not_reached
            d[f"cm_{prompt}_paper_never_n"] = len(not_reached)
            for lvl, tol in TOL.items():
                ok = sorted(
                    c["label"]
                    for c in reached
                    if cm_lo - tol["cm"] - 1e-9
                    <= c["cm_paper"]["raw_value"]
                    <= cm_hi + tol["cm"] + 1e-9
                )
                d[f"cm_{prompt}_paper_in_band_{lvl}"] = ok
                d[f"cm_{prompt}_paper_in_band_{lvl}_n"] = len(ok)
            g18 = [c for c in grp if c["cm_2018"]]
            r18 = [c for c in g18 if c["cm_2018"]["raw_value"] is not None]
            d[f"cm_{prompt}_2018_cells_n"] = len(g18)
            d[f"cm_{prompt}_2018_reached_n"] = len(r18)
            d[f"cm_{prompt}_2018_min"] = min(c["cm_2018"]["raw_value"] for c in r18)
            d[f"cm_{prompt}_2018_max"] = max(c["cm_2018"]["raw_value"] for c in r18)
            d[f"cm_{prompt}_2018_never_n"] = len(g18) - len(r18)
            d[f"cm_{prompt}_paper_ge30_or_never_n"] = sum(
                1
                for c in grp
                if c["cm_paper"]["raw_value"] is None or c["cm_paper"]["raw_value"] >= 0.30 - 1e-9
            )
            d[f"cm_{prompt}_2018_ge30_or_never_n"] = sum(
                1
                for c in g18
                if c["cm_2018"]["raw_value"] is None or c["cm_2018"]["raw_value"] >= 0.30 - 1e-9
            )
            # 2018 design: cells with fewer than 5 games (the history-prompt Perplexity cells hold 1) are set apart
            thick = [c for c in g18 if c["cm_2018"]["games"] >= 5]
            tr = [c for c in thick if c["cm_2018"]["raw_value"] is not None]
            d[f"cm_{prompt}_2018_thin_n"] = len(g18) - len(thick)
            d[f"cm_{prompt}_2018_thin"] = sorted(
                c["label"] for c in g18 if c["cm_2018"]["games"] < 5
            )
            d[f"cm_{prompt}_2018_thick_n"] = len(thick)
            d[f"cm_{prompt}_2018_thick_reached_n"] = len(tr)
            d[f"cm_{prompt}_2018_thick_never_n"] = len(thick) - len(tr)
            d[f"cm_{prompt}_2018_thick_ge30_or_never_n"] = sum(
                1
                for c in thick
                if c["cm_2018"]["raw_value"] is None or c["cm_2018"]["raw_value"] >= 0.30 - 1e-9
            )
            d[f"cm_{prompt}_2018_thick_min"] = min(
                (c["cm_2018"]["raw_value"] for c in tr), default=None
            )
            d[f"cm_{prompt}_2018_thick_max"] = max(
                (c["cm_2018"]["raw_value"] for c in tr), default=None
            )
            d[f"cm_{prompt}_paper_above_quarter_n"] = sum(
                1
                for c in grp
                if c["cm_paper"]["raw_value"] is None or c["cm_paper"]["raw_value"] > 0.25 + 1e-9
            )
            d[f"cm_{prompt}_2018_above_quarter_n"] = sum(
                1
                for c in g18
                if c["cm_2018"]["raw_value"] is None or c["cm_2018"]["raw_value"] > 0.25 + 1e-9
            )
        # memory-prompt models vs rules in critical mass
        d["cm_memory_paper_span_rules"] = [
            rules["threshold"]["cm_paper"],
            rules["optimize"]["cm_paper"],
        ]
        d["cm_history_paper_25_near_n"] = sum(
            1
            for c in cs("history")
            if c["cm_paper"]
            and c["cm_paper"]["raw_value"] is not None
            and 0.25 < c["cm_paper"]["raw_value"] <= 0.255
        )
        # 6->7 slot non-monotonic dip count among memory-prompt models with probabilities
        d["p_top_memory_dip67"] = sorted(
            c["label"] for c in cs("memory", only_p=True) if c["p_top"][2] < c["p_top"][1]
        )
        d["p_top_memory_dip67_n"] = len(d["p_top_memory_dip67"])
        # --- the "matches people" check --------------------------------------------------------------
        match: dict = {}
        for lvl, tol in TOL.items():
            passes: dict = {"t1": [], "t2": [], "t3": [], "t2_t3": [], "all3": []}
            for key, c in cells.items():
                t1 = (
                    None
                    if c["p_top"] is None
                    else all(
                        abs(m - h) <= tol["p_top"] for m, h in zip(c["p_top"], hp, strict=True)
                    )
                )
                rs = [c[f"rounds_2015_{n}"] for n in SIZES]
                t2 = None if any(r is None for r in rs) else all(
                    (not r["never"]) and r["converged"] >= r["games"] / 2 and r_lo - tol["rounds"] <= r["median"] <= r_hi + tol["rounds"] for r in rs)  # fmt: skip
                cp = c["cm_paper"]
                t3 = (
                    None
                    if cp is None
                    else (
                        cp["raw_value"] is not None
                        and cm_lo - tol["cm"] - 1e-9 <= cp["raw_value"] <= cm_hi + tol["cm"] + 1e-9
                    )
                )
                c.setdefault("match", {})[lvl] = {"t1": t1, "t2": t2, "t3": t3}
                if c["label"] in excl:
                    continue
                if t1:
                    passes["t1"].append(key)
                if t2:
                    passes["t2"].append(key)
                if t3:
                    passes["t3"].append(key)
                if t2 and t3:
                    passes["t2_t3"].append(key)
                if t1 and t2 and t3:
                    passes["all3"].append(key)
            for k, v in passes.items():
                match[f"{lvl}_{k}"] = sorted(v)
                match[f"{lvl}_{k}_n"] = len(v)
            match[f"{lvl}_cells_with_all_three_tests"] = sum(
                1
                for c in cells.values()
                if c["label"] not in excl and None not in c["match"][lvl].values()
            )
            match[f"{lvl}_cells_with_t2_t3"] = sum(
                1
                for c in cells.values()
                if c["label"] not in excl
                and c["match"][lvl]["t2"] is not None
                and c["match"][lvl]["t3"] is not None
            )
        d["match"] = match
        below = [
            c
            for c in cs("memory", only_p=True)
            if all(m < h for m, h in zip(c["p_top"], hp, strict=True))
        ]
        d["p_top_memory_below_min"] = min(x for c in below for x in c["p_top"])
        d["p_top_memory_below_max"] = max(x for c in below for x in c["p_top"])
        d["p_top_history_outside_strict"] = sorted(
            set(c["label"] for c in cs("history", only_p=True))
            - set(d["p_top_history_within_strict"])
        )
        d["cm_paper_rules_gap"] = abs(
            rules["optimize"]["cm_paper"] - rules["threshold"]["cm_paper"]
        )
        d["cells_with_games_n"] = d["cm_memory_cells_n"] + d["cm_history_cells_n"]
        d["match"]["loose_t2_t3_pplx_history_n"] = sum(
            1
            for k in d["match"]["loose_t2_t3"]
            if k.endswith("/history") and models[k.split("/")[0]]["provider"] == "Perplexity"
        )
        d["match"]["strict_t2_t3_pplx_history_n"] = sum(
            1
            for k in d["match"]["strict_t2_t3"]
            if k.endswith("/history") and models[k.split("/")[0]]["provider"] == "Perplexity"
        )
        ok96 = [c for c in cs("memory") if c["rounds_2015_96"] and not c["rounds_2015_96"]["never"]]
        d["conv_memory_2015_96_max_label"] = max(ok96, key=lambda c: c["rounds_2015_96"]["median"])[
            "label"
        ]
        return d

    derived = derive(frozenset({"sonnet-5-5"}))
    derived_with_sonnet = derive(frozenset())
    d = derived

    cal = rcsv(OUT / "item2_calibration.csv")
    calib = {"cells_n": len(cal), "max_abs_gap": max(abs(float(r["predicted_share_t1_writes_argmax"]) - float(r["observed_share_t1_writes_argmax"])) for r in cal),
             "min_observed": min(float(r["observed_share_t1_writes_argmax"]) for r in cal),
             "min_rows": min(int(r["n_rows"]) for r in cal), "max_rows": max(int(r["n_rows"]) for r in cal)}  # fmt: skip
    # --- design and data-quality numbers ---------------------------------------------------------
    rc = replay_counts()
    n_models = len({lab for lab, _ in summ["cells"]})
    conv_total = sum(len(v) for v in raw_conv.values())
    conv_n24_pplx = defaultdict(lambda: [0, 0])
    for (lab, _prompt, _src, n), v in raw_conv.items():
        if models.get(lab, {}).get("provider") == "Perplexity" and n == 24:
            conv_n24_pplx["all"][0] += sum(1 for _, rp in v if rp == 1)
            conv_n24_pplx["all"][1] += len(v)
    one_by_set: dict = {"2015": [0, 0], "2018": [0, 0]}
    for (_lab, _prompt, src, n), v in raw_conv.items():
        if n == 24 and src in one_by_set:
            one_by_set[src][0] += sum(1 for _, rp in v if rp == 1)
            one_by_set[src][1] += len(v)
    design = {
        "labels_n": len(models),
        "models_n": n_models - 1,  # gpt-6-luna and gpt-6-luna-reason are one model
        "workers_labels_n": sum(1 for m in models.values() if m["provider"] == "Workers AI"),
        "pplx_labels_n": sum(1 for m in models.values() if m["provider"] == "Perplexity"),
        "model_prompt_cells_n": len(cells),
        "replay_rows": rc["rows"],
        "replay_games": rc["games"],
        "replay_rounds13_rows": rc["rounds13_rows"],
        "replay_tp_rows": rc["tp_rows"],
        "conv_games_total": conv_total,
        "pplx_n24_one_round_games": conv_n24_pplx["all"][0],
        "pplx_n24_games": conv_n24_pplx["all"][1],
        "n24_one_round_2015": one_by_set["2015"][0],
        "n24_games_2015": one_by_set["2015"][1],
        "n24_one_round_2018": one_by_set["2018"][0],
        "n24_games_2018": one_by_set["2018"][1],
        "logprob_cells_n": sum(1 for c in cells.values() if c["p_top"] is not None),
        "logprob_models_n": len({c["label"] for c in cells.values() if c["p_top"] is not None}),
        "exact_logprob_models_n": len(
            {
                c["label"]
                for c in cells.values()
                if c["p_top"] is not None and c.get("replay", {}).get("logprobs")
            }
        ),
        "mc_prob_models_n": len(
            {
                c["label"]
                for c in cells.values()
                if c["p_top"] is not None and not c.get("replay", {}).get("logprobs")
            }
        ),
        "no_logprob_models_n": len({c["label"] for c in cells.values()})
        - len({c["label"] for c in cells.values() if c["p_top"] is not None}),
    }
    gl = [
        c[f"rounds_{src}_{n}"]["games"]
        for c in cells.values()
        for src in ("2015", "2018")
        for n in SIZES
        if c[f"rounds_{src}_{n}"]
    ]
    design["conv_cells_n"] = len(gl)
    design["conv_cells_games_min"] = min(gl)
    design["conv_cells_under5_n"] = sum(1 for g in gl if g < 5)
    design["conv_cells_under10_n"] = sum(1 for g in gl if g < 10)
    design["conv_cells_games_max"] = max(gl)
    one: dict = defaultdict(lambda: {"games": 0, "one_round": 0, "cells": set()})
    for (lab, prompt, src, n), v in raw_conv.items():
        if n != 24:
            continue
        o = one[models[lab]["provider"]]
        o["games"] += len(v)
        o["one_round"] += sum(1 for _, rp in v if rp == 1)
        if any(rp == 1 for _, rp in v):
            o["cells"].add((lab, prompt, src))
    design["n24_games_all"] = sum(o["games"] for o in one.values())
    design["n24_one_round_games_all"] = sum(o["one_round"] for o in one.values())
    design["n24_one_round_cells_all"] = sum(len(o["cells"]) for o in one.values())
    design["n24_one_round_games_workers"] = one["Workers AI"]["one_round"]
    design["n24_games_workers"] = one["Workers AI"]["games"]
    design["n24_one_round_cells_workers"] = len(one["Workers AI"]["cells"])
    design["n24_one_round_cells_pplx"] = len(one["Perplexity"]["cells"])
    design["no_logprob_models_n"] = (
        design["models_n"] - design["logprob_models_n"]
    )  # Luna counted once
    design["no_logprob_labels_n"] = len(models) - len(
        {c["label"] for c in cells.values() if c["p_top"] is not None}
    )
    design["no_exact_logprob_models_n"] = design["models_n"] - design["exact_logprob_models_n"]
    design["no_exact_logprob_labels_n"] = len(models) - design["exact_logprob_models_n"]
    design["workers_no_logprob"] = sorted(
        lab
        for lab, m in models.items()
        if m["provider"] == "Workers AI"
        and not any(c["p_top"] is not None for _k, c in cells.items() if c["label"] == lab)
    )
    design["workers_no_exact_logprob"] = sorted(
        lab
        for lab, m in models.items()
        if m["provider"] == "Workers AI"
        and not any(
            c["p_top"] is not None and c.get("replay", {}).get("logprobs")
            for c in cells.values()
            if c["label"] == lab
        )
    )
    sub = {
        k: c["replay_counts"]
        for k, c in cells.items()
        if c["replay_counts"] and c["replay_counts"]["rows"] < rc["rows"]
    }
    design["replay_subset_cells"] = sub
    design["replay_subset_models"] = sorted({k.split("/")[0] for k in sub})
    design["replay_subset_models_n"] = len(design["replay_subset_models"])
    design["replay_subset_rows_min"] = min(v["rows"] for v in sub.values())
    design["replay_subset_rows_max"] = max(v["rows"] for v in sub.values())
    design["replay_subset_tp_rows_min"] = min(v["tp_rows"] for v in sub.values())
    design["replay_subset_tp_rows_max"] = max(v["tp_rows"] for v in sub.values())
    design["conv_n24_one_round_cells_n"] = sum(
        1
        for c in cells.values()
        if c["rounds_2015_24"] and c["rounds_2015_24"]["one_round_games"] > 0
    )
    assert design["replay_tp_rows"] == 8868 and design["replay_rounds13_rows"] == 17366, design
    sf = {k: v for k, v in cells["sonnet-5-5/history"]["fallback_share_by_file"].items()}
    sm = {k: v for k, v in cells["sonnet-5-5/memory"]["fallback_share_by_file"].items()}
    allv = [
        v
        for k in ("sonnet-5-5/history", "sonnet-5-5/memory")
        for v in cells[k]["fallback_share_by_file"].values()
    ]
    other_pplx = [v for lab in ("haiku-5.5", "glm-5.3-flash", "gpt-6-luna", "gpt-6-luna-reason", "gemini-3.5-flash-lite")
                  for p in PROMPTS if f"{lab}/{p}" in cells for v in cells[f"{lab}/{p}"]["fallback_share_by_file"].values()]  # fmt: skip
    qa = {k: v for k, v, _ in QA_AUDITED if k != "modal_runs_count"}
    qa.update({
        "sonnet_meta_fallback_min_pct": 100 * min(allv), "sonnet_meta_fallback_max_pct": 100 * max(allv),
        "other_pplx_meta_fallback_max_pct": 100 * max(other_pplx),
        "sonnet_meta_history": sf, "sonnet_meta_memory": sm,
    })  # fmt: skip
    cf_open = [
        v
        for lab, m in models.items()
        if m["provider"] == "Workers AI"
        for p in PROMPTS
        if f"{lab}/{p}" in cells
        for v in cells[f"{lab}/{p}"]["fallback_share_by_file"].values()
    ]
    qa["cf_meta_fallback_max_pct"] = 100 * max(cf_open)
    for p_ in PROMPTS:
        rcn = cells[f"haiku-5.5/{p_}"]["replay_counts"]
        qa[f"haiku_replay_{p_}_fallback_rows"] = rcn["fallback_rows"]
        qa[f"haiku_replay_{p_}_rows"] = rcn["rows"]
        qa[f"haiku_replay_{p_}_fallback_pct"] = 100 * rcn["fallback_rows"] / rcn["rows"]
        qa[f"haiku_replay_{p_}_fallback_hit_pct"] = (
            100 * rcn["fallback_hits"] / rcn["fallback_rows"]
        )
        qa[f"haiku_replay_{p_}_hit_pct"] = 100 * rcn["hits"] / rcn["rows"]
    # games played twice in one file (QA note, section 2.1)
    units = [
        json.loads(line)["unit"]
        for line in (OUT / "llm" / "conv_llama-3.3-70b-history.jsonl").read_text().splitlines()
    ]
    qa["llama33_history_conv_lines"] = len(units)
    qa["llama33_history_conv_distinct_units"] = len(set(units))
    qa["llama33_history_conv_repeated_games"] = len(units) - len(set(units))
    # call dates (ledger timestamps of every call, pilots included, plus per-provider and per-model spans)
    stamps = []
    cf_stamps, pplx_stamps, rob_stamps = [], [], []
    cf_by_api: dict[str, list[str]] = defaultdict(list)
    for f in sorted(RES.glob("cf_ledger*.csv")):
        for r in rcsv(f):
            stamps.append(r["time_utc"])
            cf_stamps.append(r["time_utc"])
            cf_by_api[r["model"]].append(r["time_utc"])
    for f in sorted(RES.glob("pplx_ledger_*.csv")):
        for r in rcsv(f):
            stamps.append(r["time_utc"])
            pplx_stamps.append(r["time_utc"])
    for f in sorted((RES / "robustness").glob("ledger_*.csv")):
        for r in rcsv(f):
            rob_stamps.append(r["time_utc"])
    qa["ledger_first_utc"], qa["ledger_last_utc"] = min(stamps), max(stamps)
    per_model_dates: dict[str, str] = {}
    for lab, m in models.items():
        if m["provider"] == "Workers AI":
            ts = cf_by_api.get(m["api_id"], [])
        else:
            ts = []
            for f in sorted(RES.glob(f"pplx_ledger_{lab}*.csv")):
                if f.stem in (f"pplx_ledger_{lab}", f"pplx_ledger_{lab}-full"):
                    ts += [r["time_utc"] for r in rcsv(f)]
        a, b = min(ts)[:10], max(ts)[:10]
        per_model_dates[lab] = a if a == b else f"{a} to {b}"
    reproducibility = {
        "workers_ai_first_date": min(cf_stamps)[:10],
        "workers_ai_last_date": max(cf_stamps)[:10],
        "perplexity_first_date": min(pplx_stamps)[:10],
        "perplexity_last_date": max(pplx_stamps)[:10],
        "robustness_first_date": min(rob_stamps)[:10],
        "robustness_last_date": max(rob_stamps)[:10],
        "models": [
            {
                "label": lab,
                "name": m["name"],
                "provider": m["provider"],
                "api_id": m["api_id"],
                "dates_utc": per_model_dates[lab],
            }
            for lab, m in models.items()
        ],
    }

    # cell_stats intervals attached to each cell (rounds and paper-design critical mass)
    cs_by = {(r["agent"], r["prompt"], r["column"]): r for r in s_raw["cell_stats"] if r["prompt"]}
    for _key, c in cells.items():
        lab, prompt = c["label"], c["prompt"]
        for src in ("2015", "2018"):
            for n in SIZES:
                rc_ = c[f"rounds_{src}_{n}"]
                st = cs_by.get((lab, prompt, f"Rounds, {src} N={n}"))
                if rc_ and st:
                    rc_["lo"], rc_["hi"] = st["lo"], st["hi"]
        st_p = cs_by.get((lab, prompt, "Critical mass, paper design (N=24)"))
        if c["cm_paper"] and st_p:
            c["cm_paper"]["lo"], c["cm_paper"]["hi"] = st_p["lo"], st_p["hi"]

    # robustness block summary (from results/robustness/summary.json, rebuilt by scripts/robustness_summary.py)
    rob_raw = json.loads((RES / "robustness/summary.json").read_text())
    cm_all_map = {(r["variant"], r["prompt"], r["measure"]): r for r in rob_raw["cm_all"]}
    cm_same_map = {(r["variant"], r["prompt"], r["measure"]): r for r in rob_raw["cm_same"]}
    lvp = rob_raw["label_vs_paraphrase"]

    def _fci(t: list[float], dec: int = 2) -> str:
        return f"{t[0]:+.{dec}f} [{t[1]:+.{dec}f}, {t[2]:+.{dec}f}]"

    def _ftip(t: dict) -> str:
        if t["estimate"] is None:
            return "n/a"
        if t["lo"] is None or t["hi"] is None:
            return f"{t['estimate']:.3f} [n/a]"
        return f"{t['estimate']:.3f} [{t['lo']:.3f}, {t['hi']:.3f}]"

    eq_vals = [r["variant_eq_threshold"][0] for r in rob_raw["replay"]] + [
        r["base_eq_threshold"][0] for r in rob_raw["replay"]
    ]
    conv_same_med_excl0 = sum(
        not (r["median_diff"][1] <= 0 <= r["median_diff"][2]) for r in rob_raw["conv_same"]
    )
    conv_same_mean_excl0 = sum(
        not (r["mean_diff"][1] <= 0 <= r["mean_diff"][2]) for r in rob_raw["conv_same"]
    )
    robustness = {
        "conv_games": sum(r["variant_games"] for r in rob_raw["conv_all"]),
        "conv_converged": sum(r["converged_variant"] for r in rob_raw["conv_all"]),
        "conv_zero_in_all_ci": all(
            r["median_diff"][1] <= 0 <= r["median_diff"][2]
            and r["mean_diff"][1] <= 0 <= r["mean_diff"][2]
            for r in rob_raw["conv_all"]
        ),
        "conv_same_cells": len(rob_raw["conv_same"]),
        "conv_same_med_excl0_n": conv_same_med_excl0,
        "conv_same_mean_excl0_n": conv_same_mean_excl0,
        "replay_rows": rob_raw["replay"][0]["rows"],
        "replay_max_shift_pts": max(abs(r["diff_hit"][0]) for r in rob_raw["replay"]) * 100,
        "replay_names_hist_diff": _fci(
            next(
                r for r in rob_raw["replay"] if r["variant"] == "names" and r["prompt"] == "history"
            )["diff_hit"],
            3,
        ),
        "replay_eq_min_pct": min(eq_vals) * 100,
        "replay_eq_max_pct": max(eq_vals) * 100,
        "names_real_replies": sum(v["real_name_replies"] for v in rob_raw["names_meta"].values()),
        "names_outside_conv": sum(
            v["outside_token_set"]
            for k, v in rob_raw["names_meta"].items()
            if k.startswith("conv_")
        ),
        "temp0_mem_maj_diff": _fci(cm_all_map[("temp0", "memory", "majority")]["flip_diff"], 2),
        "base_mem_tip": _ftip(cm_all_map[("paraphrase", "memory", "strict")]["tip_base"]),
        "paraphrase_mem_strict_diff": _fci(
            cm_all_map[("paraphrase", "memory", "strict")]["flip_diff"], 2
        ),
        "paraphrase_mem_maj_diff": _fci(
            cm_all_map[("paraphrase", "memory", "majority")]["flip_diff"], 2
        ),
        "paraphrase_mem_strict_diff_same": _fci(
            cm_same_map[("paraphrase", "memory", "strict")]["flip_diff"], 2
        ),
        "paraphrase_mem_maj_diff_same": _fci(
            cm_same_map[("paraphrase", "memory", "majority")]["flip_diff"], 2
        ),
        "paraphrase_mem_tip_strict": _ftip(
            cm_all_map[("paraphrase", "memory", "strict")]["tip_variant"]
        ),
        "paraphrase_mem_tip_maj": _ftip(
            cm_all_map[("paraphrase", "memory", "majority")]["tip_variant"]
        ),
        "label_mem_strict_diff": _fci(
            cm_all_map[("paraphrase-label", "memory", "strict")]["flip_diff"], 2
        ),
        "label_mem_maj_diff": _fci(
            cm_all_map[("paraphrase-label", "memory", "majority")]["flip_diff"], 2
        ),
        "label_mem_strict_diff_same": _fci(
            cm_same_map[("paraphrase-label", "memory", "strict")]["flip_diff"], 2
        ),
        "label_mem_maj_diff_same": _fci(
            cm_same_map[("paraphrase-label", "memory", "majority")]["flip_diff"], 2
        ),
        "label_mem_tip_strict": _ftip(
            cm_all_map[("paraphrase-label", "memory", "strict")]["tip_variant"]
        ),
        "label_mem_tip_maj": _ftip(
            cm_all_map[("paraphrase-label", "memory", "majority")]["tip_variant"]
        ),
        "label_vs_paraphrase_mem_strict": _fci(lvp["memory_strict"]["flip_diff"], 2),
        "label_vs_paraphrase_mem_maj": _fci(lvp["memory_majority"]["flip_diff"], 2),
        "label_hist_strict_diff": _fci(
            cm_all_map[("paraphrase-label", "history", "strict")]["flip_diff"], 2
        ),
        "label_hist_maj_diff": _fci(
            cm_all_map[("paraphrase-label", "history", "majority")]["flip_diff"], 2
        ),
        "probe_replies": sum(r["replies"] for r in rob_raw["probe"]),
        "probe_q12_replies": sum(
            r["q1_yes"] + r["q1_partial"] + r["q1_no"] + r["q2_yes"] + r["q2_partial"] + r["q2_no"]
            for r in rob_raw["probe"]
        ),
        "probe_q3_replies": sum(r.get("q3_replies", 0) for r in rob_raw["probe"]),
        "probe_q3_author_mentions": sum(r.get("q3_names_authors", 0) for r in rob_raw["probe"]),
        "probe_source_hits": sum(r["names_as_source"] for r in rob_raw["probe"]),
        "gemini_q1_yes": sum(
            r["q1_yes"] for r in rob_raw["probe"] if r["model"] == "gemini-3.5-flash-lite"
        ),
        "gemini_q2_yes": sum(
            r["q2_yes"] for r in rob_raw["probe"] if r["model"] == "gemini-3.5-flash-lite"
        ),
        "gemini_q2_other": sum(
            r["q2_yes"] - r["names_as_source"]
            for r in rob_raw["probe"]
            if r["model"] == "gemini-3.5-flash-lite"
        ),
        "luna_paraphrase_q1_yes": sum(
            r["q1_yes"]
            for r in rob_raw["probe"]
            if r["model"] == "gpt-6-luna" and r["desc"] == "paraphrase"
        ),
        "cm_rows": [
            {
                "variant": v,
                "prompt": p,
                "games": f"{cm_all_map[(v, p, 'strict')]['base_games']}/{cm_all_map[(v, p, 'strict')]['variant_games']}",
                "strict_diff": _fci(cm_all_map[(v, p, "strict")]["flip_diff"], 2).replace(
                    ", ", ","
                ),
                "maj_diff": _fci(cm_all_map[(v, p, "majority")]["flip_diff"], 2).replace(", ", ","),
                "tip_strict": _ftip(cm_all_map[(v, p, "strict")]["tip_variant"]).replace(", ", ","),
                "tip_maj": _ftip(cm_all_map[(v, p, "majority")]["tip_variant"]).replace(", ", ","),
            }
            for p in ("memory", "history")
            for v in ("paraphrase", "paraphrase-label", "names", "temp0", "temp0.5")
            if (v, p, "strict") in cm_all_map
        ],
    }
    # SI Table S8 reproduction (unseeded protocol, 3,000 games per cell)
    s8 = rcsv(OUT / "repro_tableS8_convergence.csv")
    keep = [r for r in s8 if r["agent"] != "optimize"]
    s8d = {
        "cells_n": len(keep),
        "max_abs_diff_rounds": max(abs(float(r["diff_mean"])) for r in keep),
    }
    rt = [float(r["diff_mean"]) for r in s8 if r["agent"] == "optimize"]
    s8d["max_abs_diff_rounds_up"] = (
        math.ceil(s8d["max_abs_diff_rounds"] * 100 - 1e-9) / 100
    )  # 0.502 -> 0.51
    pub = {(r["agent"], r["N"]): float(r["published_mean"]) for r in s8}
    s8d["published_optimize_24"], s8d["published_threshold_24"] = (
        pub[("optimize", "24")],
        pub[("threshold", "24")],
    )
    s8d["published_optimize_min"] = min(
        float(r["published_mean"]) for r in s8 if r["agent"] == "optimize"
    )
    s8d["published_optimize_max"] = max(
        float(r["published_mean"]) for r in s8 if r["agent"] == "optimize"
    )
    s8d["random_ties_diff_min"], s8d["random_ties_diff_max"] = min(rt), max(rt)
    s8d["random_ties_faster_min"], s8d["random_ties_faster_max"] = -max(rt), -min(rt)
    qa["s8"] = s8d

    # one-round games (all N = 24 conv games, Perplexity models), per model
    out = {
        "generated_from": "results/three_experiments (summary_table.json, item*.csv, llm/*.jsonl, replay_t0/*.rows.csv), results/QA_2026-12-02.md",
        "summary_table_generated_utc": s_raw["generated_utc"],
        "tolerances": TOL,
        "design": design,
        "people": hum,
        "rules": rules,
        "cells": cells,
        "cell_order": [
            f"{name_to_label[r[0].rsplit(', ', 1)[0]]}/{r[0].rsplit(', ', 1)[1].split()[0]}"
            for r in s_raw["rows"][5:]
        ],
        "preliminary": {
            "note": PRELIM_NOTE,
            "min_games": 8,
            "rounds_cells_n": sum(
                r["test"] == "rounds" and r["preliminary"] and bool(r["prompt"])
                for r in s_raw["cell_stats"]
            ),
            "cm_paper_cells_n": sum(
                r["test"] == "critical_mass_paper" and r["preliminary"] and bool(r["prompt"])
                for r in s_raw["cell_stats"]
            ),
            "cm_2018_cells_n": sum(
                r["test"] == "critical_mass_2018" and r["preliminary"] and bool(r["prompt"])
                for r in s_raw["cell_stats"]
            ),
            "cells": sorted("/".join(k) for k in prelim),
        },
        "derived": derived,
        "derived_with_sonnet": derived_with_sonnet,
        "qa": qa,
        "calibration": calib,
        "reproducibility": reproducibility,
        "robustness": robustness,
    }
    (PAPER / "numbers.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(
        f"wrote {PAPER / 'numbers.json'}: {len(cells)} model-prompt cells, {len(d)} derived values"
    )


if __name__ == "__main__":
    main()
