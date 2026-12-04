# ruff: noqa: E501
"""Numbers quoted in the prose of open-models-page, computed from summary_table.json (never typed in).

    uv run python scripts/page_claims.py          # writes open-models-page/src/claims.json
    tests/test_page_numbers.py recomputes this file and fails if the page or claims.json is stale.

Definitions (they are also printed on the page): a setting is one model with one prompt (GPT-6 Luna with
no and with low reasoning count as two settings of one model). Headline claims leave out Claude Sonnet 5.5
(owner decision of 2 Dec 2026; QA_2026-12-02.md, section 6: it falls back to the newest remembered name
on 1 to 14 percent of its decisions). A cell "converges" when at least half of its games converged.
The human range is the green band of the authors' Fig. 4: 20 to 30 rounds, 20 to 25 percent critical mass.
A cell with fewer than 8 finished games is "preliminary" (``cell_stats`` of the table, 3 Dec 2026): it stays in
the table and is marked, but it is treated as not run. It can neither pass nor fail a setting. A positive claim
("converges", "in band") therefore needs every cell it names to be non-preliminary, a negative claim ("does not
converge") needs one non-preliminary cell that fails, and a setting with no non-preliminary game cell left is
dropped from the counts (STATS_2026-12-03.md, sections 2 and 3). Next-choice counts read no game cells.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT_DIR = RES / "three_experiments"
TABLE = OUT_DIR / "summary_table.json"
ROB = RES / "robustness/summary.json"
OUT = ROOT / "open-models-page/src/claims.json"
N_NON_MODEL_ROWS = 5  # people and the four rule agents come first
SONNET = "Claude Sonnet 5.5"


def conv(cell: str):
    m = re.match(r"(>?)([\d.]+) \((\d+)/(\d+)\)$", cell)
    if not m:
        return None
    return {"over": bool(m[1]), "median": float(m[2]), "conv": int(m[3]), "games": int(m[4])}


def cm(cell: str):
    m = re.match(r"(>?)([\d.]+)", cell)
    return {"over": bool(m[1]), "value": float(m[2])} if m else None


PPLX = ("haiku-5.5", "glm-5.3-flash", "gpt-6-luna", "gpt-6-luna-reason", "sonnet-5-5",
        "gemini-3.5-flash-lite")  # fmt: skip


def one_round_games() -> dict:
    """From the raw game files: N = 24 one-round convergence game counts across both providers.
    A game file may hold a unit twice; the first line wins (QA_2026-12-02.md, section 2)."""
    pplx_total = pplx_one = all_total = all_one = 0
    w_total = w_one = s15_total = s15_one = s18_total = s18_one = 0
    for path in sorted((ROOT / "results/three_experiments/llm").glob("conv_*.jsonl")):
        seen = set()
        for line in path.read_text().splitlines():
            rec = json.loads(line)
            if rec["unit"] in seen:
                continue
            seen.add(rec["unit"])
            for g in rec["rows"]:
                if int(g["n"]) == 24 and str(g["temperature"]) in ("1", "1.0"):
                    is_one = int(g["rounds_played"] == 1)
                    all_total += 1
                    all_one += is_one
                    if g["agent"] in PPLX:
                        pplx_total += 1
                        pplx_one += is_one
                    else:
                        w_total += 1
                        w_one += is_one
                    if str(g["set"]) == "2015":
                        s15_total += 1
                        s15_one += is_one
                    elif str(g["set"]) == "2018":
                        s18_total += 1
                        s18_one += is_one
    return {
        "all_games": all_total,
        "all_one": all_one,
        "pplx_games": pplx_total,
        "pplx_one": pplx_one,
        "workers_games": w_total,
        "workers_one": w_one,
        "set2015_games": s15_total,
        "set2015_one": s15_one,
        "set2018_games": s18_total,
        "set2018_one": s18_one,
    }


def preliminary_cells(table: dict) -> set[tuple]:
    """{(label, prompt, test, column)} of the cells with fewer than 8 games (cell_stats, language models only)."""
    return {
        (r["agent"], r["prompt"], r["test"], r["column"])
        for r in table["cell_stats"]
        if r["preliminary"] and r["prompt"]
    }


def _rcsv(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def _individual_stats(models: list[dict]) -> dict:
    """Individual-level P(top name) and next-choice stats (Sonnet 5.5 left out), from item2_*.csv."""
    probs = [
        r for r in _rcsv(OUT_DIR / "item2_name_probs.csv") if r["top_slots"] in ("5", "6", "7")
    ]
    agree = [
        r
        for r in _rcsv(OUT_DIR / "item2_agreement.csv")
        if r["set"] == "all" and r["subset"] == "threshold"
    ]
    human_p, human_hi = {}, {}
    for r in probs:
        if r["model"] == "Gemma 4 26B A4B" and r["prompt"] == "memory":
            k = int(r["top_slots"])
            human_p[k] = float(r["human_share_top_name"])
            human_hi[k] = float(r["human_share_top_name_hi"])
    hp = [human_p[5], human_p[6], human_p[7]]
    hhi = [human_hi[5], human_hi[6], human_hi[7]]
    tpk = [5 / 12, 6 / 12, 7 / 12]
    name_to_label = {m["name"]: m["label"] for m in models}
    p_by: dict[tuple[str, str], dict[int, float]] = {}
    for r in probs:
        lab = name_to_label.get(r["model"])
        if lab and not r["model"].startswith(SONNET):
            p_by.setdefault((lab, r["prompt"]), {})[int(r["top_slots"])] = float(
                r["model_prob_top_name"]
            )
    mem_p = [
        (lab, [d[5], d[6], d[7]])
        for (lab, pr), d in sorted(p_by.items())
        if pr == "memory" and len(d) == 3
    ]
    his_p = [
        (lab, [d[5], d[6], d[7]])
        for (lab, pr), d in sorted(p_by.items())
        if pr == "history" and len(d) == 3
    ]
    above_hi = [(lab, v) for lab, v in mem_p if all(x > h for x, h in zip(v, hhi, strict=True))]
    nearer_opt = [
        lab for lab, v in above_hi if all((1 - x) < (x - t) for x, t in zip(v, tpk, strict=True))
    ]
    partly_above = [
        lab
        for lab, v in mem_p
        if not all(x > h for x, h in zip(v, hhi, strict=True))
        and any(x > h for x, h in zip(v, hhi, strict=True))
    ]
    below_all = [lab for lab, v in mem_p if all(x < h for x, h in zip(v, hp, strict=True))]
    his_w10 = [
        lab for lab, v in his_p if all(abs(x - h) <= 0.10 for x, h in zip(v, hp, strict=True))
    ]
    his_w15 = [
        lab for lab, v in his_p if all(abs(x - h) <= 0.15 for x, h in zip(v, hp, strict=True))
    ]

    # Next-choice vs TP on shared rows (95% cluster bootstrap excludes zero)
    def next_split(prompt: str) -> dict:
        grp = [r for r in agree if r["prompt"] == prompt and not r["model"].startswith(SONNET)]
        above = [r for r in grp if float(r["diff_t0_lo"]) > 0]
        below = [r for r in grp if float(r["diff_t0_hi"]) < 0]
        same = [r for r in grp if float(r["diff_t0_lo"]) <= 0 <= float(r["diff_t0_hi"])]
        return {
            "n": len(grp),
            "above": len(above),
            "same": len(same),
            "below": len(below),
            "above_diff_min_pts": f"{min(float(r['diff_t0']) for r in above) * 100:.1f}"
            if above
            else "-",
            "above_diff_max_pts": f"{max(float(r['diff_t0']) for r in above) * 100:.1f}"
            if above
            else "-",
        }

    return {
        "p_top_models": len(mem_p),
        "p_top_no_logprob_models": len({m["api_id"] for m in models}) - len(mem_p),
        "p_top_memory_above_hi": len(above_hi),
        "p_top_memory_nearer_opt": len(nearer_opt),
        "p_top_memory_partly_above": len(partly_above),
        "p_top_memory_below_people": len(below_all),
        "p_top_memory_above_5_min": f"{min(v[0] for _, v in above_hi):.2f}",
        "p_top_memory_above_5_max": f"{max(v[0] for _, v in above_hi):.2f}",
        "p_top_memory_above_7_min": f"{min(v[2] for _, v in above_hi):.2f}",
        "p_top_memory_above_7_max": f"{max(v[2] for _, v in above_hi):.2f}",
        "p_top_history_within_010": len(his_w10),
        "p_top_history_within_015": len(his_w15),
        "next_tp_memory": next_split("memory"),
        "next_tp_history": next_split("history"),
    }


def _reproducibility_dates(models: list[dict]) -> dict:
    """Exact UTC date spans from the ledgers per provider and per model label."""
    cf_by_api: dict[str, list[str]] = {}
    for pat in ("cf_ledger.csv", "cf_ledger_*.csv"):
        for f in sorted(RES.glob(pat)):
            for r in _rcsv(f):
                cf_by_api.setdefault(r["model"], []).append(r["time_utc"])
    per_model: dict[str, str] = {}
    cf_all: list[str] = []
    pplx_all: list[str] = []
    for m in models:
        lab = m["label"]
        if m["provider"] == "Workers AI":
            ts = cf_by_api.get(m["api_id"], [])
            cf_all += ts
        else:
            ts = []
            for f in sorted(RES.glob(f"pplx_ledger_{lab}*.csv")):
                if f.stem in (f"pplx_ledger_{lab}", f"pplx_ledger_{lab}-full"):
                    ts += [r["time_utc"] for r in _rcsv(f)]
            pplx_all += ts
        if ts:
            a, b = min(ts)[:10], max(ts)[:10]
            per_model[lab] = a if a == b else f"{a} to {b}"
    rob_ts: list[str] = []
    for f in sorted((RES / "robustness").glob("ledger_*.csv")):
        rob_ts += [r["time_utc"] for r in _rcsv(f)]
    return {
        "workers_ai_span": f"{min(cf_all)[:10]} to {max(cf_all)[:10]}" if cf_all else "-",
        "perplexity_span": f"{min(pplx_all)[:10]} to {max(pplx_all)[:10]}" if pplx_all else "-",
        "robustness_span": f"{min(rob_ts)[:10]} to {max(rob_ts)[:10]}" if rob_ts else "-",
        "per_model": per_model,
    }


def _robustness_summary() -> dict:
    """Compact robustness figures read from results/robustness/summary.json."""
    if not ROB.exists():
        return {}
    d = json.loads(ROB.read_text())
    conv = d["conv_all"]
    cm_all = {(r["variant"], r["prompt"], r["measure"]): r for r in d["cm_all"]}
    cm_same = {(r["variant"], r["prompt"], r["measure"]): r for r in d["cm_same"]}

    def fci(t: list[float], dec: int = 2) -> str:
        return f"{t[0]:+.{dec}f} [{t[1]:+.{dec}f}, {t[2]:+.{dec}f}]"

    def ftip(t: dict) -> str:
        if t["estimate"] is None:
            return "n/a"
        if t["lo"] is None or t["hi"] is None:
            return f"{t['estimate']:.3f} [n/a]"
        return f"{t['estimate']:.3f} [{t['lo']:.3f}, {t['hi']:.3f}]"

    # Convergence: all variant games converged (first 4 variants = 192; with paraphrase-label = 240)
    total_conv_games = sum(r["variant_games"] for r in conv)
    total_conv_ok = sum(r["converged_variant"] for r in conv)
    conv_zero_in_ci = all(
        r["median_diff"][1] <= 0 <= r["median_diff"][2]
        and r["mean_diff"][1] <= 0 <= r["mean_diff"][2]
        for r in conv
    )
    conv_same = d["conv_same"]
    conv_same_med_excl0 = sum(
        not (r["median_diff"][1] <= 0 <= r["median_diff"][2]) for r in conv_same
    )
    conv_same_mean_excl0 = sum(not (r["mean_diff"][1] <= 0 <= r["mean_diff"][2]) for r in conv_same)
    replay_max_pts = max(abs(r["diff_hit"][0]) for r in d["replay"]) * 100
    names_real = sum(v["real_name_replies"] for v in d["names_meta"].values())
    names_out_conv = sum(
        v["outside_token_set"] for k, v in d["names_meta"].items() if k.startswith("conv_")
    )
    probe_total = sum(r["replies"] for r in d["probe"])
    probe_q12 = sum(
        r["q1_yes"] + r["q1_partial"] + r["q1_no"] + r["q2_yes"] + r["q2_partial"] + r["q2_no"]
        for r in d["probe"]
    )
    probe_source_hits = sum(r["names_as_source"] for r in d["probe"])
    gemini_q1_yes = sum(r["q1_yes"] for r in d["probe"] if r["model"] == "gemini-3.5-flash-lite")
    gemini_q2_yes = sum(r["q2_yes"] for r in d["probe"] if r["model"] == "gemini-3.5-flash-lite")
    luna_para_q1_yes = sum(
        r["q1_yes"] for r in d["probe"] if r["model"] == "gpt-6-luna" and r["desc"] == "paraphrase"
    )

    cm_rows = []
    for prompt in ("memory", "history"):
        for variant in ("paraphrase", "paraphrase-label", "names", "temp0", "temp0.5"):
            rs = cm_all.get((variant, prompt, "strict"))
            rm = cm_all.get((variant, prompt, "majority"))
            if not rs or not rm:
                continue
            cm_rows.append(
                {
                    "variant": variant,
                    "prompt": prompt,
                    "games": f"{rs['base_games']} / {rs['variant_games']}",
                    "strict_diff": fci(rs["flip_diff"], 2),
                    "majority_diff": fci(rm["flip_diff"], 2),
                    "tip_base": ftip(rs["tip_base"]),
                    "tip_variant_strict": ftip(rs["tip_variant"]),
                    "tip_variant_majority": ftip(rm["tip_variant"]),
                }
            )
    replay_rows = [
        {
            "variant": r["variant"],
            "prompt": r["prompt"],
            "rows": r["rows"],
            "base_hit": f"{r['base_hit'][0]:.3f} [{r['base_hit'][1]:.3f}, {r['base_hit'][2]:.3f}]",
            "variant_hit": f"{r['variant_hit'][0]:.3f} [{r['variant_hit'][1]:.3f}, {r['variant_hit'][2]:.3f}]",
            "diff_hit": fci(r["diff_hit"], 3),
            "eq_threshold": f"{r['variant_eq_threshold'][0]:.3f}",
        }
        for r in d["replay"]
    ]
    lvp = d.get("label_vs_paraphrase", {})
    eq_vals = [r["variant_eq_threshold"][0] for r in d["replay"]] + [
        r["base_eq_threshold"][0] for r in d["replay"]
    ]
    return {
        "conv_games": total_conv_games,
        "conv_converged": total_conv_ok,
        "conv_all_zero_in_ci": conv_zero_in_ci,
        "conv_same_cells": len(conv_same),
        "conv_same_med_zero_n": len(conv_same) - conv_same_med_excl0,
        "conv_same_med_excl0": conv_same_med_excl0,
        "conv_same_mean_excl0": conv_same_mean_excl0,
        "replay_max_shift_pts": f"{replay_max_pts:.1f}",
        "replay_eq_min_pct": f"{min(eq_vals) * 100:.1f}",
        "replay_eq_max_pct": f"{max(eq_vals) * 100:.1f}",
        "temp0_mem_maj_diff": fci(cm_all[("temp0", "memory", "majority")]["flip_diff"], 2),
        "names_real_replies": names_real,
        "names_outside_conv": names_out_conv,
        "probe_replies": probe_total,
        "probe_q12_replies": probe_q12,
        "probe_source_hits": probe_source_hits,
        "gemini_q1_yes": gemini_q1_yes,
        "gemini_q2_yes": gemini_q2_yes,
        "gemini_q2_other_sources": gemini_q2_yes - probe_source_hits,
        "luna_paraphrase_q1_yes": luna_para_q1_yes,
        "paraphrase_mem_strict_diff": fci(
            cm_all[("paraphrase", "memory", "strict")]["flip_diff"], 2
        ),
        "paraphrase_mem_maj_diff": fci(
            cm_all[("paraphrase", "memory", "majority")]["flip_diff"], 2
        ),
        "paraphrase_mem_tip_strict": ftip(
            cm_all[("paraphrase", "memory", "strict")]["tip_variant"]
        ),
        "paraphrase_mem_tip_maj": ftip(cm_all[("paraphrase", "memory", "majority")]["tip_variant"]),
        "base_mem_tip": ftip(cm_all[("paraphrase", "memory", "strict")]["tip_base"]),
        "label_mem_strict_diff": fci(
            cm_all[("paraphrase-label", "memory", "strict")]["flip_diff"], 2
        )
        if ("paraphrase-label", "memory", "strict") in cm_all
        else "-",
        "label_mem_maj_diff": fci(
            cm_all[("paraphrase-label", "memory", "majority")]["flip_diff"], 2
        )
        if ("paraphrase-label", "memory", "majority") in cm_all
        else "-",
        "label_mem_tip_strict": ftip(
            cm_all[("paraphrase-label", "memory", "strict")]["tip_variant"]
        )
        if ("paraphrase-label", "memory", "strict") in cm_all
        else "-",
        "label_mem_tip_maj": ftip(cm_all[("paraphrase-label", "memory", "majority")]["tip_variant"])
        if ("paraphrase-label", "memory", "majority") in cm_all
        else "-",
        "label_vs_paraphrase_mem_strict": fci(lvp["memory_strict"]["flip_diff"], 2)
        if "memory_strict" in lvp
        else "-",
        "label_vs_paraphrase_mem_maj": fci(lvp["memory_majority"]["flip_diff"], 2)
        if "memory_majority" in lvp
        else "-",
        "label_hist_strict_diff": fci(
            cm_all[("paraphrase-label", "history", "strict")]["flip_diff"], 2
        )
        if ("paraphrase-label", "history", "strict") in cm_all
        else "-",
        "label_hist_maj_diff": fci(
            cm_all[("paraphrase-label", "history", "majority")]["flip_diff"], 2
        )
        if ("paraphrase-label", "history", "majority") in cm_all
        else "-",
        "label_hist_games": cm_same[("paraphrase-label", "history", "strict")]["variant_games"]
        if ("paraphrase-label", "history", "strict") in cm_same
        else 0,
        "cm_rows": cm_rows,
        "replay_rows": replay_rows,
        "probe_rows": d["probe"],
    }


def fmt(x: float) -> str:
    return f"{x:g}"


def compute(table: dict) -> dict:
    rows = table["rows"]
    models = table["models"]
    name_to_label = {m["name"]: m["label"] for m in models}
    prelim = preliminary_cells(table)
    cols = table["columns"]
    # Exact unrounded critical-mass crossing from cell_stats (used for all band checks, matching paper/make_numbers.py)
    raw_cm = {
        (r["agent"], r["prompt"]): r["estimate"]
        for r in table["cell_stats"]
        if r["test"] == "critical_mass_paper" and r["prompt"]
    }
    settings = []
    for r in rows[N_NON_MODEL_ROWS:]:
        name, _, prompt = r[0].rpartition(", ")
        prompt = prompt.removesuffix(" prompt")
        raw_cells = [conv(c) for c in r[4:10]]
        if raw_cells[0] is None:
            continue  # "-": not run
        label = name_to_label[name]
        cm_cell = cm(r[10])
        if cm_cell is not None:
            est = raw_cm.get((label, prompt))
            cm_cell["raw"] = est  # None when curve never crossed 0.5
        # a preliminary cell is set to None: it is shown in the table, but nothing here reads it
        cells = [
            None if (label, prompt, "rounds", cols[4 + i]) in prelim else c
            for i, c in enumerate(raw_cells)
        ]
        cm_prelim = (label, prompt, "critical_mass_paper", cols[10]) in prelim
        settings.append(
            {
                "name": name,
                "label": label,
                "prompt": prompt,
                "cells": cells,
                "raw_cells": raw_cells,
                "cm": None if cm_prelim else cm_cell,
                "raw_cm": cm_cell,
                "sonnet": name.startswith(SONNET),
                "all_prelim": all(c is None for c in cells) and cm_prelim,
            }
        )
    n_preliminary_settings = sum(s["all_prelim"] for s in settings)
    settings = [s for s in settings if not s["all_prelim"]]
    head = [s for s in settings if not s["sonnet"]]
    mem = [s for s in head if s["prompt"] == "memory"]
    hist = [s for s in head if s["prompt"] == "history"]

    def converges(
        s,
    ):  # positive claim: every one of the six cells is non-preliminary and has half its games converged
        return all(c is not None and c["conv"] * 2 >= c["games"] for c in s["cells"])

    def converges_2015(
        s,
    ):  # 2015 set only (N = 24, 48, 96): matches paper's 13 of 15 headline convergence
        return all(c is not None and c["conv"] * 2 >= c["games"] for c in s["cells"][:3])

    def fails_to_converge(
        s,
    ):  # negative claim: one non-preliminary cell with fewer than half converged
        return any(c is not None and c["conv"] * 2 < c["games"] for c in s["cells"])

    mem_ok = [s for s in mem if converges(s)]
    mem_2015_ok = [s for s in mem if converges_2015(s)]
    mem_2015_decided = [
        s
        for s in mem
        if all(c is not None for c in s["cells"][:3])
        or any(c is not None and c["conv"] * 2 < c["games"] for c in s["cells"][:3])
    ]
    mem_never = [
        s["name"] for s in mem if all(c is not None and c["conv"] == 0 for c in s["cells"][:3])
    ]
    # 2015 N=24 and N=48 ranges over all settings whose 2015 cells converge (13 of 15, matching the paper)
    r24 = [s["cells"][0]["median"] for s in mem_2015_ok]
    r48 = [s["cells"][1]["median"] for s in mem_2015_ok]
    cm_flip = [s["cm"]["raw"] for s in mem if s["cm"] and s["cm"]["raw"] is not None]

    def in_cm(s: dict) -> bool:
        return (
            bool(s["cm"])
            and s["cm"]["raw"] is not None
            and 0.20 - 1e-9 <= s["cm"]["raw"] <= 0.25 + 1e-9
        )

    in_rounds = lambda c: c is not None and (not c["over"]) and 20 <= c["median"] <= 30  # noqa: E731
    all_three = [
        s["name"] + " with the " + s["prompt"] + " prompt"
        for s in head
        if all(in_rounds(c) for c in s["cells"][:3]) and in_cm(s)
    ]
    rounds_three = [
        s["name"] + " with the " + s["prompt"] + " prompt"
        for s in head
        if all(in_rounds(c) for c in s["cells"][:3])
    ]
    son = [s for s in settings if s["sonnet"]]
    tp_rows = {r[0]: float(r[2]) for r in rows[N_NON_MODEL_ROWS:] if r[2] != "-"}
    tp = float(rows[4][2])  # threshold agent, rows where it predicts
    head_tp = [v for k, v in tp_rows.items() if not k.startswith(SONNET)]
    rule = {r[0]: r for r in rows[:N_NON_MODEL_ROWS]}
    luna_pair = {m["label"] for m in models} >= {"gpt-6-luna", "gpt-6-luna-reason"}
    org = one_round_games()
    # History slower than memory (same model, all six cells non-preliminary, converging under memory)
    mem_by_lab = {s["name"]: s for s in mem}
    hist_by_lab = {s["name"]: s for s in hist}
    slower_n = slower_of = 0
    for nm, ms in mem_by_lab.items():
        if nm in mem_never or nm not in hist_by_lab:
            continue
        hs = hist_by_lab[nm]
        pairs = [
            (mc["median"], hc["median"])
            for mc, hc in zip(ms["cells"], hs["cells"], strict=True)
            if mc is not None and hc is not None
        ]
        if len(pairs) < 6:
            continue
        slower_of += 1
        if sum(h > m for m, h in pairs) >= 5:
            slower_n += 1

    # Critical mass >= 0.30 or never flips under history prompt (using unrounded crossing)
    hist_cm_ge30 = sum(
        bool(s["cm"]) and (s["cm"]["raw"] is None or s["cm"]["raw"] >= 0.30 - 1e-9) for s in hist
    )
    # Memory critical mass within 0.05 slack (0.15 to 0.30, using unrounded crossing)
    mem_cm_loose = sum(
        bool(s["cm"])
        and s["cm"]["raw"] is not None
        and 0.15 - 1e-9 <= s["cm"]["raw"] <= 0.30 + 1e-9
        for s in mem
    )
    # Replay caveats: Haiku fallback counts & Workers AI subset-replayed models
    haiku_fb = {}
    for pr in ("memory", "history"):
        rf = _rcsv(OUT_DIR / "replay_t0" / f"haiku-5.5-{pr}.rows.csv")
        fb_n = sum(1 for r in rf if r["fallback"] in ("1", "True", "true"))
        haiku_fb[pr] = {"rows": fb_n, "total": len(rf), "pct": f"{100 * fb_n / len(rf):.1f}"}
    full_replay_rows = haiku_fb["memory"]["total"]
    workers_subset_models = []
    for m in models:
        if m["provider"] != "Workers AI":
            continue
        for pr in ("memory", "history"):
            fp = OUT_DIR / "replay_t0" / f"{m['label']}-{pr}.rows.csv"
            if fp.exists() and len(_rcsv(fp)) < full_replay_rows:
                workers_subset_models.append(m["name"])
                break
    indiv = _individual_stats(models)
    repro = _reproducibility_dates(models)
    rob = _robustness_summary()
    return {
        "all_games_n24": org["all_games"],
        "all_one_round_games": org["all_one"],
        "workers_games_n24": org["workers_games"],
        "workers_one_round_games": org["workers_one"],
        "perplexity_games_n24": org["pplx_games"],
        "perplexity_one_round_games": org["pplx_one"],
        "set2015_games_n24": org["set2015_games"],
        "set2015_one_round_games": org["set2015_one"],
        "set2018_games_n24": org["set2018_games"],
        "set2018_one_round_games": org["set2018_one"],
        "haiku_replay_fallbacks": haiku_fb,
        "workers_subset_models": workers_subset_models,
        "labels": len(models),
        "models": len(models) - (1 if luna_pair else 0),
        "workers_models": sum(m["provider"] == "Workers AI" for m in models),
        "perplexity_models": sum(m["provider"] != "Workers AI" for m in models)
        - (1 if luna_pair else 0),
        "perplexity_labels": sum(m["provider"] != "Workers AI" for m in models),
        "providers": len({m["provider"] for m in models}),
        "settings_with_data": len(settings),
        "settings_all_preliminary": n_preliminary_settings,
        "preliminary_cells": {
            "rounds": sum(
                r["test"] == "rounds" and r["preliminary"] and bool(r["prompt"])
                for r in table["cell_stats"]
            ),
            "critical_mass_paper": sum(
                r["test"] == "critical_mass_paper" and r["preliminary"] and bool(r["prompt"])
                for r in table["cell_stats"]
            ),
            "critical_mass_2018": sum(
                r["test"] == "critical_mass_2018" and r["preliminary"] and bool(r["prompt"])
                for r in table["cell_stats"]
            ),
        },
        "preliminary_note": (
            "A cell with fewer than 8 finished games is preliminary. It stays in the table and is marked, "
            "but it can neither pass nor fail a setting: a count of settings that converge or sit in a band "
            "needs every cell it names to be non-preliminary, a count of settings that fail to converge needs "
            "one non-preliminary cell that fails, and a setting with no non-preliminary cell is left out."
        ),
        "headline_memory": len(mem),
        "headline_history": len(hist),
        "memory_converge_2015": len(mem_2015_ok),
        "memory_converge_2015_decided": len(mem_2015_decided),
        "memory_converge_everywhere": len(mem_ok),
        "memory_never_converge": mem_never,
        "memory_2015_n24_min": fmt(min(r24)),
        "memory_2015_n24_max": fmt(max(r24)),
        "memory_2015_n48_min": fmt(min(r48)),
        "memory_2015_n48_max": fmt(max(r48)),
        "memory_2015_n24_in_band": sum(in_rounds(s["cells"][0]) for s in mem_2015_ok),
        "memory_cm_min": f"{min(cm_flip):.2f}",
        "memory_cm_max": f"{max(cm_flip):.2f}",
        "memory_cm_in_band": sum(in_cm(s) for s in mem),
        "memory_cm_in_band_loose": mem_cm_loose,
        "memory_cm_flip_count": len(cm_flip),
        "cm_boundary_raw": {
            "llama33_memory": f"{raw_cm[('llama-3.3-70b', 'memory')]:.4f}",
            "haiku_memory": f"{raw_cm[('haiku-5.5', 'memory')]:.4f}",
            "luna_reason_history": f"{raw_cm[('gpt-6-luna-reason', 'history')]:.4f}",
        },
        "history_cm_in_band": sum(in_cm(s) for s in hist),
        "history_cm_no_flip": sum(bool(s["cm"]) and s["cm"]["raw"] is None for s in hist),
        "history_cm_above_band": sum(
            bool(s["cm"]) and (s["cm"]["raw"] is None or s["cm"]["raw"] > 0.25 + 1e-9) for s in hist
        ),
        "history_cm_ge30_or_no_flip": hist_cm_ge30,
        "history_slower_n": slower_n,
        "history_slower_of": slower_of,
        "history_not_converging_somewhere": sum(fails_to_converge(s) for s in hist),
        # settings whose convergence is decided: every cell non-preliminary, or one non-preliminary cell fails
        "memory_converge_decided": sum(converges(s) or fails_to_converge(s) for s in mem),
        "history_converge_decided": sum(converges(s) or fails_to_converge(s) for s in hist),
        "settings_in_band_all_three_sizes": len(rounds_three),
        "settings_in_band_all_four": len(all_three),
        "rounds_three_sizes_names": rounds_three,
        "rounds_three_sizes_cm": [
            f"{'>' if s['cm']['over'] else ''}{s['cm']['value']:.2f}" if s["cm"] else "-"
            for s in head
            if s["name"] + " with the " + s["prompt"] + " prompt" in rounds_three
        ],
        "optimize_2015": [rule["Optimize"][i].split(" ")[0] for i in (4, 5, 6)],
        "threshold_2015": [rule["Threshold (TP)"][i].split(" ")[0] for i in (4, 5, 6)],
        "optimize_cm": rule["Optimize"][10],
        "threshold_cm": rule["Threshold (TP)"][10],
        "tp_next_choice": rule["Threshold (TP)"][2],
        "next_choice_settings": len(head_tp),
        "next_choice_within_002": sum(abs(v - tp) <= 0.02 for v in head_tp),
        "next_choice_best": f"{max(head_tp):.3f}",
        "next_choice_worst": f"{min(head_tp):.3f}",
        "individual": indiv,
        "reproducibility": repro,
        "robustness": rob,
        "sonnet": [
            {
                "prompt": s["prompt"],
                "rounds_2015": [fmt(c["median"]) if c else "-" for c in s["raw_cells"][:3]],
                "rounds_2015_preliminary": [c is None for c in s["cells"][:3]],
                "cm": f"{'>' if s['raw_cm']['over'] else ''}{s['raw_cm']['value']:.2f}"
                if s["raw_cm"]
                else "-",
            }
            for s in son
        ],
        "generated_utc": table["generated_utc"],
    }


def main() -> None:
    claims = compute(json.loads(TABLE.read_text()))
    OUT.write_text(json.dumps(claims, indent=2) + "\n")
    print(json.dumps(claims, indent=2))


if __name__ == "__main__":
    main()
