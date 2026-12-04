"""Figures of the three-experiments note, from the csv files in results/three_experiments/.

fig1_agreement.png    item 2: agreement on the rows where a rule agent is deterministic
fig2_name_probs.png   item 2: probability of the name that fills 5, 6 or 7 of 12 slots
fig3_convergence.png  item 4: rounds to convergence by network size
fig4_critical_mass.png item 5: share of games that flip against the committed fraction

Colours follow the validated categorical order of the dataviz palette (blue, orange, aqua for the
three rule agents; violet, magenta, green, red for the four models); identity is also carried by
direct labels, and the prompt by line style and marker fill.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/three_experiments"
FIG = OUT / "figures"
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
RULE_COL = {
    "Threshold": "#2a78d6",
    "Imitating": "#eb6834",
    "Optimizing (random ties)": "#1baf7a",
    "Optimizing (newest-name ties)": "#1baf7a",
    "Luce": "#9a9992",
}
MODEL_COL = {
    "Gemma 4 26B A4B": "#6250d6",
    "Llama 3.3 70B fp8": "#e87ba4",
    "Qwen2.5 Coder 32B": "#008300",
    "Llama 4 Scout 17B": "#e34948",
}
# model label used in the seeded runs -> pretty name
LABEL_TO_PRETTY = {
    "gemma-4-26b-a4b": "Gemma 4 26B A4B",
    "llama-3.3-70b": "Llama 3.3 70B fp8",
    "qwen2.5-coder-32b": "Qwen2.5 Coder 32B",
    "llama-4-scout": "Llama 4 Scout 17B",
}
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED,
        "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
        "text.color": INK, "axes.facecolor": SURFACE, "figure.facecolor": SURFACE,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    }
)  # fmt: skip


def nice(agent: str, typ: str) -> str:
    return (
        agent.replace(" (random ties)", "") if typ == "rule" else LABEL_TO_PRETTY.get(agent, agent)
    )


def read(name: str) -> list[dict]:
    p = OUT / name
    if not p.exists():
        return []
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def f(x: str) -> float:
    return float(x) if x not in ("", None) else float("nan")


def fig_agreement() -> None:
    rows = [r for r in read("item2_agreement.csv") if r["set"] == "all"]
    if not rows:
        return
    subsets = [("threshold", "Threshold agent is deterministic"),
               ("imitate", "Imitating agent is deterministic"),
               ("optimize", "Optimizing agent is deterministic")]  # fmt: skip
    combos = []
    for r in rows:
        key = (r["model"], r["prompt"])
        if key not in combos:
            combos.append(key)
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9), sharey=True)
    for ax, (sub, title) in zip(axes, subsets, strict=True):
        sel = {(r["model"], r["prompt"]): r for r in rows if r["subset"] == sub}
        for y, key in enumerate(combos):
            r = sel.get(key)
            if r is None:
                continue
            col = MODEL_COL[key[0]]
            for fld, mk, fill, dy in (("llm_t0", "o", True, -0.12), ("llm_t1", "o", False, 0.12)):
                if r.get(fld, "") == "":
                    continue
                x, lo, hi = (100 * f(r[fld + s]) for s in ("", "_lo", "_hi"))
                ax.plot([lo, hi], [y + dy] * 2, color=col, lw=1.2)
                ax.plot(
                    x, y + dy, marker=mk, ms=6, color=col, mfc=col if fill else SURFACE, mew=1.4
                )
        rule = [r for r in rows if r["subset"] == sub]
        if rule:
            ax.axvline(100 * f(rule[0]["rule"]), color=INK, lw=1.2, ls=(0, (4, 3)))
            ax.text(100 * f(rule[0]["rule"]), len(combos) - 0.35, " rule agent", fontsize=8,
                    color=INK, va="bottom", ha="left")  # fmt: skip
        ax.set_title(title, fontsize=9, loc="left", color=INK)
        ax.set_xlabel("agreement with the person, % (rounds 13+)")
    axes[0].set_yticks(range(len(combos)))
    axes[0].set_yticklabels([f"{m}, {p}" for m, p in combos], fontsize=8)
    axes[0].invert_yaxis()
    axes[0].plot([], [], "o", color=MUTED, label="temperature 0")
    axes[0].plot([], [], "o", color=MUTED, mfc=SURFACE, mew=1.4, label="temperature 1 (3 seeds)")
    axes[0].legend(loc="lower left", fontsize=8, frameon=False)
    fig.suptitle("Agreement with recorded human choices, same rows for model and rule", x=0.01,
                 ha="left", fontsize=10.5)  # fmt: skip
    fig.tight_layout()
    fig.savefig(FIG / "fig1_agreement.png", dpi=170)
    plt.close(fig)


def fig_probs() -> None:
    rows = [r for r in read("item2_name_probs.csv") if r["top_slots"] in ("5", "6", "7")]
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), sharey=True)
    for ax, prompt in zip(axes, ("memory", "history"), strict=True):
        ks = [5, 6, 7]
        sel = [r for r in rows if r["prompt"] == prompt]
        for model, col in MODEL_COL.items():
            rs = {int(r["top_slots"]): r for r in sel if r["model"] == model}
            if not all(k in rs for k in ks) or "model_prob_top_name" not in rs[5]:
                continue
            ys = [f(rs[k]["model_prob_top_name"]) for k in ks]
            lo = [f(rs[k]["model_prob_top_name_lo"]) for k in ks]
            hi = [f(rs[k]["model_prob_top_name_hi"]) for k in ks]
            ax.plot(ks, ys, "-o", color=col, lw=1.6, ms=5)
            ax.fill_between(ks, lo, hi, color=col, alpha=0.12, lw=0)
            ax.text(7.05, ys[-1], model, color=col, fontsize=8, va="center")
        first = next((r for r in sel if "human_share_top_name" in r), None)
        if first is not None:
            rs = {int(r["top_slots"]): r for r in sel if r["model"] == first["model"]}
            ax.plot(
                ks, [f(rs[k]["human_share_top_name"]) for k in ks], "-s", color=INK, lw=1.6, ms=5
            )
            ax.text(7.05, f(rs[7]["human_share_top_name"]) - 0.045, "people", color=INK, fontsize=8)
        ax.plot(ks, [k / 12 for k in ks], "--", color=RULE_COL["Threshold"], lw=1.4)
        ax.text(
            7.05, 7 / 12 - 0.02, "threshold agent (k/12)", color=RULE_COL["Threshold"], fontsize=8
        )
        ax.axhline(1.0, color=RULE_COL["Optimizing (random ties)"], lw=1.4, ls="--")
        ax.text(5, 1.015, "optimizing agent (always the top name)", fontsize=8,
                color=RULE_COL["Optimizing (random ties)"])  # fmt: skip
        ax.set_xticks(ks)
        ax.set_xlim(4.8, 8.6)
        ax.set_ylim(0, 1.1)
        ax.set_xlabel("slots held by the top name (of 12)")
        ax.set_title(f"{prompt} prompt", loc="left", fontsize=9)
    axes[0].set_ylabel("probability of writing the top name")
    fig.tight_layout()
    fig.savefig(FIG / "fig2_name_probs.png", dpi=170)
    plt.close(fig)


def fig_convergence() -> None:
    rows = read("item4_convergence.csv")
    if not rows:
        return
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), sharey=True, sharex=True)
    for i, src in enumerate(("2015", "2018")):
        for j, prompt in enumerate(("memory", "history")):
            ax = axes[i][j]
            ax.axhspan(20, 30, color=INK, alpha=0.07, lw=0)
            ax.text(20.5, 31, "people: 20 to 30 (shaded)", fontsize=7.5, color=MUTED)
            for r in rows:
                if r["set"] != src or (r["type"] == "llm" and r["prompt"] != prompt):
                    continue
            series: dict[tuple, list] = {}
            for r in rows:
                if r["set"] != src or (r["type"] == "llm" and r["prompt"] != prompt):
                    continue
                if r["type"] == "llm" and r["temperature"] not in ("1", "1.0"):
                    continue
                if r["agent"] in ("Optimizing (newest-name ties)", "Luce"):
                    continue
                series.setdefault((r["type"], r["agent"]), []).append(r)
            for (typ, agent), rs in series.items():
                rs.sort(key=lambda r: int(r["N"]))
                col = RULE_COL.get(agent) or MODEL_COL.get(LABEL_TO_PRETTY.get(agent, agent), MUTED)
                xs = [int(r["N"]) for r in rs]
                ys = [f(r["median_total_round"]) for r in rs]
                lw = 1.2 if typ == "rule" else 1.6
                ax.plot(xs, ys, "-", color=col, lw=lw, zorder=3)
                for r, x, y in zip(rs, xs, ys, strict=True):
                    full = f(r["converged_share"]) >= 0.5
                    ax.plot([x] * 2, [f(r["median_lo"]), f(r["median_hi"])], color=col, lw=1)
                    ax.plot(x, y, "o" if typ == "llm" else "s", color=col, ms=5.5,
                            mfc=col if full else SURFACE, mew=1.4, zorder=4)  # fmt: skip
                ax.text(xs[-1] + 2, ys[-1], nice(agent, typ), fontsize=7.5, color=col, va="center")
            ax.set_xscale("log", base=2)
            ax.set_xticks([24, 48, 96])
            ax.set_xticklabels(["24", "48", "96"])
            ax.set_xlim(20, 190)
            ax.set_ylim(5, 80)
            ax.set_title(f"{src} games as seeds, {prompt} prompt (models)", loc="left", fontsize=9)
            if i == 1:
                ax.set_xlabel("players")
            if j == 0:
                ax.set_ylabel(
                    "median round of convergence\n(12 seed rounds included; 76 = not by 75)"
                )
    fig.tight_layout()
    fig.savefig(FIG / "fig3_convergence.png", dpi=170)
    plt.close(fig)


def fig_critical_mass() -> None:
    rows = [r for r in read("item5_critmass.csv") if r["set"] == "2018" and r["learners"] == "18"]
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    for ax, prompt in zip(axes, ("memory", "history"), strict=True):
        ax.axvspan(0.20, 0.25, color=INK, alpha=0.07, lw=0)
        ax.text(0.205, 1.03, "people: about 25%", fontsize=7.5, color=MUTED)
        series: dict[tuple, list] = {}
        for r in rows:
            if r["type"] == "llm" and (
                r["prompt"] != prompt or r["temperature"] not in ("1", "1.0")
            ):
                continue
            if r["agent"] in ("Optimizing (newest-name ties)", "Luce"):
                continue
            series.setdefault((r["type"], r["agent"]), []).append(r)
        for (typ, agent), rs in series.items():
            rs.sort(key=lambda r: f(r["fraction"]))
            col = RULE_COL.get(agent) or MODEL_COL.get(LABEL_TO_PRETTY.get(agent, agent), MUTED)
            xs = [f(r["fraction"]) for r in rs]
            ys = [f(r["p_flip"]) for r in rs]
            ax.plot(
                xs,
                ys,
                "-" if typ == "rule" else "-o",
                color=col,
                lw=1.2 if typ == "rule" else 1.6,
                ms=4,
            )
            ax.fill_between(xs, [f(r["p_lo"]) for r in rs], [f(r["p_hi"]) for r in rs], color=col,
                            alpha=0.1, lw=0)  # fmt: skip
            ax.text(xs[-1] + 0.005, ys[-1], nice(agent, typ), fontsize=7.5, color=col, va="center")
        ax.set_xlim(0, 0.52)
        ax.set_ylim(-0.03, 1.08)
        ax.set_xlabel("committed players, share of all players (18 learners + k)")
        ax.set_title(f"{prompt} prompt (models), 2018 seeds", loc="left", fontsize=9)
    axes[0].set_ylabel("share of games in which the learners flip")
    fig.tight_layout()
    fig.savefig(FIG / "fig4_critical_mass.png", dpi=170)
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    for fn in (fig_agreement, fig_probs, fig_convergence, fig_critical_mass):
        fn()
        print("done", fn.__name__)


if __name__ == "__main__":
    main()
