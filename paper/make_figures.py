# ruff: noqa: E501
"""Figures of the paper: copies of the three figures in Yang's layout, plus one new figure.

    uv run python paper/make_figures.py

Copies (from results/three_experiments/figures/, kept byte for byte):
  fig5_gemma-4-26b-a4b.png  -> figures/fig1_next_choice_gemma.png   (his Fig. 3 layout, one model)
  fig6_convergence.png      -> figures/fig3_convergence.png         (his Fig. 4A layout)
                               figures/fig3_convergence_seeded.png  (the same, left panel cropped: the unseeded
                               rule-agent panel; what the paper prints, so model labels fit a landscape page)
  fig7_critical_mass.png    -> figures/fig4_critical_mass.png       (his Fig. 4B layout)
New, drawn here from paper/numbers.json:
  figures/fig2_individual_choice.png   P(top name) at 5, 6, 7 of 12 slots; next choice on the rows
                                       where the threshold agent predicts.
Colours: the first two categorical slots of the dataviz reference palette (blue, orange; validated,
ΔE 26.6 under protan simulation); the prompt is also coded by marker (filled circle, open diamond).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
SRC = ROOT / "results/three_experiments/figures"
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"

COPIES = {
    "fig5_gemma-4-26b-a4b.png": "fig1_next_choice_gemma.png",
    "fig6_convergence.png": "fig3_convergence.png",
    "fig7_critical_mass.png": "fig4_critical_mass.png",
    "fig8_two_levels.png": "fig5_two_levels.png",  # scripts/make_thesis_figure.py
}


def main() -> None:
    n = json.loads((PAPER / "numbers.json").read_text())
    for a, b in COPIES.items():
        shutil.copyfile(SRC / a, PAPER / "figures" / b)
    img = mpimg.imread(PAPER / "figures" / "fig3_convergence.png").copy()
    cropped = img[:, 728:]  # drop panel A1 (x < 728 px)
    # Panel A1's title spills into x=728..770 at the top (y < 100); blank that strip cleanly.
    cropped[:100, :100] = 1.0
    mpimg.imsave(PAPER / "figures" / "fig3_convergence_seeded.png", cropped)
    cells, rules, hum = n["cells"], n["rules"], n["people"]
    subset = set(n["design"]["replay_subset_models"])
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
                         "axes.spines.right": False})  # fmt: skip
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.2, 3.9), gridspec_kw={"width_ratios": [1, 1.25]}
    )

    # (a) P(top name) at 5, 6, 7 slots
    xs = [5, 6, 7]
    for _key, c in sorted(cells.items()):
        if c["p_top"] is None:
            continue
        mem = c["prompt"] == "memory"
        ax1.plot(xs, c["p_top"], "-", color=BLUE if mem else ORANGE, lw=0.9, alpha=0.8,
                 marker="o" if mem else "D", ms=3.6, mfc=BLUE if mem else "white", mew=0.9)  # fmt: skip
    ax1.plot(
        xs, [hum["p_top5"], hum["p_top6"], hum["p_top7"]], "-", color=INK, lw=2.4, label="People"
    )
    ax1.plot(xs, rules["optimize"]["p_top"], "--", color=MUTED, lw=1.4, label="Optimize (always)")
    ax1.plot(xs, rules["threshold"]["p_top"], ":", color=MUTED, lw=1.6, label="Threshold (k/12)")
    n_mem = sum(1 for c in cells.values() if c["p_top"] is not None and c["prompt"] == "memory")
    n_his = sum(1 for c in cells.values() if c["p_top"] is not None and c["prompt"] == "history")
    ax1.plot([], [], "o-", color=BLUE, lw=0.9, ms=3.6, label=f"Memory prompt ({n_mem} models)")
    ax1.plot(
        [],
        [],
        "D-",
        color=ORANGE,
        lw=0.9,
        ms=3.6,
        mfc="white",
        label=f"History prompt ({n_his} models)",
    )
    ax1.set_xticks(xs)
    ax1.set_xlabel("Slots of 12 held by the most frequent name")
    ax1.set_ylabel("P(writes the most frequent name)")
    ax1.set_ylim(0, 1.04)
    ax1.set_title("(a) Individual choice at 5 to 7 slots", loc="left", fontsize=8.5)
    ax1.legend(frameon=False, fontsize=6.6, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    ax1.grid(axis="y", color="#e6e6e6", lw=0.6)

    # (b) next choice on the rows where the threshold agent predicts
    rows = []
    for lab in dict.fromkeys(c["label"] for c in cells.values()):
        m, h = cells.get(f"{lab}/memory"), cells.get(f"{lab}/history")
        vals = [x["next_tp"] for x in (m, h) if x and x["next_tp"] is not None]
        if vals:
            rows.append((max(vals), lab, m, h))
    rows.sort()
    for i, (_, _lab, m, h) in enumerate(rows):
        for c, col, mk, mf in ((m, BLUE, "o", BLUE), (h, ORANGE, "D", "white")):
            if c and c["next_tp"] is not None:
                ax2.plot(c["next_tp"], i, marker=mk, color=col, mfc=mf, ms=4.6, mew=1.0, ls="none")
    ax2.axvline(rules["threshold"]["next_tp"], color=MUTED, lw=1.2, ls=":")
    ax2.text(
        rules["threshold"]["next_tp"] - 0.004,
        len(rows) - 0.4,
        "Threshold agent",
        fontsize=6.6,
        color=MUTED,
        va="bottom",
        ha="right",
    )
    ax2.set_yticks(range(len(rows)))
    names = {
        lab: (m or h)["name"].replace(" (no thinking)", "").replace(" (low effort)", "")
        for _, lab, m, h in rows
    }
    ax2.set_yticklabels(
        [
            names[lab] + ("*" if lab == "sonnet-5-5" else "") + ("†" if lab in subset else "")
            for _, lab, _, _ in rows
        ],
        fontsize=6.6,
    )
    ax2.set_xlabel("Accuracy, rounds 13+, rows where TP predicts")
    ax2.set_xlim(0.5, 0.94)
    ax2.set_title("(b) Next choice, rows where TP predicts", loc="left", fontsize=8.5)
    ax2.grid(axis="x", color="#e6e6e6", lw=0.6)
    fig.tight_layout()
    fig.savefig(PAPER / "figures" / "fig2_individual_choice.png", dpi=300)
    print("figures written")


if __name__ == "__main__":
    main()
