# ruff: noqa: E501
"""One summary figure: two levels, two memory formats (no model calls).

    uv run python scripts/make_thesis_figure.py        # paper version  -> results/three_experiments/figures/fig8_two_levels.png
    PAGE_FIGS=1 uv run python scripts/make_thesis_figure.py   # web version -> open-models-page/public/figures/fig8_two_levels.png

Every model that has both prompts is one row; the memory prompt (blue circle) and the history prompt (orange
open diamond) sit side by side on it. Left, the individual level: P(writes the most frequent name) at 5, 6 and
7 of 12 slots against the people's share and its 95 percent interval (models with log-probabilities), and next
choice on the rows where the threshold agent predicts, as the difference to that agent with its paired 95
percent interval (every model). Right, the group level: rounds to convergence (2015 seeds, N = 24) against
the people's 20 to 30 rounds, and critical mass (paper design, N = 24) against the people's 20 to 25 percent,
both with the 95 percent bootstrap interval over games from summary_table.json (``cell_stats``).

A preliminary cell (fewer than 8 finished games) is drawn faint, with a dashed interval and a double dagger (‡); it is not
counted anywhere in the text. Colours: the first two slots of the dataviz reference palette (blue, orange;
validated under colour-vision-deficiency simulation); the prompt is also coded by marker, so colour never works
alone. Reads paper/numbers.json (run paper/make_numbers.py first; scripts/refresh_all.sh does).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results/three_experiments"
WEB = os.environ.get("PAGE_FIGS") == "1"
OUT = (ROOT / "open-models-page/public/figures" if WEB else RES / "figures") / "fig8_two_levels.png"
BLUE, ORANGE, INK, MUTED, BAND, GRID = (
    "#257de0",
    "#f47230",
    "#191919",
    "#666666",
    "#d9d9d9",
    "#e8e8e8",
)
SONNET = "sonnet-5-5"
SHORT = [(" (no thinking)", ""), (" (low effort)", ""), (" fp8", ""), (" (no reasoning)", ", no reasoning"),
         (" (low reasoning)", ", low reasoning")]  # fmt: skip
NEVER_ROUNDS, NEVER_CM = 77.5, 0.44  # where a "no convergence" / "no flip" marker sits


def short(name: str) -> str:
    for a, b in SHORT:
        name = name.replace(a, b)
    return name


def load() -> tuple[dict, dict, list[str]]:
    n = json.loads((ROOT / "paper/numbers.json").read_text())
    s = json.loads((RES / "summary_table.json").read_text())
    stats = {(r["agent"], r["prompt"], r["test"]): r for r in s["cell_stats"] if r["prompt"] and r["set"] in ("2015", "old") and r["N"] == 24 and r["test"] in ("rounds", "critical_mass_paper")}  # fmt: skip
    # both prompts with games (DeepSeek V4.1 Flash was not run with the history prompt, owner decision of 3 Dec)
    labels = [
        k.split("/")[0]
        for k in n["cell_order"]
        if k.endswith("/memory") and (k.split("/")[0], "history", "rounds") in stats
    ]
    labels = [lab for lab in dict.fromkeys(labels) if lab != SONNET] + [
        SONNET
    ]  # Sonnet 5.5 last, reported apart
    return n, stats, labels


def style(prompt: str, faint: bool = False) -> dict:
    mem = prompt == "memory"
    return {"color": BLUE if mem else ORANGE, "marker": "o" if mem else "D", "mfc": BLUE if mem else "white",
            "alpha": 0.4 if faint else 1.0}  # fmt: skip


def put(ax, x, y, prompt, lo=None, hi=None, faint=False, marker=None):
    st = style(prompt, faint)
    if lo is not None and hi is not None:
        ax.plot([lo, hi], [y, y], color=st["color"], lw=1.3, alpha=st["alpha"], ls=(0, (2, 1.5)) if faint else "-", solid_capstyle="butt", zorder=2)  # fmt: skip
    ax.plot(x, y, marker=marker or st["marker"], color=st["color"], mfc=st["mfc"] if not marker else st["mfc"], ms=5.6, mew=1.2, alpha=st["alpha"], ls="none", zorder=3)  # fmt: skip


def main() -> None:  # noqa: C901
    n, stats, labels = load()
    cells, hum, rules = n["cells"], n["people"], n["rules"]
    k = 1.15 if WEB else 1.0
    plt.rcParams.update({"font.size": 8.2 * k, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7})  # fmt: skip
    rows = len(labels)
    fig = plt.figure(figsize=(11.2, 7.4) if not WEB else (11.2, 7.9))
    gs = fig.add_gridspec(
        1,
        6,
        width_ratios=[1, 1, 1, 1.25, 1.45, 1.15],
        wspace=0.13,
        left=0.215,
        right=0.985,
        top=0.855 if not WEB else 0.9,
        bottom=0.17,
    )
    axes = [fig.add_subplot(gs[0, i]) for i in range(6)]
    ypos = {lab: i for i, lab in enumerate(labels)}
    for ax in axes:
        ax.set_ylim(rows - 0.3, -1.45)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=2.5, labelsize=7.4 * k)
        ax.axhspan(
            rows - 1.5, rows - 0.3, color="#f3f3f3", zorder=0
        )  # Sonnet 5.5 row, reported apart
    for ax in axes[1:]:
        ax.set_yticklabels([])
    axes[0].set_yticks(range(rows))
    axes[0].set_yticklabels(
        [short(cells[f"{lab}/memory"]["name"]) + ("*" if lab == SONNET else "") for lab in labels],
        fontsize=7.8 * k,
    )
    off = {"memory": -0.17, "history": 0.17}

    # individual level: P(top name) at 5, 6, 7 slots
    for j, slots in enumerate((5, 6, 7)):
        ax = axes[j]
        ax.set_xlim(-0.04, 1.04)
        ax.set_xticks([0.2, 0.6, 1.0])
        ax.axvspan(hum[f"p_top{slots}_lo"], hum[f"p_top{slots}_hi"], color=BAND, zorder=1)
        ax.axvline(hum[f"p_top{slots}"], color=INK, lw=1.4, zorder=1.5)
        ax.axvline(slots / 12, color=MUTED, lw=1.1, ls=":", zorder=1.5)
        ax.set_title(f"{slots} of 12 slots", fontsize=8.2 * k, pad=3)
        for lab in labels:
            for prompt in ("memory", "history"):
                c = cells[f"{lab}/{prompt}"]
                if c["p_top"] is not None:
                    put(ax, c["p_top"][j], ypos[lab] + off[prompt], prompt)
    axes[0].set_xlabel("P(most frequent name)", fontsize=7.8 * k, loc="left")
    # no log-probabilities: say so once per row, in the middle panel
    for lab in labels:
        bg = "#f3f3f3" if lab == SONNET else "white"
        if cells[f"{lab}/memory"]["p_top"] is None:
            axes[1].text(0.5, ypos[lab], "no log-probabilities", ha="center", va="center", fontsize=6.6 * k,
                         color=MUTED, style="italic", bbox={"facecolor": bg, "edgecolor": "none", "pad": 1.2, "alpha": 0.92}, zorder=4)  # fmt: skip
        if cells[f"{lab}/memory"]["next_tp"] is None and cells[f"{lab}/history"]["next_tp"] is None:
            axes[3].text(-0.22, ypos[lab], "no T = 0 replay", ha="center", va="center", fontsize=6.6 * k,
                         color=MUTED, style="italic", bbox={"facecolor": bg, "edgecolor": "none", "pad": 1.2, "alpha": 0.92}, zorder=4)  # fmt: skip

    # individual level: next choice, model minus threshold agent
    ax = axes[3]
    ax.set_xlim(-0.48, 0.075)
    ax.set_xticks([-0.4, -0.2, 0.0])
    ax.set_xticklabels(["-40", "-20", "0"])
    ax.axvline(0, color=MUTED, lw=1.1, ls=":", zorder=1.5)
    ax.set_title("Next choice", fontsize=8.2 * k, pad=3)
    ax.set_xlabel("minus threshold agent, points", fontsize=7.8 * k)
    for lab in labels:
        for prompt in ("memory", "history"):
            c = cells[f"{lab}/{prompt}"]
            if c["next_tp"] is not None:
                put(
                    ax,
                    c["next_tp_diff"],
                    ypos[lab] + off[prompt],
                    prompt,
                    c["next_tp_diff_lo"],
                    c["next_tp_diff_hi"],
                )

    # group level: rounds to convergence, 2015 seeds, N = 24
    ax = axes[4]
    ax.set_xlim(8, 81)
    ax.set_xticks([20, 40, 60, NEVER_ROUNDS])
    ax.set_xticklabels(["20", "40", "60", "none"])
    ax.axvspan(hum["band_rounds_lo"], hum["band_rounds_hi"], color=BAND, zorder=1)
    ax.axvline(
        rules["optimize"]["rounds_2015_24"]["median"], color=MUTED, lw=1.1, ls=":", zorder=1.5
    )
    ax.set_title("Rounds to converge", fontsize=8.2 * k, pad=3)
    ax.set_xlabel("2015 seeds, N = 24", fontsize=7.8 * k)
    for lab in labels:
        for prompt in ("memory", "history"):
            r = stats[(lab, prompt, "rounds")]
            never = n["cells"][f"{lab}/{prompt}"]["rounds_2015_24"]["never"]
            y = ypos[lab] + off[prompt]
            if never:
                put(ax, NEVER_ROUNDS, y, prompt, faint=r["preliminary"], marker=">")
            else:
                put(ax, r["estimate"], y, prompt, r["lo"], r["hi"], faint=r["preliminary"])
            if r["preliminary"]:
                ax.text(
                    (NEVER_ROUNDS if never else r["hi"]) + 1.2,
                    y,
                    "‡",
                    fontsize=7.5 * k,
                    va="center",
                    color=MUTED,
                )

    # group level: critical mass, paper design
    ax = axes[5]
    ax.set_xlim(0.09, 0.47)
    ax.set_xticks([0.1, 0.2, 0.3, NEVER_CM])
    ax.set_xticklabels(["10", "20", "30", "none"])
    ax.axvspan(hum["band_cm_lo"], hum["band_cm_hi"], color=BAND, zorder=1)
    ax.axvline(rules["optimize"]["cm_paper"], color=MUTED, lw=1.1, ls=":", zorder=1.5)
    ax.set_title("Critical mass", fontsize=8.2 * k, pad=3)
    ax.set_xlabel("percent, N = 24", fontsize=7.8 * k)
    for lab in labels:
        for prompt in ("memory", "history"):
            r = stats[(lab, prompt, "critical_mass_paper")]
            y = ypos[lab] + off[prompt]
            if r["estimate"] is None:
                put(ax, NEVER_CM, y, prompt, faint=r["preliminary"], marker=">")
                hi_x = NEVER_CM
            else:
                put(ax, r["estimate"], y, prompt, r["lo"], r["hi"], faint=r["preliminary"])
                hi_x = r["hi"] if r["hi"] is not None else r["estimate"]
            if r["preliminary"]:
                ax.text(hi_x + 0.006, y, "‡", fontsize=7.5 * k, va="center", color=MUTED)

    # direct labels on the top panels (the top margin is reserved for them, with white halo so band lines don't cut text)
    hi_y, lo_y = -1.12, -0.58
    halo = {"facecolor": "white", "edgecolor": "none", "pad": 0.6, "alpha": 0.85}
    axes[0].text(
        hum["p_top5"] + 0.07,
        hi_y,
        "people",
        ha="left",
        va="center",
        fontsize=6.5 * k,
        color=INK,
        bbox=halo,
        zorder=5,
    )
    axes[0].text(
        5 / 12 - 0.03,
        lo_y,
        "threshold",
        ha="right",
        va="center",
        fontsize=5.8 * k,
        color=MUTED,
        bbox=halo,
        zorder=5,
    )
    axes[3].text(
        -0.015,
        lo_y,
        "threshold agent",
        ha="right",
        va="center",
        fontsize=6.5 * k,
        color=MUTED,
        bbox=halo,
        zorder=5,
    )
    axes[4].text(
        hum["band_rounds_hi"] + 2.5,
        hi_y,
        "people",
        ha="left",
        va="center",
        fontsize=6.5 * k,
        color=INK,
        bbox=halo,
        zorder=5,
    )
    axes[4].text(
        rules["optimize"]["rounds_2015_24"]["median"] + 1.8,
        lo_y,
        "optimize",
        ha="left",
        va="center",
        fontsize=6.5 * k,
        color=MUTED,
        bbox=halo,
        zorder=5,
    )
    axes[5].text(
        hum["band_cm_lo"] - 0.006,
        hi_y,
        "people",
        ha="left",
        va="center",
        fontsize=6.5 * k,
        color=INK,
        bbox=halo,
        zorder=5,
    )
    axes[5].text(
        rules["optimize"]["cm_paper"] + 0.014,
        lo_y,
        "optimize",
        ha="left",
        va="center",
        fontsize=6.5 * k,
        color=MUTED,
        bbox=halo,
        zorder=5,
    )

    # level headers
    fig.text(
        0.45,
        0.905 if not WEB else 0.955,
        "Individual level: one choice",
        ha="center",
        fontsize=9.6 * k,
        fontweight="bold",
        color=INK,
    )
    fig.text(
        0.845,
        0.905 if not WEB else 0.955,
        "Group level: 24 players",
        ha="center",
        fontsize=9.6 * k,
        fontweight="bold",
        color=INK,
    )
    if not WEB:
        fig.suptitle(
            "Two levels, two memory formats",
            x=0.215,
            ha="left",
            y=0.995,
            fontsize=11.5,
            fontweight="bold",
            color=INK,
        )

    # legend and notes
    handles = [
        plt.Line2D(
            [],
            [],
            marker="o",
            color=BLUE,
            ls="none",
            ms=6,
            label="Memory prompt: the 12 remembered names",
        ),
        plt.Line2D(
            [],
            [],
            marker="D",
            color=ORANGE,
            mfc="white",
            mew=1.2,
            ls="none",
            ms=6,
            label="History prompt: own past rounds",
        ),
        plt.Line2D(
            [], [], marker=">", color=MUTED, ls="none", ms=6, label="No convergence or no flip"
        ),
        plt.Line2D(
            [],
            [],
            marker="o",
            color=MUTED,
            alpha=0.4,
            ls="none",
            ms=6,
            label="‡ preliminary, under 8 games",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.215, 0.055),
        ncol=2,
        frameon=False,
        fontsize=7.6 * k,
        columnspacing=1.6,
        handletextpad=0.4,
    )
    fig.text(0.215, 0.012, "Grey bands: people (95 percent interval at 5 to 7 slots; the authors' 20 to 30 rounds and 20 to 25 percent). Dotted: threshold agent, and the optimizing agent for the group level. "
             "Bars: 95 percent intervals (bootstrap over games). * Reported apart, never a headline claim: falls back to the newest remembered name on some decisions.",
             fontsize=6.4 * k, color=MUTED, wrap=True, va="bottom")  # fmt: skip
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=220 if not WEB else 260)
    print("done fig8", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
