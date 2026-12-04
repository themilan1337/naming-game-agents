# ruff: noqa: E501
"""Fig. 3 and Fig. 4 of Guilbeault, Caplan and Yang (PNAS 2026) redrawn with the language models.

Yang (26 Nov 2026): reproduce Fig. 3 (next-round prediction) and Fig. 4 (A: rounds to convergence,
B: critical mass) for the agents. The layout, colours and markers of the rule agents follow the
authors' released figures (``paperfigs/SC_fig2_twostage_rbyr.png`` and ``SC_fig3_flipping.png`` of
https://github.com/scaplan/name-game): Optimize red circle, Imitate green triangle, Luce grey
square, Threshold blue diamond; green bands mark the human range (20 to 30 rounds; 20 to 25%).

fig5_<model>.png   Fig. 3 for one model: (A) accuracy by memory size, (B) the Luce check in rounds
                   2 to 12 for names outside the top three, (C) accuracy by round, M = 12.
fig6_convergence.png   Fig. 4A: mean round of first convergence by network size (A1 paper protocol,
                       A2 and A3 seeded with the 2015 and 2018 human games).
fig7_critical_mass.png Fig. 4B: share of learners that adopt the committed players' name.
Data behind every panel: results/three_experiments/fig*_data.csv.
Models are scored at temperature 0 on all recorded choices; the rule agents on the rows where they
make a deterministic prediction (Luce: expected accuracy), as in the paper.
"""

from __future__ import annotations

import csv
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from namegame import empirical as emp  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/three_experiments"
# PAGE_FIGS=1 draws the web variant for the open-models page into its public/figures folder: no in-image
# titles (the captions carry them), text scaled up so it reads at the 1072 px column, narrower canvases.
# It writes no csv and leaves results/three_experiments/figures (which the paper copies) untouched.
WEB = os.environ.get("PAGE_FIGS") == "1"
FIG = ROOT / "open-models-page/public/figures" if WEB else OUT / "figures"
TEXT_SCALE = 1.3
T0 = OUT / "replay_t0"
DATA = ROOT / "data/cache/ref/NameGame-2015-2018-all.tsv"
RULES = ("optimize", "imitate", "luce", "threshold")
RULE_LABEL = {
    "optimize": "Optimize",
    "imitate": "Imitate",
    "luce": "Luce",
    "threshold": "Threshold (TP)",
}
# Okabe-Ito colours (safe for colour-blind readers) in the hues of the authors' red, green, grey and
# blue; the marker shapes of the authors' figure are kept, so a rule never rests on colour alone.
RULE_COL = {"optimize": "#D55E00", "imitate": "#009E73", "luce": "#999999", "threshold": "#0072B2"}
RULE_MK = {"optimize": "o", "imitate": "^", "luce": "s", "threshold": "D"}
MODELS = [
    ("gemma-4-26b-a4b", "Gemma 4 26B A4B", "#6250d6"),
    ("llama-3.3-70b", "Llama 3.3 70B fp8", "#e87ba4"),
    ("qwen2.5-coder-32b", "Qwen2.5 Coder 32B", "#b8860b"),
    ("llama-4-scout", "Llama 4 Scout 17B", "#0b0b0b"),
    # added 27 Nov (Workers AI extension)
    ("deepseek-v4.1-flash", "DeepSeek V4.1 Flash (no thinking)", "#d2691e"),
    ("qwen3.8-27b", "Qwen3.8 27B (no thinking)", "#2e8b57"),
    ("glm-5.3", "GLM 5.3 (low effort)", "#1e90ff"),
    ("inkling-2-small", "Inkling 2 Small (low effort)", "#8b008b"),
    ("gpt-oss-120b", "gpt-oss 120B (low effort)", "#708090"),
    ("glm-4.7-flash", "GLM 4.7 Flash (no thinking)", "#a0522d"),
    ("mistral-small-3.1-24b", "Mistral Small 3.1 24B", "#ff8c00"),
    ("llama-3.1-8b-fp8", "Llama 3.1 8B fp8", "#20b2aa"),
    # added 1 Dec (Perplexity API; scripts/pplx_plan.sh), no log-probabilities
    ("haiku-5.5", "Claude Haiku 5.5 (no thinking)", "#c0392b"),
    ("glm-5.3-flash", "GLM 5.3 Flash (no thinking)", "#6b4423"),
    ("gpt-6-luna", "GPT-6 Luna (no reasoning)", "#117a65"),
    ("gpt-6-luna-reason", "GPT-6 Luna (low reasoning)", "#58d68d"),
    ("sonnet-5-5", "Claude Sonnet 5.5 (no thinking)", "#e67e22"),
    ("gemini-3.5-flash-lite", "Gemini 3.5 Flash Lite", "#2874a6"),
]
# One colour per provider stack (rows and panels name the model): black for Workers AI, reddish purple
# for the Perplexity API; memory prompt filled markers and solid lines, history prompt open and dashed.
WAI_COL, PPLX_COL = "#000000", "#CC79A7"
PPLX = {"haiku-5.5", "glm-5.3-flash", "gpt-6-luna", "gpt-6-luna-reason", "sonnet-5-5",
        "gemini-3.5-flash-lite"}  # fmt: skip
MODELS = [(a, b, PPLX_COL if a in PPLX else WAI_COL) for a, b, _ in MODELS]
INK, MUTED = "#0b0b0b", "#52514e"
GREEN = "#cdeacc"
M_VALUES = (8, 10, 12, 14, 16, 18, 20)
plt.rcParams.update(
    {
        "font.size": 9, "axes.edgecolor": INK, "axes.labelcolor": INK, "axes.grid": False,
        "axes.spines.top": True, "axes.spines.right": True, "figure.facecolor": "white",
    }
)  # fmt: skip


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def web_text(fig) -> None:
    """Web variant: scale every text of the figure (ticks, labels, legends) before the layout is fitted."""
    if not WEB:
        return
    legends = []
    for ax in fig.axes:
        leg = ax.get_legend()
        if (
            leg is not None
        ):  # a legend box is laid out when built, so it is rebuilt at the larger size
            h, lab = ax.get_legend_handles_labels()
            legends.append((ax, leg, h, lab))
    for t in fig.findobj(matplotlib.text.Text):
        t.set_fontsize(t.get_fontsize() * TEXT_SCALE)
    for ax, leg, h, lab in legends:
        kw = {"bbox_to_anchor": tuple(leg.get_bbox_to_anchor().transformed(ax.transAxes.inverted()).bounds),
              "bbox_transform": ax.transAxes, "loc": leg._loc, "ncol": leg._ncols,
              "frameon": leg.get_frame_on(), "fontsize": leg.get_texts()[0].get_fontsize()}  # fmt: skip
        if leg.get_frame_on():
            kw["edgecolor"] = INK
        leg.remove()
        ax.legend(h, lab, **kw)


def write_csv(name: str, rows: list[dict]) -> None:
    if WEB or not rows:
        return
    fields: list[str] = []
    for r in rows:
        for c in r:
            if c not in fields:
                fields.append(c)
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


# ----------------------------------------------------------------------------------------------
# Fig. 3
# ----------------------------------------------------------------------------------------------
def rule_accuracy_all_rounds(experiments, m: int) -> dict[str, float]:
    """Panel A for the rule agents: accuracy over every round, on the rows where the agent is
    deterministic (Luce: expected accuracy over all rows)."""
    obs = emp.replay(experiments, m, ("threshold", "imitate", "optimize_recent_tie", "luce"))
    out = {}
    for kind in ("threshold", "imitate"):
        h, n = emp.accuracy(obs, kind, 0)
        out[kind] = h / n
    h, n = emp.accuracy(obs, "optimize_recent_tie", 0)
    out["optimize"] = h / n
    out["luce"] = emp.expected_accuracy(obs, "luce", 0)[0]
    return out


def rule_accuracy_by_round(obs, kind: str, rounds) -> list[float]:
    key = "optimize_recent_tie" if kind == "optimize" else kind
    out = []
    for r in rounds:
        sel = [o for o in obs if o.round == r]
        if kind == "luce":
            out.append(float(np.mean([o.p_observed["luce"] for o in sel])) if sel else math.nan)
        else:
            det = [o for o in sel if o.predicted[key] is not None]
            out.append(sum(o.predicted[key] == o.name for o in det) / len(det) if det else math.nan)
    return out


def read_rows(label: str, mode: str, suffix: str = "") -> list[dict]:
    return read_csv(T0 / f"{label}-{mode}{suffix}.rows.csv")


def llm_hit_by_round(rows, rounds, only_tp: bool = False) -> list[float]:
    out = []
    for r in rounds:
        sel = [x for x in rows if int(x["round"]) == r and (not only_tp or x["threshold_pred"])]
        out.append(float(np.mean([int(x["llm_hit"]) for x in sel])) if sel else math.nan)
    return out


def top3_other(memory: tuple[str, ...]) -> tuple[float, list[str]]:
    c = Counter(memory).most_common()  # ties: the name that entered memory last comes first
    top3 = [n for n, _ in c[:3]]
    other_slots = sum(k for n, k in c[3:])
    return other_slots / len(memory), top3


def panel_b_points(obs, rows_by_model) -> list[dict]:
    """Luce check: per round 2 to 12, the share of memory slots held by names outside the top three
    ("Memory slots") and the share of choices that are outside the top three ("Name said"): for
    people the observed share, for a model the probability mass outside the top three."""
    out = []
    for r in range(2, 13):
        sel = [i for i, o in enumerate(obs) if o.round == r and o.memory]
        mem = [top3_other(obs[i].memory)[0] for i in sel]
        people = [float(obs[i].name not in top3_other(obs[i].memory)[1]) for i in sel]
        out.append(
            {
                "agent": "people",
                "round": r,
                "memory_slots": np.mean(mem),
                "name_said": np.mean(people),
            }
        )
        for key, rows in rows_by_model.items():
            vals = []
            for i in sel:
                raw = rows[i].get("probs")
                if not raw:
                    continue
                p = json.loads(raw)
                if not p:
                    continue
                top3 = top3_other(obs[i].memory)[1]
                vals.append(1.0 - sum(p.get(n, 0.0) for n in top3))
            if vals:
                out.append({"agent": key, "round": r, "memory_slots": np.mean(mem),
                            "name_said": float(np.mean(vals))})  # fmt: skip
    return out


def _fig3c_panel(ax, label: str, mode: str | None, rounds, c_rule) -> bool:
    """Fig. 3C in one small panel: rule agents thin, the model's two prompts on top."""
    if mode is None:  # the rule agents only
        for k in RULES:
            ax.plot(rounds, c_rule[k], "-", color=RULE_COL[k], lw=1.2, marker=RULE_MK[k], ms=2.5)
        return True
    rows = read_rows(label, mode)
    if not rows:
        return False
    col = PPLX_COL if label in PPLX else WAI_COL
    hit = llm_hit_by_round(rows, rounds)
    ax.plot(rounds, hit, "--" if mode == "history" else "-", color=col, lw=1.6)
    return True


GRID_COLS = 4 if WEB else 5


def grid(fname, title, xlabel, ylabel, xlim, ylim, panel_fn) -> None:
    """One small panel per model (the paper's panel layout kept), the rule agents in every panel, a
    key panel with the series labelled directly. panel_fn(ax, label, mode) draws rules (mode None) or
    one prompt of the model and returns False when there is nothing to draw."""
    n = len(MODELS) + 1
    nrow = math.ceil(n / GRID_COLS)
    fig, axes = plt.subplots(nrow, GRID_COLS, figsize=(3.3 * GRID_COLS, 2.6 * nrow + 0.6),
                             sharex=False, sharey=True)  # fmt: skip
    flat = list(axes.flat)
    for ax in flat:
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.tick_params(labelsize=7)
    for ax, (label, pretty, _col) in zip(flat, MODELS, strict=False):
        panel_fn(ax, label, None)
        drawn = [panel_fn(ax, label, m) for m in ("memory", "history")]
        stack = "Perplexity API" if label in PPLX else "Workers AI"
        ax.set_title(f"{pretty}\n{stack}", fontsize=7.5, loc="left")
        if not any(drawn):
            ax.text(0.5, 0.5, "no data for this plot", transform=ax.transAxes, ha="center",
                    fontsize=7, color=MUTED)  # fmt: skip
    key = flat[len(MODELS)]  # the key: every kind of series, labelled where it is drawn
    key.set_axis_off()
    y = 0.95
    for k in RULES:
        key.plot([0.02, 0.2], [y, y], "-", color=RULE_COL[k], lw=1.4, marker=RULE_MK[k], ms=3,
                 transform=key.transAxes, clip_on=False)  # fmt: skip
        key.text(
            0.25,
            y,
            RULE_LABEL[k] + " (rule agent)",
            transform=key.transAxes,
            va="center",
            fontsize=8,
        )
        y -= 0.11
    for txt, ls, col in (("model, memory prompt (Workers AI)", "-", WAI_COL),
                         ("model, history prompt (Workers AI)", "--", WAI_COL),
                         ("model, memory prompt (Perplexity)", "-", PPLX_COL),
                         ("model, history prompt (Perplexity)", "--", PPLX_COL)):  # fmt: skip
        key.plot([0.02, 0.2], [y, y], ls, color=col, lw=1.8, transform=key.transAxes, clip_on=False)
        key.text(0.25, y, txt, transform=key.transAxes, va="center", fontsize=8)
        y -= 0.11
    for ax in flat[n:]:
        ax.set_axis_off()
    for ax in axes[-1]:
        if ax.axison:
            ax.set_xlabel(xlabel, fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel, fontsize=8)
    if not WEB:
        fig.suptitle(title, x=0.01, ha="left", fontsize=10)
    web_text(fig)
    fig.tight_layout()
    fig.savefig(FIG / fname, dpi=130 if WEB else 150)
    plt.close(fig)


def fig3() -> None:
    ex = emp.load_interactions(DATA)
    obs12 = emp.replay(ex, 12, ("threshold", "imitate", "optimize_recent_tie", "luce"))
    rounds = list(range(13, 41))
    a_rule = {m: rule_accuracy_all_rounds(ex, m) for m in M_VALUES}
    c_rule = {k: rule_accuracy_by_round(obs12, k, rounds) for k in RULES}
    data_a, data_c = [], []
    for m, acc in a_rule.items():
        data_a += [
            {"agent": k, "prompt": "", "M": m, "accuracy": round(v, 6)} for k, v in acc.items()
        ]
    for k in RULES:
        data_c += [{"agent": k, "prompt": "", "round": r, "accuracy": round(v, 6)}
                   for r, v in zip(rounds, c_rule[k], strict=True)]  # fmt: skip
    b_all: list[dict] = []
    for label, pretty, col in MODELS:
        fig, axes = plt.subplots(1, 3, figsize=(12, 5.6) if WEB else (14, 4.4))
        axA, axB, axC = axes
        for k in RULES:  # rule agents, his style
            axA.plot(M_VALUES, [a_rule[m][k] for m in M_VALUES], "-", color=RULE_COL[k], lw=2)
            axA.plot(
                M_VALUES, [a_rule[m][k] for m in M_VALUES], RULE_MK[k], color=RULE_COL[k], ms=7
            )
            axC.plot(rounds, c_rule[k], "-", color=RULE_COL[k], lw=2)
            axC.plot(rounds, c_rule[k], RULE_MK[k], color=RULE_COL[k], ms=5, label=RULE_LABEL[k])
        rows_early = {}
        for mode, ls, fill in (("memory", "-", True), ("history", "--", False)):
            rows = read_rows(label, mode)
            if not rows:
                continue
            tag = f"{pretty} ({mode})"
            ys, ys_tp = [], []
            for m in M_VALUES:
                rr = rows if m == 12 else read_rows(label, mode, f"-M{m}")
                if not rr:
                    ys.append(math.nan)
                    ys_tp.append(math.nan)
                    continue
                ys.append(float(np.mean([int(x["llm_hit"]) for x in rr if int(x["round"]) > 1])))
                tp = [int(x["llm_hit"]) for x in rr if x["threshold_pred"]]
                ys_tp.append(float(np.mean(tp)) if tp else math.nan)
                data_a.append({"agent": label, "prompt": mode, "M": m,
                               "accuracy": round(ys[-1], 6),
                               "accuracy_threshold_rows": round(ys_tp[-1], 6)})  # fmt: skip
            axA.plot(
                M_VALUES, ys, ls, color=col, lw=1.8, marker="o", ms=6, mfc=col if fill else "white"
            )
            axA.plot(M_VALUES, ys_tp, ":", color=col, lw=1, marker="x", ms=6)  # same rows as TP
            hc = llm_hit_by_round(rows, rounds)
            axC.plot(rounds, hc, ls, color=col, lw=1.8, label=tag)
            axC.plot(rounds[::3], hc[::3], "o", color=col, ms=5, mfc=col if fill else "white")
            data_c += [{"agent": label, "prompt": mode, "round": r, "accuracy": round(v, 4)}
                       for r, v in zip(rounds, hc, strict=True)]  # fmt: skip
            early = read_rows(label, mode, "-early")
            if early:
                rows_early[tag] = early
        pts = panel_b_points(obs12, rows_early)
        if pts:
            b_all += [{**p, "model": label} for p in pts if p["agent"] != "people"]
            ppl = [p for p in pts if p["agent"] == "people"]
            xs = [p["round"] for p in ppl]
            axB.plot(
                xs,
                [p["memory_slots"] for p in ppl],
                "^",
                color="#4d4d4d",
                ms=8,
                label="Memory slots",
            )
            axB.plot(
                xs,
                [p["name_said"] for p in ppl],
                "o",
                color="#cc8400",
                ms=7,
                label="People: name said",
            )
            has_model_b = any(p["agent"] in rows_early for p in pts)
            for tag in rows_early:
                mine = [p for p in pts if p["agent"] == tag]
                if not mine:
                    continue
                mode_style = "-" if "(memory)" in tag else "--"
                mode = tag.rsplit("(", 1)[1][:-1]
                axB.plot([p["round"] for p in mine], [p["name_said"] for p in mine], mode_style,
                         color=col, lw=1.8, label=f"model: name said, {mode} prompt")  # fmt: skip
            if not any(r.get("model") == "people" for r in b_all):  # people once, not per model
                b_all += [{**p, "model": "people"} for p in ppl]
            allp = [p for p in pts if p["agent"] in ("people",) or p["agent"] in rows_early]
            for who in [*rows_early, "people"]:
                mine = [p for p in allp if p["agent"] == who]
                if len(mine) > 2:
                    r = np.corrcoef(
                        [p["name_said"] for p in mine], [p["memory_slots"] for p in mine]
                    )[0, 1]
                    b_all.append(
                        {
                            "agent": who,
                            "round": "all",
                            "pearson_r_name_said_vs_memory_slots": round(float(r), 3),
                        }
                    )
        else:
            has_model_b = False
        if not has_model_b:
            axB.set_title("no log-probabilities saved for this model:\nno model curve in this panel",
                          fontsize=8, color=MUTED)  # fmt: skip
        axA.set_xlabel("Memory Size (M)")
        axA.set_ylabel("Model Accuracy\nP(Predict Participant's Next Choice)")
        axB.set_xlabel("Round")
        axB.set_ylabel("Proportion (names outside the top three)")
        axC.set_xlabel("Round")
        axC.set_ylabel("Model Accuracy")
        axA.set_xticks([8, 12, 16, 20])
        axC.set_xticks(range(12, 41, 4))
        axC.set_title("M = 12", loc="right", fontsize=10)
        for ax, lab in zip(axes, "ABC", strict=True):
            ax.text(0.04, 0.95, f"({lab})", transform=ax.transAxes, fontsize=12, va="top")
        for mode, fill in (("memory", True), ("history", False)):  # key to the model markers
            axA.plot([], [], "o", color=col, mfc=col if fill else "white", label=f"{pretty}, {mode} prompt")  # fmt: skip  # noqa: E501
        axA.plot([], [], "x:", color="k", lw=1, label="model on the rows where TP predicts")
        if WEB:  # legends below the panels, so no legend covers a curve or a panel letter
            for ax_, n_ in ((axA, 1), (axB, 1), (axC, 2)):
                ax_.legend(
                    fontsize=7,
                    loc="upper center",
                    bbox_to_anchor=(0.5, -0.2),
                    frameon=False,
                    ncol=n_,
                )
        else:
            axA.legend(fontsize=7, loc="lower left", frameon=True, edgecolor=INK)
            axB.legend(fontsize=7, loc="upper right", frameon=True, edgecolor=INK)
            axC.legend(fontsize=7, loc="lower right", frameon=True, edgecolor=INK, ncol=2)
        title = (
            f"Fig. 3 of the paper for {pretty}, temperature 0; open markers, dashes: history prompt"
        )
        if not WEB:
            fig.suptitle(title, x=0.01, ha="left", fontsize=10)
        web_text(fig)
        fig.tight_layout()
        fig.savefig(FIG / f"fig5_{label}.png", dpi=130 if WEB else 150)
        plt.close(fig)
    grid(
        "fig5_overview.png",
        "Fig. 3C of the paper for every model (M = 12, temperature 0): accuracy of predicting the "
        "next choice of people, by round",
        "Round",
        "Model Accuracy",
        (12, 41),
        (0.2, 1.0),
        lambda ax, label, mode: _fig3c_panel(ax, label, mode, rounds, c_rule),
    )
    write_csv("fig3A_data.csv", data_a)
    write_csv("fig3B_data.csv", b_all)
    write_csv("fig3C_data.csv", data_c)


# ----------------------------------------------------------------------------------------------
# Fig. 4
# ----------------------------------------------------------------------------------------------
N_MK = {24: "o", 48: "^", 96: "s"}


def seeded_convergence(set_name: str = "2015") -> dict[tuple, list]:
    """(type, agent, prompt, N) -> [converged total rounds, games played] over the seeded runs."""
    per: dict[tuple, list] = defaultdict(lambda: [[], 0])
    for r in read_csv(OUT / "rules/convergence_rules.csv"):
        if r["set"] == set_name:
            cell = per[("rule", r["agent"], "", int(r["n"]))]
            cell[1] += 1
            if r["total_round"] != "":
                cell[0].append(int(r["total_round"]))
    seen = set()
    for p in sorted((OUT / "llm").glob("conv_*.jsonl")):
        for line in p.read_text().splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec["unit"] in seen:
                continue
            seen.add(rec["unit"])
            for r in rec["rows"]:
                if r["set"] == set_name and str(r["temperature"]) in ("1", "1.0"):
                    cell = per[("llm", r["agent"], r["prompt"], int(r["n"]))]
                    cell[1] += 1
                    if r["total_round"] != "":
                        cell[0].append(int(r["total_round"]))
    return per


def fig4a() -> None:
    s8 = {(r["agent"], int(r["N"])): r for r in read_csv(OUT / "repro_tableS8_convergence.csv")}
    labels = [("rule", k, "", RULE_LABEL[k], RULE_COL[k], False) for k in RULES]
    for label, pretty, col in MODELS:
        for mode in ("memory", "history"):
            labels.append(("llm", label, mode, f"{pretty}, {mode}", col, mode == "history"))
    # rows are 4 units apart, a gap of 2 units before the Perplexity models and after the rules
    ypos = []
    y = 0.0
    for i, (typ, agent, *_rest) in enumerate(labels):
        if i and ((typ == "llm" and agent in PPLX and labels[i - 1][1] not in PPLX)
                  or (typ == "llm" and labels[i - 1][0] == "rule")):  # fmt: skip
            y += 3
        ypos.append(y)
        y += 4
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(16, 0.3 * len(labels) + 1.5) if WEB else (21, max(6.6, 0.27 * len(labels) + 1.5)),
        gridspec_kw={"width_ratios": [1.1, 1.45, 1.45] if WEB else [1, 1.3, 1.3]},
    )  # fmt: skip
    for ax in (ax1, ax2, ax3):
        ax.axvspan(20, 30, color=GREEN, lw=0)
    data = []
    offs = {24: 0.0, 48: 0.9, 96: 1.8}
    # (A1) the paper's protocol (SI Table S8), the four rule agents: the layout of the authors' Fig. 4A
    for gi, kind in enumerate(RULES):
        for n in (24, 48, 96):
            r = s8.get((kind, n))
            if not r:
                continue
            m, sd = float(r["mean_rounds"]), float(r["sd_rounds"])
            ax1.errorbar(
                m, gi * 4 + offs[n], xerr=sd, color=RULE_COL[kind], marker=N_MK[n],
                ms=9, capsize=5, lw=2,
            )  # fmt: skip
            data.append({"panel": "A1 unseeded", "agent": kind, "N": n, "mean_round": round(m, 2),
                         "sd": round(sd, 2), "games": int(r["n_converged"])})  # fmt: skip
    ax1.set_yticks([gi * 4 + 0.9 for gi in range(len(RULES))])
    ax1.set_yticklabels([RULE_LABEL[k] for k in RULES])
    ax1.set_ylabel("Agent Type")
    ax1.set_title(
        "(A1) Paper protocol, unseeded" if WEB
        else "(A1) The paper's protocol: one name per agent at the start\n(the authors' Fig. 4A layout)",
        fontsize=9, loc="left",
    )  # fmt: skip
    ax1.invert_yaxis()
    ax1.set_xlim(3, 55)
    # (A2, A3) agents seeded with the first 12 rounds of the 2015 and the 2018 human games
    for ax, src, tag in ((ax2, "2015", "A2"), (ax3, "2018", "A3")):
        per = seeded_convergence(src)
        for (typ, agent, prompt, _text, col, hollow), yb in zip(labels, ypos, strict=True):
            counts = []
            for n in (24, 48, 96):
                conv, total = per.get((typ, agent, prompt, n), [[], 0])
                counts.append(f"{len(conv)}/{total}" if total else "-")
                if not total:
                    continue
                y = yb + offs[n]
                data.append({"panel": f"{tag} seeded {src}", "type": typ, "agent": agent,
                             "prompt": prompt, "N": n, "games": total, "converged": len(conv),
                             "mean_round_converged": round(float(np.mean(conv)), 2) if conv else "",
                             "sd": round(float(np.std(conv)), 2) if conv else ""})  # fmt: skip
                if len(conv) >= 0.5 * total:  # a mean over a few early finishers would mislead
                    ax.errorbar(
                        np.mean(conv), y, xerr=np.std(conv), color=col, marker=N_MK[n], ms=7,
                        capsize=3, lw=1.5, mfc="white" if hollow else col,
                    )  # fmt: skip
            # converged / played at N = 24, 48, 96, in a column of its own
            ax.text(1.01, yb + 0.9, "  ".join(counts), transform=ax.get_yaxis_transform(),
                    fontsize=6.5, va="center", color=MUTED)  # fmt: skip
        ax.set_yticks([yb + 0.9 for yb in ypos])
        ax.set_yticklabels([x[3] for x in labels] if ax is ax2 else [], fontsize=8)
        ax.set_ylim(ypos[-1] + 4, -4)
        ax.set_xlim(8, 80)
        ax.text(1.01, -2.2, "converged / played\nN = 24  48  96", transform=ax.get_yaxis_transform(),
                fontsize=6.5, color=MUTED, va="center")  # fmt: skip
        ax.set_title(
            f"({tag}) Seeded with the {src} human games" if WEB else
            f"({tag}) Agents seeded with the first 12 rounds of the {src} human games\n"
            "rounds from the start of the human game; mean ± SD of converged games\n"
            "no marker when fewer than half of the games converged; people: green band",
            fontsize=8, loc="left",
        )  # fmt: skip
    ax1.set_ylim(len(RULES) * 4, -1)
    for ax in (ax1, ax2, ax3):
        ax.set_xlabel("Mean Round to Initial Convergence (± SD)")
    for n, mk in N_MK.items():
        ax3.plot([], [], mk, color="k", label=f"N = {n}")
    ax3.plot([], [], "o", color="k", label="memory prompt")
    ax3.plot([], [], "o", color="k", mfc="white", label="history prompt (open markers)")
    if WEB:
        ax2.legend(
            *ax3.get_legend_handles_labels(),
            loc="upper center",
            bbox_to_anchor=(0.5, -0.06),
            ncol=3,
            fontsize=8,
            frameon=False,
        )  # noqa: E501
    else:
        ax3.legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=5, fontsize=8, frameon=False
        )
    web_text(fig)
    fig.tight_layout()
    fig.savefig(FIG / "fig6_convergence.png", dpi=130 if WEB else 150)
    plt.close(fig)
    write_csv("fig4A_data.csv", data)


def llm_style(agent: str, prompt: str) -> tuple[str, str, bool]:
    for label, pretty, col in MODELS:
        if label == agent:
            return pretty, col, prompt == "history"
    return agent, "k", False


def rule_tip_curves() -> dict[str, list[tuple[float, float, int]]]:
    """Rule agents in the paper's design (N = 24) under the language-model protocol: 40 rounds after
    the committed players join, a game stops at its flip (``seeded_runs.py tipping``, 300 games).
    kind -> [(committed share, mean final share of learners on the new name, games)]."""
    cells = defaultdict(list)
    for r in read_csv(OUT / "rules/tipping_rules.csv"):
        cells[(r["agent"], float(r["fraction"]))].append(float(r["final_new_share"]))
    out = defaultdict(list)
    for (kind, fr), v in sorted(cells.items()):
        out[kind].append((fr, float(np.mean(v)), len(v)))
    return out


def fig4b() -> None:
    data = []
    # (B1) the paper's design, one protocol for rules and models (N = 24, 40 rounds, stop at a flip)
    rules1 = rule_tip_curves()
    for kind, pts in rules1.items():
        data += [{"panel": "B1", "agent": kind, "N": 24, "fraction": f_, "final_new_share": round(m, 4),  # noqa: E501
                  "games": c} for f_, m, c in pts]  # fmt: skip
    cells = defaultdict(list)
    seen = set()
    for p in sorted((OUT / "llm").glob("tip_*.jsonl")):
        for line in p.read_text().splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec["unit"] in seen:
                continue
            seen.add(rec["unit"])
            for r in rec["rows"]:
                if str(r["temperature"]) in ("1", "1.0"):
                    key = (r["agent"], r["prompt"], int(r["N"]), float(r["fraction"]))
                    cells[key].append(float(r["final_new_share"]))
    curves1 = defaultdict(list)
    for (agent, prompt, n, fr), v in cells.items():
        curves1[(agent, prompt, n)].append((fr, float(np.mean(v)), len(v)))
    model1 = {}
    for (agent, prompt, n), pts in curves1.items():
        pts.sort()
        model1[(agent, prompt)] = ([p[0] for p in pts], [p[1] for p in pts])
        data += [{"panel": "B1", "agent": agent, "prompt": prompt, "N": n, "fraction": f_,
                  "final_new_share": round(m, 3), "games": c} for f_, m, c in pts]  # fmt: skip
    # (B2) 2018 design: 18 seeded learners converge, then k committed players join
    groups = defaultdict(list)
    for r in read_csv(OUT / "item5_critmass.csv"):
        if r["measure"] == "majority" and r["set"] == "2018" and r["learners"] == "18":
            groups[(r["type"], r["agent"], r["prompt"])].append(r)
    rule_of = {"Optimizing (random ties)": "optimize", "Imitating": "imitate",
               "Luce": "luce", "Threshold": "threshold"}  # fmt: skip
    rules2, model2 = {}, {}
    for (typ, agent, prompt), rs in groups.items():
        rs.sort(key=lambda r: float(r["fraction"]))
        xs = [float(r["fraction"]) for r in rs]
        ys = [float(r["p_flip"]) for r in rs]
        if typ == "rule":
            if rule_of.get(agent):
                rules2[rule_of[agent]] = (xs, ys)
        else:
            model2[(agent, prompt)] = (xs, ys)
            data += [{"panel": "B2", "agent": agent, "prompt": prompt, "fraction": x,
                      "flipped": y} for x, y in zip(xs, ys, strict=True)]  # fmt: skip

    def panel(rules, models):
        def draw(ax, label, mode):
            if mode is None:
                for k in RULES:
                    if k in rules:
                        xs, ys = rules[k] if isinstance(rules[k], tuple) else (
                            [p[0] for p in rules[k]], [p[1] for p in rules[k]])  # fmt: skip
                        ax.plot(xs, ys, "-", color=RULE_COL[k], lw=1.1, marker=RULE_MK[k], ms=2.5)
                ax.axvspan(0.20, 0.25, color=GREEN, lw=0, zorder=0)
                return True
            if (label, mode) not in models:
                return False
            xs, ys = models[(label, mode)]
            col = PPLX_COL if label in PPLX else WAI_COL
            hollow = mode == "history"
            ax.plot(xs, ys, "--" if hollow else "-", color=col, lw=1.6,
                    marker="o", ms=3.5, mfc="white" if hollow else col)  # fmt: skip
            return True

        return draw

    grid("fig7_critical_mass.png",
         "(B1) Fig. 4B of the paper for every model: N = 24, every learner starts with a full memory of one "
         "name, k of 24 players always write another; 40 rounds, a game stops at its flip. Green band: "
         "the human range, 20 to 25 percent",
         "Critical Mass", "P(Adopt Alternative Convention)\n(final share of learners)", (0, 0.45),
         (-0.03, 1.05), panel(rules1, model1))  # fmt: skip
    grid("fig7b_critical_mass_2018.png",
         "(B2) The 2018 design for every model: 18 seeded learners play to convergence, then k committed "
         "players join. Green band: 20 to 25 percent",
         "Committed share k / (18 + k)",
         "Share of games in which most\nlearners flip within 40 rounds", (0, 0.45), (-0.03, 1.05),
         panel(rules2, model2))  # fmt: skip
    write_csv("fig4B_data.csv", data)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    for fn in (fig3, fig4a, fig4b):
        fn()
        print("done", fn.__name__, flush=True)


if __name__ == "__main__":
    main()
