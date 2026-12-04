# ruff: noqa: E501
"""The table of the three results (next choice, rounds to convergence, critical mass).

    uv run python scripts/make_summary_table.py

Reads only result files (the ``item*`` and ``fig3A`` csv files that ``analyze_replay_t0.py``,
``analyze_sims.py`` and ``make_paper_figures.py`` write from the raw game files) and writes
``results/three_experiments/summary_table.{csv,md,html,pdf}``. Then ``check()`` recomputes every
language-model cell of the rounds and critical-mass columns straight from the raw
``llm/*.jsonl`` files with separate code and asserts that the table says the same; it also checks
the rule-agent rounds from ``rules/convergence_rules.csv``. The pdf is rendered with Chrome, one
page per provider (Workers AI, Perplexity), each page with the people and rule-agent rows on top;
``write_all`` asserts that the pdf has exactly that many pages, so a part that overflows is caught.
"""

from __future__ import annotations

import csv
import html
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import table_stats  # noqa: E402
from analyze_sims import CAP, crossing  # noqa: E402
from make_paper_figures import MODELS, rule_tip_curves  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/three_experiments"
T0 = OUT / "replay_t0"
CHROME = os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
RULES = [  # (key in fig3A / table, name in item5, label)
    ("optimize", "Optimizing (random ties)", "Optimize"),
    ("imitate", "Imitating", "Imitate"),
    ("luce", "Luce", "Luce"),
    ("threshold", "Threshold", "Threshold (TP)"),
]
PRETTY = {label: pretty for label, pretty, _ in MODELS}
# label -> (provider, API model id). Workers AI = open weights on Cloudflare; Perplexity = the
# Perplexity Agent API (scripts/pplx_plan.sh; gpt-6-luna and gpt-6-luna-reason are one model,
# reasoning off and low).
MODEL_ID = {
    "gemma-4-26b-a4b": ("Workers AI", "@cf/google/gemma-4-26b-a4b-it"),
    "llama-3.3-70b": ("Workers AI", "@cf/meta/llama-3.3-70b-instruct-fp8-fast"),
    "qwen2.5-coder-32b": ("Workers AI", "@cf/qwen/qwen2.5-coder-32b-instruct"),
    "llama-4-scout": ("Workers AI", "@cf/meta/llama-4-scout-17b-16e-instruct"),
    "deepseek-v4.1-flash": ("Workers AI", "@cf/deepseek-ai/deepseek-v4.1-flash-1017"),
    "qwen3.8-27b": ("Workers AI", "@cf/qwen/qwen3.8-27b"),
    "glm-5.3": ("Workers AI", "@cf/zai-org/glm-5.3"),
    "inkling-2-small": ("Workers AI", "@cf/thinkingmachines/inkling-2-small"),
    "gpt-oss-120b": ("Workers AI", "@cf/openai/gpt-oss-120b"),
    "glm-4.7-flash": ("Workers AI", "@cf/zai-org/glm-4.7-flash"),
    "mistral-small-3.1-24b": ("Workers AI", "@cf/mistralai/mistral-small-3.1-24b-instruct"),
    "llama-3.1-8b-fp8": ("Workers AI", "@cf/meta/llama-3.1-8b-instruct-fp8-fast"),
    "haiku-5.5": ("Perplexity", "anthropic/claude-haiku-5-5"),
    "glm-5.3-flash": ("Perplexity", "perplexity/glm-5.3-flash"),
    "gpt-6-luna": ("Perplexity", "openai/gpt-6-luna"),
    "gpt-6-luna-reason": ("Perplexity", "openai/gpt-6-luna"),
    "sonnet-5-5": ("Perplexity", "anthropic/claude-sonnet-5-5"),
    "gemini-3.5-flash-lite": ("Perplexity", "google/gemini-3.5-flash-lite"),
}
PROVIDERS = [  # one pdf page each, in this order
    ("Workers AI", "Open-weight models on Cloudflare Workers AI"),
    ("Perplexity", "Models reached through the Perplexity API"),
]
ITEM2_NAME = {pretty: label for label, pretty, _ in MODELS}  # name in item2_*.csv -> label
REFERENCE_ROWS = 5  # people and the four rule agents; every pdf page starts with them
SIZES = (24, 48, 96)
HORIZON = 40


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def fmt_round(median: float, conv: int, n: int) -> str:
    return f"{'>75' if median >= CAP else f'{median:g}'} ({conv}/{n})"


def b1_crossing(fractions: list[float], shares: list[float]) -> float | None:
    return crossing(fractions, shares, 0.5)


def fmt_tip(x: float | None, top: float, lo: str = "", hi: str = "") -> str:
    if x is None:
        return f">{top:.2f}"
    ci = f" [{float(lo):.2f}, {float(hi):.2f}]" if lo != "" and hi != "" else ""
    return f"{x:.2f}{ci}"


def build() -> tuple[list[str], list[list[str]], list[dict]]:
    """Returns (column names, rows of text, long-format records for the csv)."""
    a3 = {(r["agent"], r["prompt"]): float(r["accuracy"])
          for r in read_csv(OUT / "fig3A_data.csv") if r["M"] == "12"}  # fmt: skip
    probs = read_csv(OUT / "item2_name_probs.csv")
    agree = [r for r in read_csv(OUT / "item2_agreement.csv") if r["set"] == "all"]
    conv = {(r["agent"], r["prompt"], r["set"], int(r["N"])): r
            for r in read_csv(OUT / "item4_convergence.csv") if r["type"] == "llm"}  # fmt: skip
    tips = {(r["agent"], r["prompt"]): r for r in read_csv(OUT / "item5_tipping_points.csv")
            if r["measure"] == "majority" and r["set"] == "2018" and r["learners"] == "18"}  # fmt: skip
    rule_tip = rule_tip_curves()
    llm_tip = llm_b1_curves()
    cols = [
        "Agent",
        "Next choice (Fig. 3A, M=12)",
        "Next choice, rounds 13+, rows where TP predicts",
        "P(top name) at 5 / 6 / 7 of 12 slots",
    ]
    cols += [f"Rounds, 2015 N={n}" for n in SIZES] + [f"Rounds, 2018 N={n}" for n in SIZES]
    cols += ["Critical mass, paper design (N=24)", "Critical mass, 2018 design (18 learners + k)"]
    rows, recs = [], []

    def add(label: str, cells: list[str], who: str, prompt: str) -> None:
        rows.append([label, *cells])
        for c, v in zip(cols[1:], cells, strict=True):
            recs.append({"agent": who, "prompt": prompt, "column": c, "value": v})

    def p_cell(model: str | None, prompt: str, kind: str) -> str:
        sel = {int(r["top_slots"]): r for r in probs
               if r["top_slots"].isdigit() and ITEM2_NAME.get(r["model"]) == model
               and r["prompt"] == prompt}  # fmt: skip
        out = []
        for k in (5, 6, 7):
            r = sel[k]
            if kind == "model":
                out.append(f"{float(r['model_prob_top_name']):.2f}")
            elif kind == "human":
                out.append(f"{float(r['human_share_top_name']):.2f}")
            elif kind == "optimize":
                out.append(f"{float(r['optimizing_agent_prob_top_name']):.2f}")
            else:  # threshold and Luce: the share of slots the name holds
                out.append(f"{float(r['threshold_agent_prob_top_name']):.2f}")
        return " / ".join(out)

    first_model = MODELS[0][0]
    add("People (recorded games)", ["-", "-", p_cell(first_model, "memory", "human")]
        + ["20 to 30*"] * 3 + ["-"] * 3 + ["20 to 25*", "-"], "people", "")  # fmt: skip
    rule_conv = {(r["agent"], r["set"], int(r["N"])): r
                 for r in read_csv(OUT / "item4_convergence.csv") if r["type"] == "rule"}  # fmt: skip
    for key, name, label in RULES:
        kind = {"optimize": "optimize", "imitate": ""}.get(key, "threshold")
        tp_rows = (
            next(r for r in agree if r["subset"] == "threshold")["rule"]
            if key == "threshold"
            else "-"
        )
        cells = [
            f"{a3[(key, '')]:.3f}",
            tp_rows if tp_rows == "-" else f"{float(tp_rows):.3f}",
            p_cell(first_model, "memory", kind) if kind else "-",
        ]
        for src in ("2015", "2018"):
            for n in SIZES:
                cells.append(round_cell(rule_conv[(name, src, n)]))
        pts = rule_tip[key]
        cells.append(fmt_tip(b1_crossing([p[0] for p in pts], [p[1] for p in pts]), pts[-1][0]))
        t = tips[(name, "")]
        top_2018 = float(t["max_fraction"]) if t.get("max_fraction") else 0.4375
        cells.append(fmt_tip(float(t["tipping_fraction"]), top_2018, t["lo"], t["hi"]))
        add(label, cells, key, "")
    for label, pretty, _ in MODELS:
        for mode in ("memory", "history"):
            sel = {int(r["top_slots"]): r for r in probs
                   if r["top_slots"].isdigit() and ITEM2_NAME.get(r["model"]) == label
                   and r["prompt"] == mode}  # fmt: skip
            tp = next((r for r in agree if ITEM2_NAME.get(r["model"]) == label
                       and r["prompt"] == mode and r["subset"] == "threshold"), None)  # fmt: skip
            has_runs = any(k[:2] == (label, mode) for k in [*conv, *llm_tip, *tips])
            if tp is None and not has_runs:
                continue  # a model added later with no result yet: no row
            cells = [f"{a3[(label, mode)]:.3f}" if (label, mode) in a3 else "-",
                     "-" if tp is None else f"{float(tp['llm_t0']):.3f}",
                     " / ".join(f"{float(sel[k]['model_prob_top_name']):.2f}" for k in (5, 6, 7))
                     if all(k in sel for k in (5, 6, 7)) else "-"]  # fmt: skip
            for src in ("2015", "2018"):
                for n in SIZES:
                    r = conv.get((label, mode, src, n))
                    cells.append("-" if r is None else round_cell(r))
            cur = llm_tip.get((label, mode))
            cells.append("-" if cur is None else
                         fmt_tip(b1_crossing(*zip(*cur["curve"], strict=True)), cur["curve"][-1][0])
                         + f" ({cur['games']})")  # fmt: skip
            t = tips.get((label, mode))
            top_2018 = float(t["max_fraction"]) if t and t.get("max_fraction") else 0.40
            cells.append("-" if t is None else
                         fmt_tip(float(t["tipping_fraction"]) if t["tipping_fraction"] != "" else None,
                                 top_2018, t["lo"], t["hi"]) + f" ({t['n_games']})")  # fmt: skip
            add(f"{pretty}, {mode} prompt", cells, label, mode)
    return cols, rows, recs


def round_cell(r: dict) -> str:
    n = int(r["n_games"])
    return fmt_round(float(r["median_total_round"]), int(r["n_converged"]), n)


def llm_b1_curves() -> dict:
    """(model, prompt) -> {curve: [(fraction, mean final share of learners on the new name)], games}"""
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
                        (int(r["game"]), float(r["final_new_share"]))
                    )
    out: dict = {}
    for (agent, prompt, fr), v in cells.items():
        d = out.setdefault((agent, prompt), {"pts": [], "games": 0})
        d["pts"].append((fr, float(np.mean([x[1] for x in v]))))
        d["games"] = max(d["games"], len(v))
    return {k: {"curve": sorted(d["pts"]), "games": d["games"]} for k, d in out.items()}


FOOT = [
    "Next choice: share of the recorded human choices predicted from the 12-name memory. Column 1 "
    "is the paper's Fig. 3A at M = 12 (all rounds after the first): language models at temperature "
    "0 on every row, rule agents only on the rows where they make a prediction (Luce: expected "
    "accuracy; Optimize: newest-name ties), so rules and models are not on the same rows. Column 2 "
    "is like for like: from round 13 on, on the 8,868 rows where the threshold agent predicts, "
    "the threshold agent and each model (temperature 0) are scored on the same rows.",
    "P(top name): on recorded rows where the most frequent name fills 5, 6 or 7 of the 12 slots, "
    "the probability the player writes it: People = observed share; models = mean next-token "
    "probability of that name at temperature 0 (7 models from exact log-probabilities; Qwen2.5 "
    "Coder 32B from 20 temperature-1 samples); Optimize writes it always; Threshold and Luce "
    "write it k/12 of the time.",
    "Rounds: median round of first convergence (at most 2 players write another name than the "
    "top name) counted from the start of the human game; agents are seeded with the first 12 "
    "rounds of recorded players; a game with no convergence by round 75 counts as 76 (shown "
    ">75); (converged/games) in brackets. Models at temperature 1; Optimize with random ties.",
    "Critical mass: committed share at which half of the games flip. Paper design (N = 24): "
    "every learner holds 12 copies of one name, k of 24 players always write another; the game "
    "stops at its flip or after 40 rounds, and the flip point is where the mean final share of "
    "learners on the new name crosses 0.5; one protocol for rule agents (300 games per point) and "
    "models (games in brackets). 2018 design: 18 seeded learners converge, k committed players "
    "join (up to k = 12, committed share 0.40 for models; up to 0.44 for rule agents); flip = more "
    "than half of the learners write the new name after 40 rounds (95% interval over games in "
    "brackets when at least 95% of resamples cross 0.5; models: number of games). '>x': not "
    "reached up to the largest share tested (0.42 in paper design, 0.40 in 2018 design). Cells "
    "with fewer games than planned lean toward fast games, because fast games finish first.",
    "Perplexity models (page 2): reached through the Perplexity API, so the weights and sampler "
    "defaults are the provider's; the API gives no log-probabilities, so P(top name) is '-'. "
    "Plans differ: Haiku 5.5, GLM 5.3 Flash, GPT-6 Luna (no reasoning and low reasoning) and Gemini "
    "3.5 Flash Lite play the full plan; Sonnet 5.5 plays a small one (game counts in brackets). "
    "Temperature-0 replay: all rows for Haiku 5.5, GLM 5.3 Flash, GPT-6 Luna (no reasoning) and "
    "Gemini 3.5 Flash Lite, a random 5,000 prompts per prompt type for Sonnet 5.5, and none for "
    "GPT-6 Luna (low reasoning) because the API allows only temperature 1 with reasoning on, so its "
    "next-choice cells are '-'. Sonnet 5.5 falls back to the newest remembered name on 1 to 14 "
    "percent of its decisions, by file, and is left out of headline counts.",
    "‡ Preliminary: cell with fewer than 8 finished games (shown in grey italic in the table and "
    "PDF); excluded from headline counts.",
    "* People: the green band in the authors' released Fig. 4 (20 to 30 rounds, 20 to 25 "
    "percent), not recomputed here. '-': not run or unavailable.",
]


def parts_of(rows: list[list[str]]) -> list[tuple[str, list[list[str]]]]:
    """[(heading, model rows)] per provider, in PROVIDERS order; a provider with no row is left out."""
    by_provider: dict[str, list[list[str]]] = {name: [] for name, _ in PROVIDERS}
    for r in rows[REFERENCE_ROWS:]:
        by_provider[MODEL_ID[ITEM2_NAME[r[0].rsplit(", ", 1)[0]]][0]].append(r)
    parts = [(title, by_provider[name]) for name, title in PROVIDERS if by_provider[name]]
    assert sum(len(p) for _, p in parts) == len(rows) - REFERENCE_ROWS, "a row fell out of the pdf"
    return parts


def render_html(
    cols: list[str], rows: list[list[str]], prelim: set[tuple[str, str, str]] | None = None
) -> tuple[str, int]:
    """The page for the pdf and the number of pdf pages it must give: one per provider, each with
    the reference rows (people, rule agents) on top and the header repeated; footnotes at the end."""
    prelim = prelim or set()
    head = "".join(f"<th>{html.escape(c)}</th>" for c in cols)

    def tr(r: list[str], cls: str = "") -> str:
        agent_key = prompt_key = ""
        if ", " in r[0] and r[0].endswith(" prompt"):
            nm, pr = r[0].rsplit(", ", 1)
            agent_key = ITEM2_NAME.get(nm, "")
            prompt_key = pr.removesuffix(" prompt")
        tds = []
        for col, c in zip(cols[1:], r[1:], strict=True):
            if agent_key and (agent_key, prompt_key, col) in prelim:
                tds.append(f'<td class="prelim">{html.escape(c)}‡</td>')
            else:
                tds.append(f"<td>{html.escape(c)}</td>")
        return (
            f"<tr{cls}><th>{html.escape(r[0].replace(' prompt', ''))}</th>" + "".join(tds) + "</tr>"
        )

    ref = [tr(r) for r in rows[:REFERENCE_ROWS]]
    parts = parts_of(rows)
    sections = ""
    for i, (title, mrows) in enumerate(parts):
        body = "".join(ref) + "".join(
            tr(r, ' class="sep"' if j == 0 else "") for j, r in enumerate(mrows)
        )
        sections += (f"<section><h2>{html.escape(title)} ({i + 1} of {len(parts)}); people and rule "
                     f"agents repeated on each page</h2>"
                     f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></section>")  # fmt: skip
    css = (
        "@page{size:Letter landscape;margin:8mm}body{font:7.5pt/1.20 Helvetica,Arial,sans-serif;"
        "color:#111;margin:0}h1{font-size:10.5pt;margin:0 0 2pt}h2{font-size:8.6pt;margin:4pt 0 2pt}"
        "section+section{break-before:page}table{border-collapse:collapse;"
        "width:100%}th,td{border-bottom:.5pt solid #bbb;padding:1.4pt 4.5pt;text-align:right;"
        "font-variant-numeric:tabular-nums;white-space:nowrap}thead th{white-space:normal;border-bottom:1pt solid #111;vertical-align:bottom}"
        "tbody th{text-align:left;font-weight:600;white-space:nowrap}thead th:first-child{text-align:left}"
        "td.prelim{color:#666;font-style:italic}"
        "tr.sep th,tr.sep td{border-top:1pt solid #111}ol{margin:3pt 0 0;padding-left:11pt;font-size:6.4pt;"
        "color:#333}p{margin:1pt 0 3pt;font-size:7.3pt}"
    )
    page = (
        f"<!doctype html><meta charset=utf-8><title>Language models in the naming game</title>"
        f"<style>{css}</style><h1>Three results for language models, next to the rule "
        f"agents of Guilbeault, Caplan and Yang (2026)</h1><p>12-name memory; a row is a model and its "
        f"prompt (memory or history). Preliminary cells (fewer than {table_stats.THIN_GAMES} games) "
        f"are marked ‡ and excluded from headline counts.</p>{sections}"
        f"<ol>{''.join(f'<li>{html.escape(x)}</li>' for x in FOOT)}</ol>"
    )
    return page, len(parts)


def cell_stats() -> list[dict]:
    """Thin-cell flag and 95% bootstrap intervals for every rounds and critical-mass cell (table_stats.py).

    Rounds (median, games that did not converge count as 76): every language-model cell from the raw
    conv_*.jsonl files and every rule-agent cell from rules/convergence_rules.csv. Critical mass, paper
    design: language models, from the raw tip_*.jsonl files. Critical mass, 2018 design: language models,
    the estimate and interval of item5_tipping_points.csv. ``preliminary``: fewer than 8 finished games.
    """
    st: list[dict] = []
    cell: dict = defaultdict(list)
    for r in table_stats.first_rows(OUT / "llm", "conv"):
        if str(r["temperature"]) in ("1", "1.0"):
            cell[(r["agent"], r["prompt"], r["set"], int(r["n"]))].append(r["total_round"])
    for (agent, prompt, src, n), tr in sorted(cell.items()):
        st.append(table_stats.cell_record(agent, prompt, "rounds", src, n, f"Rounds, {src} N={n}",
                                          table_stats.rounds_interval(tr)))  # fmt: skip
    rule_cell: dict = defaultdict(list)
    for r in read_csv(OUT / "rules/convergence_rules.csv"):
        rule_cell[(r["agent"], r["set"], int(r["n"]))].append(r["total_round"])
    for key, _name, _label in RULES:
        for src in ("2015", "2018"):
            for n in SIZES:
                st.append(table_stats.cell_record(key, "", "rounds", src, n, f"Rounds, {src} N={n}",
                                                  table_stats.rounds_interval(rule_cell[(key, src, n)])))  # fmt: skip
    for (agent, prompt), c in table_stats.critical_mass_paper(
        table_stats.first_rows(OUT / "llm", "tip")
    ).items():
        st.append(table_stats.cell_record(agent, prompt, "critical_mass_paper", "old", 24,
                                          "Critical mass, paper design (N=24)", c))  # fmt: skip
    for r in read_csv(OUT / "item5_tipping_points.csv"):
        if r["type"] == "llm" and r["measure"] == "majority" and r["set"] == "2018" and r["learners"] == "18" \
                and r["temperature"] in ("1", "1.0"):  # fmt: skip
            n = int(r["n_games"])
            num = lambda x: None if x == "" else float(x)  # noqa: E731
            st.append(table_stats.cell_record(
                r["agent"], r["prompt"], "critical_mass_2018", "2018", 18,
                "Critical mass, 2018 design (18 learners + k)",
                {"value": num(r["tipping_fraction"]), "lo": num(r["lo"]), "hi": num(r["hi"]), "n_games": n,
                 "preliminary": table_stats.is_preliminary(n),
                 "method": "95% bootstrap percentile interval over games, 1000 resamples (analyze_sims.critmass_tables)"},
            ))  # fmt: skip
    return st


def write_all(
    cols: list[str], rows: list[list[str]], recs: list[dict], stats: list[dict] | None = None
) -> Path:
    stats = [] if stats is None else stats
    by_cell = {(s["agent"], s["prompt"], s["column"]): s for s in stats}
    extra = ["n_games", "preliminary", "lo", "hi"]
    with (OUT / "summary_table.csv").open("w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=["agent", "prompt", "column", "value", *extra], lineterminator="\n"
        )
        w.writeheader()
        for rec in recs:
            s = by_cell.get((rec["agent"], rec["prompt"], rec["column"]))
            w.writerow(
                rec | ({} if s is None else {k: "" if s[k] is None else s[k] for k in extra})
            )
    prelim_set = {
        (s["agent"], s["prompt"], s["column"]) for s in stats if s["preliminary"] and s["prompt"]
    }
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        agent_key = prompt_key = ""
        if ", " in r[0] and r[0].endswith(" prompt"):
            nm, pr = r[0].rsplit(", ", 1)
            agent_key = ITEM2_NAME.get(nm, "")
            prompt_key = pr.removesuffix(" prompt")
        md_cells = [
            f"{c}‡" if agent_key and (agent_key, prompt_key, col) in prelim_set else c
            for col, c in zip(cols[1:], r[1:], strict=True)
        ]
        md.append("| " + " | ".join([r[0], *md_cells]) + " |")
    meta = {
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%d %H:%M"),
        "columns": cols, "rows": rows, "footnotes": FOOT,
        "cell_stats_note": f"preliminary: fewer than {table_stats.THIN_GAMES} finished games in the cell. lo, hi: {table_stats.METHOD} "
                           "(rounds: games that did not converge count as 76); critical mass, paper design: whole games "
                           "resampled, the 0.5 crossing recomputed each time; null: no value or no interval.",
        "cell_stats": stats,
        "models": [{"label": lab, "name": pretty, "provider": MODEL_ID[lab][0], "api_id": MODEL_ID[lab][1]}
                   for lab, pretty, _ in MODELS],
    }  # fmt: skip
    (OUT / "summary_table.json").write_text(json.dumps(meta, indent=1) + "\n")
    (OUT / "summary_table.md").write_text(
        "\n".join(md) + "\n\n" + "\n".join(f"- {x}" for x in FOOT) + "\n"
    )
    page, n_pages = render_html(cols, rows, prelim_set)
    (OUT / "summary_table.html").write_text(page)
    pdf = OUT / "summary_table.pdf"
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "t.html"
        src.write_text(page)
        subprocess.run(
            [
                CHROME,
                "--headless",
                "--no-sandbox",
                "--disable-gpu",
                f"--print-to-pdf={pdf}",
                "--no-pdf-header-footer",
                f"file://{src}",
            ],
            check=True,
            capture_output=True,
        )
    pages = len(re.findall(rb"/Type\s*/Page(?![s\w])", pdf.read_bytes()))
    assert pages == n_pages, f"summary_table.pdf has {pages} pages, expected {n_pages}"
    return pdf


# ----------------------------------------------------------------------------------------------
# the check: the table against the raw files
# ----------------------------------------------------------------------------------------------
def raw_units(prefix: str) -> list[dict]:
    seen, rows = set(), []
    for p in sorted((OUT / "llm").glob(f"{prefix}_*.jsonl")):
        for line in p.read_text().splitlines():
            rec = json.loads(line)
            if rec["unit"] not in seen:
                seen.add(rec["unit"])
                rows += rec["rows"]
    return rows


def check(cols: list[str], rows: list[list[str]]) -> int:
    """Recompute from the raw game files and assert the table agrees; returns the cells checked."""
    by = {r[0]: dict(zip(cols[1:], r[1:], strict=True)) for r in rows}
    n_checked = 0
    # rounds, language models: raw conv_*.jsonl
    cell: dict = defaultdict(list)
    for r in raw_units("conv"):
        if str(r["temperature"]) in ("1", "1.0"):
            cell[(r["agent"], r["prompt"], r["set"], int(r["n"]))].append(r["total_round"])
    for (agent, prompt, src, n), tr in cell.items():
        vals = [int(t) if t != "" else 76 for t in tr]
        conv = sum(t != "" for t in tr)
        expect = fmt_round(float(np.median(vals)), conv, len(tr))
        got = by[f"{PRETTY[agent]}, {prompt} prompt"][f"Rounds, {src} N={n}"]
        assert got == expect, (agent, prompt, src, n, got, expect)
        n_checked += 1
    # rounds, rule agents: rules/convergence_rules.csv
    rule_cell: dict = defaultdict(list)
    for r in read_csv(OUT / "rules/convergence_rules.csv"):
        rule_cell[(r["agent"], r["set"], int(r["n"]))].append(r["total_round"])
    for key, _name, label in RULES:
        for src in ("2015", "2018"):
            for n in SIZES:
                tr = rule_cell[(key, src, n)]
                vals = [int(t) if t != "" else 76 for t in tr]
                expect = fmt_round(float(np.median(vals)), sum(t != "" for t in tr), len(tr))
                got = by[label][f"Rounds, {src} N={n}"]
                assert got == expect, (key, src, n, got, expect)
                n_checked += 1
    # critical mass, paper design, language models: raw tip_*.jsonl
    shares: dict = defaultdict(list)
    for r in raw_units("tip"):
        if int(r["N"]) == 24 and str(r["temperature"]) in ("1", "1.0"):
            shares[(r["agent"], r["prompt"], float(r["fraction"]))].append(
                float(r["final_new_share"])
            )
    for agent, prompt in {(a, p) for a, p, _ in shares}:
        pts = sorted(
            (f, float(np.mean(v))) for (a, p, f), v in shares.items() if (a, p) == (agent, prompt)
        )
        games = max(len(v) for (a, p, _f), v in shares.items() if (a, p) == (agent, prompt))
        expect = (
            fmt_tip(crossing([x[0] for x in pts], [x[1] for x in pts], 0.5), pts[-1][0])
            + f" ({games})"
        )
        got = by[f"{PRETTY[agent]}, {prompt} prompt"]["Critical mass, paper design (N=24)"]
        assert got.split(" [")[0] == expect.split(" [")[0] and got.endswith(f"({games})"), (
            agent,
            prompt,
            got,
            expect,
        )
        n_checked += 1
    # critical mass, 2018 design, language models: raw cm_*.jsonl
    games: dict = defaultdict(lambda: defaultdict(dict))
    for r in raw_units("cm"):
        if int(r["learners"]) == 18 and str(r["temperature"]) in ("1", "1.0"):
            traj = json.loads(r["new_share_by_round"])
            strict = r["flip_round"] != "" and int(r["flip_round"]) <= HORIZON
            flip = int(strict or (len(traj) >= HORIZON and traj[HORIZON - 1] > 0.5))
            games[(r["agent"], r["prompt"])][int(r["game"])][int(r["k_committed"])] = (
                flip,
                float(r["fraction"]),
            )
    for (agent, prompt), gg in games.items():
        ks = sorted({k for g in gg.values() for k in g})
        full = [g for g in gg.values() if all(k in g for k in ks)]
        xs = [next(g[k][1] for g in full) for k in ks]
        ys = [float(np.mean([g[k][0] for g in full])) for k in ks]
        est = crossing(xs, ys, 0.5)
        got = by[f"{PRETTY[agent]}, {prompt} prompt"][
            "Critical mass, 2018 design (18 learners + k)"
        ]
        assert got.endswith(f"({len(full)})"), (agent, prompt, got, len(full))
        want = f"{est:.2f}" if est is not None else f">{xs[-1]:.2f}"
        assert got.split(" ")[0] == want, (agent, prompt, got, want)
        n_checked += 1
    # next choice on the TP rows, from the raw temperature-0 replay rows
    for label, pretty, _ in MODELS:
        for mode in ("memory", "history"):
            if not (T0 / f"{label}-{mode}.rows.csv").exists():
                continue  # a model added later, replay not finished
            hits = [int(r["llm_hit"]) for r in read_csv(T0 / f"{label}-{mode}.rows.csv")
                    if int(r["round"]) >= 13 and r["threshold_pred"]]  # fmt: skip
            got = by[f"{pretty}, {mode} prompt"]["Next choice, rounds 13+, rows where TP predicts"]
            assert abs(float(got) - np.mean(hits)) < 6e-4, (
                label,
                mode,
                got,
                np.mean(hits),
            )  # csv has 4 digits
            n_checked += 1
    return n_checked


def inject_note(cols: list[str], rows: list[list[str]]) -> None:
    """Rewrite the compact table of NOTE.md between its two markers from the full table.

    Off by default (NOTE_TABLE=1 turns it on). NOTE.md is the frozen one-page note of 27 Nov for
    four models: with 18 model labels its table has 39 rows, the prose and NOTE.pdf (built by
    scripts/build_note.py, one page) would no longer match it, and tests/test_docs.py compares the
    two. Rewrite the note by hand, or run with NOTE_TABLE=1 when the note is being redone.
    """
    note = ROOT / "NOTE.md"
    if not note.exists() or os.environ.get("NOTE_TABLE") != "1":
        return
    head = "| Agent | Next choice, TP rows | Rounds 2015, N = 24 / 48 / 96 | Rounds 2018, N = 24 / 48 / 96 | Critical mass, paper / 2018 design |"
    lines = [head, "|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| {r[0]} | {r[2]} | {' / '.join(r[4:7])} | {' / '.join(r[7:10])} | {' / '.join(r[10:12])} |"
        )
    text = note.read_text()
    new = re.sub(
        r"(<!-- table:start -->).*?(<!-- table:end -->)",
        lambda m: m.group(1) + "\n" + "\n".join(lines) + "\n" + m.group(2),
        text,
        flags=re.S,
    )
    note.write_text(new)


def main() -> None:
    cols, rows, recs = build()
    n = check(cols, rows)  # first: a table that disagrees with the raw files is never written
    inject_note(cols, rows)
    pdf = write_all(cols, rows, recs, cell_stats())
    print(f"wrote {pdf.relative_to(ROOT)} and summary_table.csv/.md/.html")
    print(f"check against the raw game files: {n} cells agree")


if __name__ == "__main__":
    main()
