# ruff: noqa: E501
"""Render the paper: template + numbers.json -> paper.md, CLAIMS.md, paper.pdf.

    python3 paper/make_numbers.py && python3 paper/build.py

paper.template.md holds the prose with placeholders. Every result number in the text is a
placeholder resolved from numbers.json, so a number cannot drift from the data:

  {{cells:haiku-5.5/history:next_tp|.3f}}   path inside numbers.json (separator ":"), then a format
  {{derived:conv_memory_converging_n}}      no format: integers as they are, floats with 4 digits
  {{names:derived:next_tp_history_above}}   a list of model labels (or label/prompt) as model names
  {{table:summary}} {{table:appendix}}      generated tables

Formats: any Python format spec (".2f", ",d"), plus pct0 / pct1 (value * 100, 0 or 1 decimals) and
pts1 (a difference in accuracy as percentage points, 1 decimal).

Also writes CLAIMS.md (every sentence with a placeholder, with the key and the value behind each
one) and prints the numeric literals left in the template outside placeholders, for review.
Builds the pdf with pandoc and tectonic when ``--pdf`` is given (default).
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parent
N = json.loads((PAPER / "numbers.json").read_text())
PH = re.compile(r"\{\{([^{}]+)\}\}")

SHORT = [
    (" (no thinking)", ""),
    (" (low effort)", ""),
    (" fp8", ""),
    (" (no reasoning)", ""),
    (" (low reasoning)", ", low reasoning"),
]


def pretty(label: str) -> str:
    """'llama-3.3-70b/history' -> 'Llama 3.3 70B (history prompt)'; 'sonnet-5-5' -> 'Claude Sonnet 5.5'."""
    lab, _, prompt = label.partition("/")
    cell = N["cells"].get(f"{lab}/{prompt or 'memory'}") or N["cells"][f"{lab}/history"]
    name = cell["name"]
    for a, b in SHORT:
        name = name.replace(a, b)
    return f"{name} ({prompt} prompt)" if prompt else name


def join(items: list[str]) -> str:
    if not items:
        return "none"
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def lookup(path: str):
    cur = N
    for part in path.split(":"):
        cur = cur[int(part)] if isinstance(cur, list) else cur[part]
    return cur


def fmt(v, spec: str | None) -> str:
    if spec in ("pct0", "pct1"):
        return f"{v * 100:.{int(spec[-1])}f}"
    if spec == "pts1":
        return f"{v * 100:.1f}"
    if spec:
        return format(v, spec)
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return f"{v:g}" if abs(v) >= 1 and v == int(v) else f"{v:.4g}"
    return str(v)


USED: list[tuple[str, str, str]] = []  # (key, spec, rendered)


def resolve(expr: str) -> str:
    expr = expr.strip()
    if expr.startswith("table:"):
        return TABLES[expr.split(":", 1)[1]]()
    if expr.startswith("text:"):
        return TEXTS[expr.split(":", 1)[1]]()
    path, _, spec = expr.partition("|")
    if path.startswith("names:"):
        v = lookup(path[6:])
        v = [v] if isinstance(v, str) else v
        out = join([pretty(x) for x in v])
    else:
        v = lookup(path)
        if v is None:
            raise KeyError(f"{path} is null")
        out = fmt(v, spec or None)
    USED.append((path, spec, out))
    return out


# ---------------------------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------------------------
def rcell(r: dict | None, with_ci: bool = False) -> str:
    if r is None:
        return "-"
    flag = "‡" if r.get("preliminary") else ""
    base = (">75" if r["never"] else f"{r['median']:g}") + f" ({r['converged']}/{r['games']}){flag}"
    if with_ci and r.get("lo") is not None and r.get("hi") is not None:
        lo_s = ">75" if r["lo"] >= 76 else f"{round(r['lo'], 1):g}"
        hi_s = ">75" if r["hi"] >= 76 else f"{round(r['hi'], 1):g}"
        if not (r["never"] and r["lo"] >= 76 and r["hi"] >= 76):
            return f"{base} [{lo_s},{hi_s}]"
    return base


def cmcell(c: dict | None, with_ci: bool = False) -> str:
    if c is None:
        return "-"
    flag = "‡" if c.get("preliminary") else ""
    if c["value"] is None:
        return f">{c['above']:.2f} ({c['games']}){flag}"
    base = f"{c['value']:.2f}"
    if with_ci and c.get("lo") is not None and c.get("hi") is not None:
        base += f" [{c['lo']:.2f},{c['hi']:.2f}]"
    return f"{base} ({c['games']}){flag}"


def table_appendix() -> str:
    head = (
        "| Agent | Next, TP | P(top) 5/6/7 | 2015 N=24 | 2015 N=48 | 2015 N=96 | 2018 N=24 | 2018 N=48 | 2018 N=96 | Crit. mass, paper | Crit. mass, 2018 |\n"
        "|:----------------|-----:|---------:|----------:|----------:|----------:|----------:|----------:|----------:|-------:|-------:|\n"
    )
    rows = []
    hum = N["people"]
    rows.append(
        f"| People | - | {hum['p_top5']:.2f}/{hum['p_top6']:.2f}/{hum['p_top7']:.2f} | "
        f"{hum['band_rounds_lo']:g} to {hum['band_rounds_hi']:g}§ | same | same | - | - | - | "
        f"{hum['band_cm_lo']:.2f} to {hum['band_cm_hi']:.2f}§ | - |"
    )
    for key, name in (
        ("optimize", "Optimize"),
        ("imitate", "Imitate"),
        ("luce", "Luce"),
        ("threshold", "Threshold (TP)"),
    ):
        r = N["rules"][key]
        pt = "-" if key in ("imitate", "luce") else "/".join(f"{x:.2f}" for x in r["p_top"])
        if key == "luce":
            pt = "/".join(f"{x:.2f}" for x in N["rules"]["threshold"]["p_top"])
        if key == "optimize":
            nx = f"{N['rules']['threshold']['next_tp']:.3f}"
        else:
            nx = f"{r['next_tp']:.3f}" if "next_tp" in r else "-"
        rows.append(
            f"| {name} | {nx} | {pt} | "
            + " | ".join(
                rcell(r[f"rounds_{s}_{n}"]) for s in ("2015", "2018") for n in (24, 48, 96)
            )
            + f" | {r['cm_paper']:.2f} | {r['cm_2018']:.2f} |"
        )
    for key in N["cell_order"]:
        c = N["cells"][key]
        nm = pretty(c["label"]).replace(" (memory prompt)", "").replace(" (history prompt)", "")
        mark = ("*" if c["label"] == "sonnet-5-5" else "") + (
            "†"
            if c["replay_counts"] and c["replay_counts"]["rows"] < N["design"]["replay_rows"]
            else ""
        )
        nx = "-" if c["next_tp"] is None else f"{c['next_tp']:.3f}"
        pt = "-" if c["p_top"] is None else "/".join(f"{x:.2f}" for x in c["p_top"])
        c2 = c["cm_2018"]
        c2s = "-" if c2 is None else cmcell(c2, with_ci=False)
        rows.append(
            f"| {nm}{mark}, {c['prompt']} | {nx} | {pt} | "
            + " | ".join(
                rcell(c[f"rounds_{s}_{n}"]) for s in ("2015", "2018") for n in (24, 48, 96)
            )
            + f" | {cmcell(c['cm_paper'], with_ci=False)} | {c2s} |"
        )
    return head + "\n".join(rows) + "\n"


def table_intervals() -> str:
    """95% bootstrap intervals for rounds and critical mass (all model-prompt cells)."""
    head = (
        "| Agent | 2015 N=24 | 2015 N=48 | 2015 N=96 | 2018 N=24 | 2018 N=48 | 2018 N=96 | Crit. mass, paper | Crit. mass, 2018 |\n"
        "|:----------------|----------:|----------:|----------:|----------:|----------:|----------:|-------:|-------:|\n"
    )

    def rci(r: dict | None) -> str:
        if r is None:
            return "-"
        flag = "‡" if r.get("preliminary") else ""
        if r.get("lo") is None or r.get("hi") is None:
            return "-"
        lo_s = ">75" if r["lo"] >= 76 else f"{round(r['lo'], 1):g}"
        hi_s = ">75" if r["hi"] >= 76 else f"{round(r['hi'], 1):g}"
        return f"[{lo_s}, {hi_s}]{flag}"

    def cmci(c: dict | None) -> str:
        if c is None:
            return "-"
        flag = "‡" if c.get("preliminary") else ""
        if c["value"] is None or c.get("lo") is None or c.get("hi") is None:
            return f"n/a{flag}"
        return f"[{c['lo']:.2f}, {c['hi']:.2f}]{flag}"

    rows = []
    for key in N["cell_order"]:
        c = N["cells"][key]
        nm = pretty(c["label"]).replace(" (memory prompt)", "").replace(" (history prompt)", "")
        mark = "*" if c["label"] == "sonnet-5-5" else ""
        rows.append(
            f"| {nm}{mark}, {c['prompt']} | "
            + " | ".join(rci(c[f"rounds_{s}_{n}"]) for s in ("2015", "2018") for n in (24, 48, 96))
            + f" | {cmci(c['cm_paper'])} | {cmci(c['cm_2018'])} |"
        )
    return head + "\n".join(rows) + "\n"


def table_robustness() -> str:
    """Critical-mass robustness checks on GPT-6 Luna (no reasoning)."""
    names = {
        "paraphrase": "Paraphrase (no label)",
        "paraphrase-label": "Paraphrase + label",
        "names": "Neutral pseudo-names",
        "temp0": "Temperature 0",
        "temp0.5": "Temperature 0.5",
    }
    head = (
        "| Variant | Prompt | Base/Var | Strict diff. | Majority diff. | Tipping (strict) | Tipping (majority) |\n"
        "|:----------------------|:-------|:--------:|-------------------:|-------------------:|---------------------:|---------------------:|\n"
    )
    rows = [
        f"| {names.get(r['variant'], r['variant'])} | {r['prompt']} | {r['games']} | {r['strict_diff']} | {r['maj_diff']} | {r['tip_strict']} | {r['tip_maj']} |"
        for r in N["robustness"]["cm_rows"]
    ]
    return head + "\n".join(rows) + "\n"


def table_models() -> str:
    """Exact provider model ids and UTC run dates from the ledgers."""
    head = (
        "| Model | Provider | Model id at provider | Run dates (UTC) |\n"
        "|:------|:---------|:---------------------|:----------------|\n"
    )
    rows = [
        f"| {m['name']} | {m['provider']} | `{m['api_id']}` | {m['dates_utc']} |"
        for m in N["reproducibility"]["models"]
    ]
    return head + "\n".join(rows) + "\n"


def table_summary() -> str:
    d = N["derived"]
    R = N["rules"]
    hum = N["people"]

    def f_r(x: float) -> str:
        return ">75" if x >= 76 else f"{x:g}"

    head = (
        "| | Next choice, TP rows | P(top name) at 5/6/7 slots | Rounds, 2015 N=24 | N=48 | N=96 | Critical mass, N=24 |\n"
        "|:--|--:|--:|--:|--:|--:|--:|\n"
    )
    rows = [
        f"| People | - | {hum['p_top5']:.2f}/{hum['p_top6']:.2f}/{hum['p_top7']:.2f} | {hum['band_rounds_lo']:g} to {hum['band_rounds_hi']:g}§ | same | same | {hum['band_cm_lo']:.2f} to {hum['band_cm_hi']:.2f}§ |",
    ]
    for key, name in (("optimize", "Optimize"), ("threshold", "Threshold (TP)")):
        r = R[key]
        rows.append(
            f"| {name} | {R['threshold']['next_tp']:.3f} | "
            + "/".join(f"{x:.2f}" for x in r["p_top"])
            + " | "
            + " | ".join(rcell(r[f"rounds_2015_{n}"]).split(" (")[0] for n in (24, 48, 96))
            + f" | {r['cm_paper']:.2f} |"
        )
    for prompt, label in (("memory", "Memory-prompt models"), ("history", "History-prompt models")):
        rows.append(
            f"| {label}, median and range of models | {d[f'next_tp_{prompt}_median']:.3f} ({d[f'next_tp_{prompt}_min']:.2f} to {d[f'next_tp_{prompt}_max']:.2f}) | "
            + "/".join(f"{d[f'p_top_{prompt}_median_{k}']:.2f}" for k in (5, 6, 7))
            + " | "
            + " | ".join(
                f"{f_r(d[f'conv_{prompt}_2015_{n}_median'])} ({f_r(d[f'conv_{prompt}_2015_{n}_min'])} to {f_r(d[f'conv_{prompt}_2015_{n}_max'])})"
                for n in (24, 48, 96)
            )
            + f" | {d[f'cm_{prompt}_paper_median']:.2f} ({d[f'cm_{prompt}_paper_min']:.2f} to {d[f'cm_{prompt}_paper_max']:.2f}), "
            f"{d[f'cm_{prompt}_paper_reached_n']} of {d[f'cm_{prompt}_cells_n']} flip |"
        )
    return head + "\n".join(rows) + "\n"


def text_subsets() -> str:
    """The models replayed on a subset of the recorded rows, with their row counts."""
    out = []
    for lab in N["design"]["replay_subset_models"]:
        per = {
            p: N["cells"][f"{lab}/{p}"]["replay_counts"]["rows"]
            for p in ("memory", "history")
            if f"{lab}/{p}" in N["cells"]
        }
        per = {p: r for p, r in per.items() if r < N["design"]["replay_rows"]}
        if set(per) == {"memory"}:
            out.append(f"{pretty(lab)} ({per['memory']:,} rows, memory prompt only)")
        else:
            out.append(
                f"{pretty(lab)} ({per['memory']:,} rows with the memory prompt, {per['history']:,} with the history prompt)"
            )
    return join(out)


TABLES = {
    "summary": table_summary,
    "appendix": table_appendix,
    "intervals": table_intervals,
    "robustness": table_robustness,
    "models": table_models,
}
TEXTS = {"subsets": text_subsets}


# ---------------------------------------------------------------------------------------------
def main() -> None:
    tpl = (PAPER / "paper.template.md").read_text()
    out = PH.sub(lambda m: resolve(m.group(1)), tpl)
    (PAPER / "paper.md").write_text(out)

    # CLAIMS.md: every sentence that holds a placeholder (tables excluded)
    lines = [
        "# Claims and where each number comes from",
        "",
        "Generated by `paper/build.py` from `paper/paper.template.md` and `paper/numbers.json`. Each entry is a",
        "sentence of the paper with the `numbers.json` key (path separator `:`) and value behind every number in it.",
        "`numbers.json` is written by `paper/make_numbers.py`, which recomputes the rounds, the critical-mass",
        "crossings and the one-round game counts from the raw game files and stops if they differ from",
        "`summary_table.json`. Keys under `derived` leave out Claude Sonnet 5.5 (owner decision, 2 Dec);",
        "`derived_with_sonnet` has the same keys with it in. Keys under `qa` are figures audited in",
        "`results/QA_2026-12-02.md` (checked to be present there, not recomputed).",
        "",
    ]
    n_claims = 0
    for para in re.split(r"\n\s*\n", tpl):
        if para.lstrip().startswith(("|", "```")) or "{{table:" in para:
            continue
        for sent in re.split(r"(?<=[.?!])\s+(?=[A-Z\[(*\"])", para.replace("\n", " ")):
            keys = PH.findall(sent)
            if not keys:
                continue
            n_claims += 1
            rendered = PH.sub(
                lambda m: resolve(m.group(1)) if not m.group(1).startswith("table:") else "", sent
            )
            lines.append(f"{n_claims}. {rendered.strip()}")
            for k in keys:
                path, _, spec = k.strip().partition("|")
                if path.startswith("names:"):
                    lines.append(f"   - `{path}` = {pretty_list(path)}")
                elif path.startswith("text:"):
                    lines.append(
                        f"   - `{path}` = generated from `cells:<label>/<prompt>:replay_counts:rows` (see `text_subsets` in build.py)"
                    )
                else:
                    lines.append(
                        f"   - `{path}`{' (' + spec + ')' if spec else ''} = {lookup(path)!r}"
                    )
            lines.append("")
    manual = PAPER / "claims_manual.md"
    if manual.exists():
        lines += ["", manual.read_text().rstrip(), ""]
    (PAPER / "CLAIMS.md").write_text("\n".join(lines) + "\n")

    # numeric literals left in the template outside placeholders (design constants should be the only ones)
    stripped = PH.sub("", tpl)
    stripped = re.sub(r"```.*?```", "", stripped, flags=re.S)
    stripped = re.sub(r"^---.*?^---", "", stripped, flags=re.S | re.M)
    stripped = re.sub(r"\[@[^\]]*\]|@\w+", "", stripped)
    lit = sorted(set(re.findall(r"(?<![\w.])\d[\d,.]*(?:%|\b)", stripped)))
    print(
        f"paper.md written ({len(out.split())} words); CLAIMS.md: {n_claims} sentences with generated numbers"
    )
    print(
        "numeric literals left in the template (check each is a design constant, a year or a label):"
    )
    print("  " + " ".join(lit))

    if "--no-pdf" not in sys.argv:
        cmd = [
            "pandoc",
            "paper.md",
            "--from",
            "markdown+pipe_tables+implicit_figures",
            "--pdf-engine=tectonic",
            "--citeproc",
            "--bibliography",
            "refs.bib",
            "-o",
            "paper.pdf",
            "-H",
            "header.tex",
        ]
        r = subprocess.run(cmd, cwd=PAPER, capture_output=True, text=True)
        print(r.stdout[-1500:], r.stderr[-3000:])
        assert r.returncode == 0, "pandoc failed"
        print("paper.pdf built")


def pretty_list(path: str) -> str:
    v = lookup(path[6:])
    return json.dumps([pretty(x) for x in ([v] if isinstance(v, str) else v)])


if __name__ == "__main__":
    main()
