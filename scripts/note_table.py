# ruff: noqa: E501
"""Compact table of NOTE.md, rewritten between the <!-- table:start --> and <!-- table:end --> markers
from results/three_experiments/summary_table.json (one row per model, both prompts side by side).

    uv run python scripts/note_table.py          # rewrite the table in NOTE.md
    tests/test_docs.py fails when the table in NOTE.md differs from this output.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "results/three_experiments/summary_table.json"
NOTE = ROOT / "NOTE.md"
N_NON_MODEL_ROWS = 5


def median(cell: str) -> str:
    m = re.match(r">?[\d.]+", cell)
    return m[0] if m else "-"


def rounds(row: list[str]) -> str:
    return " / ".join(median(c) for c in row[4:7])


def build() -> str:
    table = json.loads(TABLE.read_text())
    rows = table["rows"]
    cols = table["columns"]
    name_to_label = {m["name"]: m["label"] for m in table["models"]}
    prelim = {
        (r["agent"], r["prompt"], r["column"])
        for r in table["cell_stats"]
        if r["preliminary"] and r["prompt"]
    }

    def fmt_cell(row: list[str], idx: int, label: str, prompt: str) -> str:
        val = median(row[idx])
        if val == "-":
            return "-"
        return f"{val}‡" if (label, prompt, cols[idx]) in prelim else val

    def fmt_rounds(row: list[str], label: str, prompt: str) -> str:
        return " / ".join(fmt_cell(row, idx, label, prompt) for idx in (4, 5, 6))

    head = [
        "| Agent | Rounds 2015, N = 24 / 48 / 96, memory | history | Critical mass, memory | history |",
        "|---|---|---|---|---|",
    ]
    out = []
    for r in rows[:N_NON_MODEL_ROWS]:
        if r[0].startswith("People"):
            out.append(f"| People | {r[4].replace('*', '')} | | 0.20 to 0.25 | |")
        else:
            out.append(f"| {r[0]} (rule agent) | {rounds(r)} | | {median(r[10])} | |")
    pairs: dict[str, dict[str, list[str]]] = {}
    for r in rows[N_NON_MODEL_ROWS:]:
        name, _, prompt = r[0].rpartition(", ")
        pairs.setdefault(name, {})[prompt.removesuffix(" prompt")] = r
    for name, p in pairs.items():
        label = name_to_label[name]
        mem, hist = p.get("memory"), p.get("history")
        cells = [
            fmt_rounds(mem, label, "memory") if mem else "-",
            fmt_rounds(hist, label, "history") if hist and hist[4] != "-" else "-",
            fmt_cell(mem, 10, label, "memory") if mem else "-",
            fmt_cell(hist, 10, label, "history") if hist and hist[10] != "-" else "-",
        ]
        mark = "*" if name.startswith("Claude Sonnet 5.5") else ""
        out.append(f"| {name}{mark} | " + " | ".join(cells) + " |")
    return "\n".join([*head, *out])


def main() -> None:
    text = NOTE.read_text()
    new = re.sub(
        r"(<!-- table:start -->\n).*?(<!-- table:end -->)",
        lambda m: m[1] + build() + "\n" + m[2],
        text,
        flags=re.S,
    )
    NOTE.write_text(new)


if __name__ == "__main__":
    main()
