# ruff: noqa: E501
"""Appendix table of the Modal runs (GLM 4.7 Flash and Llama 3.1 8B, history prompt) from the raw game files.

These runs are another stack (other weights build, sampler defaults, chat template; see
results/MODAL_COMPLETION_2026-12-02.md), so they never enter summary_table.*: the page shows them in an
appendix. One line per unit key is kept (the first). The DeepSeek V4.1 Flash history run was cancelled
(owner decision of 2 Dec 2026, no paid Modal API): the appendix says "not run".

    uv run python scripts/make_modal_appendix.py   # writes results/three_experiments/appendix_modal.json
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "results/three_experiments/llm_modal"
OUT = ROOT / "results/three_experiments/appendix_modal.json"
RUNS = [
    ("glm-4.7-flash-modal", "GLM 4.7 Flash (no thinking), history prompt"),
    ("llama-3.1-8b-fp8-modal", "Llama 3.1 8B fp8, history prompt"),
]


def units(path: Path) -> list[dict]:
    seen, rows = set(), []
    for line in path.read_text().splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec["unit"] in seen:
            continue
        seen.add(rec["unit"])
        rows += [r for r in rec["rows"] if str(r["temperature"]) in ("1", "1.0")]
    return rows


def build() -> dict:
    out = []
    for label, pretty in RUNS:
        conv = defaultdict(lambda: [0, 0])  # (set, n) -> [games, converged]
        for r in units(DIR / f"conv_{label}-history.jsonl"):
            cell = conv[(r["set"], int(r["n"]))]
            cell[0] += 1
            cell[1] += r["converged_round"] != ""
        cmf = DIR / f"cm_{label}-history.jsonl"
        cm_game_ids: set[int] = set()
        cm_runs = flips = 0
        for r in units(cmf) if cmf.exists() else []:
            if r["k_committed"] > 0:
                cm_game_ids.add(int(r["game"]))
                cm_runs += 1
                flips += int(r["flipped"])
        out.append(
            {
                "label": label,
                "name": pretty,
                "conv": [
                    {"set": s, "n": n, "games": g, "converged": c}
                    for (s, n), (g, c) in sorted(conv.items())
                ],
                "critical_mass_games": len(cm_game_ids),
                "critical_mass_runs": cm_runs,
                "critical_mass_flipped": flips,
            }
        )
    return {
        "note": "Modal runs, outside the main table. converged = games whose converged_round is set.",
        "runs": out,
        "deepseek_v4_1_flash_history": "not run",
    }


if __name__ == "__main__":
    data = build()
    OUT.write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(data, indent=2))
