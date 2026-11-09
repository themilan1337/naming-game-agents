"""scripts/analyze_sims.py: tipping-point interpolation, Wilson interval, flip measures."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("analyze_sims", ROOT / "scripts" / "analyze_sims.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_crossing_interpolates_between_grid_points():
    assert mod.crossing([0.1, 0.2, 0.3], [0.0, 0.25, 0.75]) == pytest.approx(0.25)
    assert mod.crossing([0.1, 0.2], [0.0, 0.2]) is None
    assert mod.crossing([0.1, 0.2], [0.6, 0.9]) == 0.1


def test_wilson_interval_contains_the_rate():
    lo, hi = mod.wilson(5, 10)
    assert lo < 0.5 < hi and lo >= 0 and hi <= 1
    assert mod.wilson(0, 0)[0] != mod.wilson(0, 0)[0]  # nan


def test_flip_measures_strict_and_majority_at_the_horizon():
    def row(flip_round, traj):
        return {"flip_round": flip_round, "new_share_by_round": json.dumps(traj)}

    rows = [
        row("12", [0.1] * 12),  # flipped and stopped early
        row("", [0.2] * 39 + [0.7]),  # majority at round 40, never within 2 of all
        row("", [0.2] * 40),
        row("55", [0.2] * 40),  # strict flip came after the horizon
    ]
    mod.add_flip_measures(rows)
    assert [(r["strict"], r["majority"]) for r in rows] == [(1, 1), (0, 1), (0, 0), (0, 0)]
