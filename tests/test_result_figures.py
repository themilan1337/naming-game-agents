"""Helpers of scripts/make_result_figures.py on tiny synthetic data (no files, no network)."""

import importlib.util
import json
from pathlib import Path

import pytest

from namegame.empirical import Observation

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("mpf", ROOT / "scripts" / "make_result_figures.py")
mpf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mpf)


def obs(round_, name, memory, pred=None):
    predicted = dict.fromkeys(("threshold", "imitate", "optimize_recent_tie", "luce"), pred)
    return Observation("g", "CB2015", round_, name, False, predicted, {"luce": 0.25}, memory, ())


def test_top3_other_counts_slots_outside_the_three_most_frequent_names():
    share, top3 = mpf.top3_other(("a", "a", "b", "b", "c", "d"))
    assert top3 == ["a", "b", "c"] and share == pytest.approx(1 / 6)


def test_panel_b_people_and_model_share_outside_the_top_three():
    o = [obs(2, "z", ("a", "a", "b", "b", "c", "d")), obs(2, "a", ("a", "a", "b", "b", "c", "d"))]
    rows = [
        {"probs": json.dumps({"a": 0.5, "b": 0.3, "d": 0.2})},
        {"probs": json.dumps({"a": 1.0})},
    ]
    pts = mpf.panel_b_points(o, {"m": rows})
    people = next(p for p in pts if p["agent"] == "people" and p["round"] == 2)
    model = next(p for p in pts if p["agent"] == "m" and p["round"] == 2)
    assert people["name_said"] == 0.5 and people["memory_slots"] == pytest.approx(1 / 6)
    assert model["name_said"] == pytest.approx(0.1)  # (1 - 0.8 + 0.0) / 2, "d" is outside the top 3


def test_panel_b_skips_empty_json_probs():
    o = [obs(2, "z", ("a", "a", "b", "b", "c", "d"))]
    rows = [{"probs": "{}"}]
    pts = mpf.panel_b_points(o, {"m": rows})
    assert not [p for p in pts if p["agent"] == "m"]


def test_rule_accuracy_by_round_uses_only_deterministic_rows():
    o = [obs(13, "a", ("a",), "a"), obs(13, "b", ("a",), "a"), obs(13, "b", ("a",), None)]
    assert mpf.rule_accuracy_by_round(o, "threshold", [13, 14]) == [
        0.5,
        pytest.approx(float("nan"), nan_ok=True),
    ]
    assert mpf.rule_accuracy_by_round(o, "luce", [13]) == [0.25]
