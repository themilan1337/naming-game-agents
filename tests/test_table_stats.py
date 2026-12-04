# ruff: noqa: E501
"""Thin-cell flag and bootstrap intervals of the summary table (offline, synthetic games)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import table_stats as ts  # noqa: E402


def test_thin_cell_flag_at_7_and_8_games():
    assert ts.THIN_GAMES == 8
    assert ts.is_preliminary(0) and ts.is_preliminary(1)
    assert ts.is_preliminary(7)
    assert not ts.is_preliminary(8)
    assert not ts.is_preliminary(2000)


def test_76_rule_for_games_that_did_not_converge():
    v = ts.round_values([14, "", None, 30])
    assert v.tolist() == [14, ts.CAP, ts.CAP, 30]
    assert ts.CAP == 76
    # three of four games never converged: the median is the cap, as the table prints ">75"
    r = ts.rounds_interval([20, "", "", ""], seed=0)
    assert r["median"] == 76 and r["n_converged"] == 1 and r["n_games"] == 4


def test_median_interval_is_deterministic_for_a_seed():
    games = [13, 15, 14, 30, 22, 18, 17, 40, 25, 16, 19, 21]
    a = ts.rounds_interval(games, seed=3)
    b = ts.rounds_interval(games, seed=3)
    assert a == b
    assert a["lo"] <= a["median"] <= a["hi"]
    assert a["n_boot"] == 2000 and a["seed"] == 3


def test_median_interval_uses_the_same_draws_as_the_item_tables():
    """The convention of scripts/analyze_sims.median_ci: 2,000 resamples, seed 0, nearest 2.5 / 97.5."""
    x = np.array([13, 15, 14, 30, 22, 18, 17, 40, 25, 76])
    rng = np.random.default_rng(0)
    meds = np.median(x[rng.integers(0, len(x), size=(2000, len(x)))], axis=1)
    lo, hi = np.quantile(meds, [0.025, 0.975], method="nearest")
    r = ts.rounds_interval(x.tolist())
    assert (r["lo"], r["hi"]) == (float(lo), float(hi))
    # Discrete round medians must stay exact integers or half-integers (no quantile interpolation artifact)
    assert abs(r["lo"] * 2 - round(r["lo"] * 2)) < 1e-12
    assert abs(r["hi"] * 2 - round(r["hi"] * 2)) < 1e-12


def test_thin_flag_travels_with_the_interval():
    assert ts.rounds_interval([10] * 7)["preliminary"] is True
    assert ts.rounds_interval([10] * 8)["preliminary"] is False
    assert ts.rounds_interval([10] * 7)["lo"] == ts.rounds_interval([10] * 7)["hi"] == 10


def _line(unit: str, rows: list[dict]) -> str:
    return json.dumps({"unit": unit, "rows": rows})


def test_first_line_per_unit_key_wins(tmp_path):
    f = tmp_path / "conv_x-memory.jsonl"
    f.write_text(
        "\n".join(
            [
                _line("u1", [{"total_round": 20}]),
                _line("u2", [{"total_round": 30}]),
                _line("u1", [{"total_round": 99}]),  # a game played twice: ignored
            ]
        )
        + "\n"
    )
    g = tmp_path / "conv_y-memory.jsonl"
    g.write_text(
        _line("u2", [{"total_round": 77}]) + "\n" + _line("u3", [{"total_round": 5}]) + "\n"
    )
    rows = ts.first_rows(tmp_path, "conv")
    assert [r["total_round"] for r in rows] == [20, 30, 5]


def _tip_rows(game: int, shares: dict[float, float], agent="m", prompt="memory", n=24, temp=1.0):
    return [
        {"agent": agent, "prompt": prompt, "N": n, "temperature": temp, "game": game,
         "fraction": fr, "final_new_share": sh}
        for fr, sh in shares.items()
    ]  # fmt: skip


def test_critical_mass_paper_design_point_estimate_and_deterministic_interval():
    fracs = [0.1, 0.2, 0.3, 0.4]
    rows = []
    rng = np.random.default_rng(1)
    for g in range(20):
        # the share of learners on the new name rises with the committed fraction; noise per game
        rows += _tip_rows(
            g, {f: float(np.clip(f * 2 + rng.normal(0, 0.1) - 0.1, 0, 1)) for f in fracs}
        )
    a = ts.critical_mass_paper(rows)[("m", "memory")]
    b = ts.critical_mass_paper(rows)[("m", "memory")]
    assert a == b  # seeded
    other = ts.critical_mass_paper(rows, seed=5)[("m", "memory")]
    assert (other["lo"], other["hi"]) != (
        a["lo"],
        a["hi"],
    )  # a continuous statistic: the seed matters
    assert a["n_games"] == 20 and a["preliminary"] is False
    assert a["lo"] <= a["value"] <= a["hi"]
    assert 0.2 < a["value"] < 0.4
    assert a["share_with_crossing"] > 0.9


def test_critical_mass_ignores_other_designs_and_temperatures_and_flags_thin_cells():
    rows = _tip_rows(0, {0.1: 0.0, 0.2: 1.0})
    rows += _tip_rows(1, {0.1: 0.0, 0.2: 1.0}, n=48)  # not the paper design
    rows += _tip_rows(2, {0.1: 0.0, 0.2: 1.0}, temp=0.0)  # not temperature 1
    out = ts.critical_mass_paper(rows)[("m", "memory")]
    assert out["n_games"] == 1 and out["preliminary"] is True
    assert out["value"] == pytest.approx(0.15)


def test_critical_mass_not_reached_has_no_value():
    rows = []
    for g in range(10):
        rows += _tip_rows(g, {0.1: 0.0, 0.2: 0.0, 0.3: 0.1})
    out = ts.critical_mass_paper(rows)[("m", "memory")]
    assert out["value"] is None and out["n_games"] == 10
    assert out["lo"] is None and out["hi"] is None  # no resample crosses 0.5


def test_critical_mass_undefined_or_partial_crossing_emits_no_finite_ci():
    # Point estimate stays below 0.5 (mean 0.4 at 0.3) even though some bootstrap resamples cross 0.5.
    rows = []
    for g in range(10):
        rows += _tip_rows(g, {0.1: 0.0, 0.2: 0.0, 0.3: 1.0 if g < 4 else 0.0})
    out = ts.critical_mass_paper(rows)[("m", "memory")]
    assert out["value"] is None
    assert out["share_with_crossing"] > 0.05
    assert out["lo"] is None and out["hi"] is None
    # Point estimate crosses 0.5 (mean 0.6 at 0.3) but fewer than 95% of resamples cross 0.5.
    rows2 = []
    for g in range(10):
        rows2 += _tip_rows(g, {0.1: 0.0, 0.2: 0.0, 0.3: 1.0 if g < 6 else 0.0})
    out2 = ts.critical_mass_paper(rows2)[("m", "memory")]
    assert out2["value"] is not None
    assert out2["share_with_crossing"] < 0.95
    assert out2["lo"] is None and out2["hi"] is None


def test_critical_mass_game_count_is_the_most_complete_fraction_and_min_is_kept():
    rows = _tip_rows(0, {0.1: 0.0, 0.2: 1.0}) + _tip_rows(1, {0.1: 0.0})
    out = ts.critical_mass_paper(rows)[("m", "memory")]
    assert out["n_games"] == 2 and out["n_games_min"] == 1


def test_critical_mass_crossing_rule_matches_analyze_sims():
    pytest.importorskip("matplotlib")
    import analyze_sims

    assert analyze_sims.CAP == ts.CAP
    for xs, ys in (
        ([0.1, 0.2, 0.3], [0.0, 0.4, 0.9]),
        ([0.1, 0.2], [0.6, 0.9]),
        ([0.1, 0.2], [0.0, 0.1]),
    ):
        assert ts.crossing(xs, ys) == analyze_sims.crossing(xs, ys, 0.5)


def test_cell_record_for_a_two_interval_pair():
    rec = ts.cell_record("m", "memory", "rounds", "2015", 24, "Rounds, 2015 N=24",
                         ts.rounds_interval([10] * 9 + [""]))  # fmt: skip
    assert rec["preliminary"] is False and rec["n_games"] == 10 and rec["test"] == "rounds"
    assert rec["estimate"] == 10 and rec["lo"] == 10 and rec["hi"] == 10
    assert rec["column"] == "Rounds, 2015 N=24" and rec["interval"] == ts.METHOD
