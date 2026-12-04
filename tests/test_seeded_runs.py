"""scripts/seeded_runs.py with rule agents on a synthetic seed bank (no network, no data file)."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("seeded_runs", ROOT / "scripts" / "seeded_runs.py")
sr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sr)

# 30 players who all heard and wrote "anna" in their first 12 rounds: every agent starts converged
sr._BANKS["2015"] = {"CB2015-1": [[("anna", "anna")] * 12] * 30}
sr._BANKS["2018"] = {"CBBB2018-1": [[("anna", "anna")] * 12] * 30}


def test_k_grid_covers_the_critical_range_and_includes_zero():
    ks = sr.k_grid(18)
    assert ks[0] == 0 and 6 in ks and max(ks) <= 18 * 0.45 / 0.55 + 1
    assert ks == sorted(set(ks))


def test_convergence_unit_counts_rounds_after_the_seeds():
    t = {"agent": "optimize", "set": "2015", "n": 24, "game": 0, "max_rounds": 10}
    r = sr.convergence_unit(t)
    assert r["converged_round"] == 1 and r["total_round"] == 13 and r["rounds_played"] == 1
    assert r["seed_games"] == "1"


def test_critmass_unit_one_row_per_k_and_flip_needs_many_committed():
    t = {"agent": "optimize", "set": "2018", "learners": 18, "game": 0, "ks": [0, 2, 12],
         "max_rounds": 10, "post_rounds": 30}  # fmt: skip
    rows = sr.critmass_unit(t)
    assert [r["k_committed"] for r in rows] == [0, 2, 12]
    assert (
        rows[0]["flipped"] == 0 and rows[1]["flipped"] == 0
    )  # 2 of 20 cannot move 18 full memories
    assert rows[2]["flipped"] == 1 and rows[2]["new_name"] != rows[2]["old_name"] == "anna"
    assert rows[2]["fraction"] == round(12 / 30, 4)


def test_tipping_unit_is_the_papers_design_without_human_seeds():
    t = {"agent": "optimize", "N": 24, "game": 0, "ks": [0, 12], "post_rounds": 30}
    rows = sr.tipping_unit(t)
    assert [r["k_committed"] for r in rows] == [0, 12] and rows[0]["fraction"] == 0.0
    assert rows[0]["flipped"] == 0 and rows[0]["final_new_share"] == 0.0
    assert rows[1]["flipped"] == 1 and rows[1]["fraction"] == 0.5  # half the network committed
