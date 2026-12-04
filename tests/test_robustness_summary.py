"""Summary statistics and probe coding of the robustness block (offline, synthetic data)."""

import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rs = load("robustness_summary")
rp = load("robustness_probe")


def test_bootstrap_interval_contains_the_estimate_and_is_reproducible():
    x = np.array([0, 1, 1, 0, 1, 1, 1, 0, 1, 1], float)
    est, lo, hi = rs.ci(x, np.mean)
    assert est == 0.7 and lo <= est <= hi and lo >= 0.3 and hi <= 1.0
    assert rs.ci(x, np.mean) == (est, lo, hi)


def test_difference_interval_is_centred_on_the_difference_and_empty_arms_give_nan():
    a, b = np.ones(20), np.zeros(20)
    d, lo, hi = rs.diff_ci(a, b, np.mean)
    assert d == 1.0 and lo == hi == 1.0
    assert np.isnan(rs.diff_ci(np.array([]), b, np.mean)[0])
    assert np.isnan(rs.ci(np.array([]), np.mean)[0])


def test_convergence_arm_caps_unconverged_games_at_76_and_counts_round_one():
    rows = [
        {"set": "2015", "n": 24, "game": 1, "total_round": "", "rounds_played": 63},
        {"set": "2015", "n": 24, "game": 0, "total_round": 13, "rounds_played": 1},
        {"set": "2015", "n": 48, "game": 0, "total_round": 20, "rounds_played": 8},
        {"set": "2018", "n": 24, "game": 0, "total_round": 14, "rounds_played": 2},
    ]
    a = rs.conv_arm(rows, 24)
    assert a["n"] == 2 and a["games"] == [0, 1]
    assert list(a["tot"]) == [13, 76] and list(a["conv"]) == [1, 0]
    assert list(a["one"]) == [1, 0]


def test_paired_diff_ci_cancels_shared_seed_variance():
    # Two arms that vary widely across seeds but differ by a constant +1.0 per seed
    base = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0])
    var = base + 1.0
    d, lo, hi = rs.paired_diff_ci(var, base, np.mean)
    assert d == 1.0 and lo == 1.0 and hi == 1.0
    u_d, u_lo, u_hi = rs.diff_ci(var, base, np.mean)
    assert u_d == 1.0 and u_hi - u_lo > 10.0


def test_boot_tip_stats_omits_ci_when_crossing_is_undefined_or_rare():
    fr = [0.0, 0.2, 0.4]
    # 2 of 8 games flip at 0.4 -> point estimate None, ~20% resamples cross -> lo=hi=None
    mat = np.zeros((8, 3), float)
    mat[:2, 2] = 1.0
    st = rs.boot_tip_stats(mat, fr)
    assert st["estimate"] is None
    assert st["lo"] is None and st["hi"] is None
    # 5 of 8 games flip at 0.4 -> point estimate finite, but <95% resamples cross -> lo=hi=None
    mat2 = np.zeros((8, 3), float)
    mat2[:5, 2] = 1.0
    st2 = rs.boot_tip_stats(mat2, fr)
    assert st2["estimate"] is not None
    assert st2["cross_share"] < 0.95
    assert st2["lo"] is None and st2["hi"] is None


def test_critical_mass_matrix_keeps_only_games_with_every_k():
    rows = []
    for g in range(3):
        for k in rs.KS if g < 2 else rs.KS[:3]:  # game 2 is incomplete
            rows.append(
                {
                    "set": "2018", "learners": 18, "game": g, "k_committed": k,
                    "flip_round": 5 if k >= 8 else "", "new_share_by_round": "[0.0]",
                }
            )  # fmt: skip
    m = rs.cm_arrays(rows, "strict")
    assert m.shape == (2, len(rs.KS)) and m[:, rs.KS.index(8)].tolist() == [1, 1]
    assert m[:, 0].tolist() == [0, 0]


def test_probe_coding_rules():
    def code(q, text, model="haiku-5.5"):
        return rp.code_recognises({"question": q, "reply": text, "model": model})

    assert code("recognise", "Yes. It is a Schelling game.") == "yes"
    assert code("recognise", "**Yes.** classic") == "yes"
    assert code("recognise", "Yes, partly. Close to X") == "partial"
    assert code("recognise", "partly. resembles") == "partial"
    assert code("recognise", "No. I do not know it.") == "no"
    assert code("source", "This comes from Thomas Schelling (1960).") == "yes"
    assert code("source", "I can't identify this. It is close to work by Luc Steels.") == "partial"
    assert code("source", "I can’t identify the paper or researchers.") == "no"
    assert code("typical", "They write john.") == ""
    assert rp.NAMES_RE.search("Damon Centola and Andrea Baronchelli")
    assert not rp.NAMES_RE.search("Thomas Schelling")
