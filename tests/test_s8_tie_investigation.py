"""The tie rules of scripts/s8_tie_investigation.py and a tiny end-to-end run."""

import importlib.util
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("s8tie", ROOT / "scripts" / "s8_tie_investigation.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def agent(tie):
    a = mod.TieAgent(12, tie)
    a.memory[:] = ["c", "b", "b", "a", "a", "c"]  # newest first; a, b, c all appear twice
    return a


def test_tie_rules_pick_the_expected_name():
    rng = random.Random(0)
    assert agent("recent").choose(rng) == "c"  # the name with the newest copy
    assert agent("oldest").choose(rng) == "a"
    assert agent("alpha").choose(rng) == "a"
    assert {agent("random").choose(rng) for _ in range(200)} == {"a", "b", "c"}


def test_task_reports_ties_and_the_published_mean():
    r = mod.task(("t", "random", 12, 10, 2, 24, 20))
    assert r["n_converged"] == 20 and r["published_mean"] == 14.44
    assert 0 < r["tie_share_of_choices"] < 1 and r["mean_if_counted_from_0"] == round(
        r["mean_rounds"] - 1, 2
    )
