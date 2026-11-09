"""Cluster bootstrap: pooled ratio estimate, interval wider when games differ."""

import pytest

from namegame.boot import cluster_ratio


def test_pooled_ratio_and_degenerate_interval():
    est, lo, hi = cluster_ratio(["a", "a", "b", "b"], [1, 1, 1, 1])
    assert est == 1.0 and lo == hi == 1.0


def test_interval_covers_the_estimate_and_is_wider_when_games_differ():
    same = cluster_ratio(list("aabbccdd"), [1, 0, 1, 0, 1, 0, 1, 0], seed=1)
    differ = cluster_ratio(list("aabbccdd"), [1, 1, 1, 1, 0, 0, 0, 0], seed=1)
    for est, lo, hi in (same, differ):
        assert est == pytest.approx(0.5) and lo <= est <= hi
    assert (differ[2] - differ[1]) > (same[2] - same[1])


def test_weighted_ratio_and_empty_input():
    est, _, _ = cluster_ratio([1, 1, 2], [3, 1, 2], [4, 4, 4])  # hits over rows
    assert est == pytest.approx(6 / 12)
    assert cluster_ratio([], [])[0] != cluster_ratio([], [])[0]  # nan
