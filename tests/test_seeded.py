"""Seeding agents from the first rounds of the recorded games (no network, synthetic games)."""

import random

from namegame.agents import ConfederateAgent, make_agent, update_modal_memory
from namegame.empirical import Interaction
from namegame.networks import complete_network
from namegame.seeded import draw_seeds, human_seed_bank, play_seeded, seed_agents


def game(exp_id, source, n_players, n_rounds, confed=()):
    rows = []
    for r in range(1, n_rounds + 1):
        for i in range(0, n_players, 2):
            a, b = f"{exp_id}_{i}", f"{exp_id}_{i + 1}"
            ca, cb = a in confed, b in confed
            rows.append(
                Interaction(exp_id, source, a, r, "mary" if i % 4 else "anna", ca, b, r, "anna", cb)
            )
    return rows


def test_bank_skips_committed_players_na_rounds_and_short_players():
    rows = game("g1", "CB2015", 4, 14, confed={"g1_3"})
    # one "na" answer: that round is not a pair for the two players involved
    rows[0] = Interaction("g1", "CB2015", "g1_0", 1, "na", False, "g1_1", 1, "anna", False)
    bank = human_seed_bank({"g1": rows, "g2": game("g2", "CBBB2018", 2, 14)}, "CB2015")
    assert list(bank) == ["g1"]  # the other source is not in the bank
    assert all(len(p) == 12 for p in bank["g1"]) and len(bank["g1"]) == 3  # g1_3 is committed
    short = human_seed_bank({"g1": game("g1", "CB2015", 4, 11)}, "CB2015")
    assert short["g1"] == []  # 11 valid rounds are not enough


def test_draw_seeds_uses_one_game_of_matching_size_and_fills_seats():
    bank = {
        "small": [[("a", "b")] * 12] * 6,
        "big": [[("c", "d")] * 12] * 24,
    }
    used, seeds = draw_seeds(bank, 24, random.Random(0))
    assert used == ["big"] and len(seeds) == 24
    used, seeds = draw_seeds(bank, 30, random.Random(0))
    assert len(seeds) == 30 and set(used) <= {"small", "big"}
    used, seeds = draw_seeds({"x": [[("a", "b")] * 12] * 3}, 8, random.Random(0))
    assert used == ["x"] and len(seeds) == 8  # missing seats are drawn again


def test_seeding_replays_the_pairs_through_each_rule():
    pairs = [("a", "b"), ("b", "b"), ("c", "b"), ("b", "a")]
    agents = [make_agent(k, 12) for k in ("threshold", "optimize", "imitate")]
    seed_agents(agents, [pairs] * 3)
    mem: list[str] = []
    for own, heard in pairs:
        update_modal_memory(mem, 12, own, heard)
    assert agents[0].memory == mem and agents[1].memory == mem
    assert agents[2].memory == ["a", "b"]  # inventory: "b" heard three times, then "a" is added


def test_play_seeded_converges_at_once_and_detects_a_flip():
    net = complete_network(6)
    rng = random.Random(0)
    agents = [make_agent("optimize", 12, ["x"] * 12) for _ in range(6)]
    run = play_seeded(agents, net, rng, 5)
    assert run.converged_round == 1 and run.n_rounds == 1
    # two committed players against 6 learners that hold "x": committing to "y" flips nobody in
    # one round, but the target name is measured: new_share > 0
    net = complete_network(8)
    agents = [make_agent("optimize", 12, ["x"] * 12) for _ in range(6)] + [
        ConfederateAgent("y")
    ] * 2
    run = play_seeded(agents, net, rng, 3, new_name="y", stop_at_convergence=False)
    assert (
        run.n_rounds == 3
        and run.rounds[0].new_share <= 2 / 6 + 1e-9
        and run.converged_round is None
    )
