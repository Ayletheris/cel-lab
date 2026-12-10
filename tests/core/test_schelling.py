"""teste pentru schelling"""

import numpy as np

from cellab.core.agents import (EMPTY, GROUP_A, GROUP_B, schelling, segregation,
                                unhappy_count)


def random_town(seed):
    """o grila 40x40 cu 10% gol si cate 45% din fiecare grup"""
    rng = np.random.default_rng(seed)
    return rng.choice([EMPTY, GROUP_A, GROUP_B], size=(40, 40), p=[0.1, 0.45, 0.45])


def run(grid, steps, seed):
    """ruleaza schelling de mai multe ori, cu acelasi seed"""
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        grid = schelling(grid, {"threshold": 0.4}, "toroidal", rng)
    return grid


def test_agent_counts_stay_the_same():
    grid = random_town(0)
    end = run(grid, 20, 1)
    for kind in [EMPTY, GROUP_A, GROUP_B]:
        assert np.sum(end == kind) == np.sum(grid == kind)


def test_segregated_town_does_not_change():
    grid = np.zeros((10, 10), dtype=int)
    grid[:, 0:4] = GROUP_A
    grid[:, 5:9] = GROUP_B
    assert unhappy_count(grid, "fixed") == 0
    assert np.array_equal(schelling(grid, {}, "fixed", np.random.default_rng(0)), grid)


def test_same_seed_same_result():
    grid = random_town(3)
    assert np.array_equal(run(grid, 5, 7), run(grid, 5, 7))


def test_segregation_grows():
    grid = random_town(0)
    before = segregation(grid, "toroidal")
    after = segregation(run(grid, 30, 1), "toroidal")
    assert before < 0.6
    assert after > before + 0.15
