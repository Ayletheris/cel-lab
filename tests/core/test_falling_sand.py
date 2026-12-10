"""teste pentru falling sand"""

import numpy as np

from cellab.core.agents import EMPTY, ROCK, SAND, WATER, falling_sand


def run(grid, steps):
    """ruleaza falling sand de mai multe ori"""
    for _ in range(steps):
        grid = falling_sand(grid, {}, "fixed", None)
    return grid


def count(grid, kind):
    """cate celule de un anumit tip sunt in grila"""
    return int(np.sum(grid == kind))


def test_sand_falls_one_row_per_step():
    grid = np.zeros((6, 5), dtype=int)
    grid[0, 2] = SAND
    grid = falling_sand(grid, {}, "fixed", None)
    assert grid[1, 2] == SAND
    assert grid[0, 2] == EMPTY


def test_sand_on_the_floor_stays():
    grid = np.zeros((4, 5), dtype=int)
    grid[3] = ROCK
    grid[2, 2] = SAND
    assert np.array_equal(falling_sand(grid, {}, "fixed", None), grid)


def test_rock_never_moves():
    grid = np.zeros((5, 5), dtype=int)
    grid[1, 1] = ROCK
    assert run(grid, 5)[1, 1] == ROCK


def test_particles_are_kept():
    rng = np.random.default_rng(0)
    grid = np.zeros((32, 32), dtype=int)
    grid[-1] = ROCK
    grid[:10] = rng.choice([EMPTY, SAND, WATER], size=(10, 32), p=[0.5, 0.3, 0.2])
    end = run(grid, 60)
    for kind in [SAND, ROCK, WATER]:
        assert count(end, kind) == count(grid, kind)


def test_sand_pile_becomes_stable():
    grid = np.zeros((10, 10), dtype=int)
    grid[-1] = ROCK
    grid[0:4, 4:6] = SAND
    pile = run(grid, 30)
    assert np.array_equal(falling_sand(pile, {}, "fixed", None), pile)


def test_water_flows_sideways():
    grid = np.zeros((3, 5), dtype=int)
    grid[2] = ROCK
    grid[1, 2] = WATER
    grid[1, 1] = ROCK
    new_grid = falling_sand(grid, {}, "fixed", None)
    # nu poate cadea si stanga e piatra, deci merge la dreapta
    assert new_grid[1, 3] == WATER
