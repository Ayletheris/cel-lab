"""teste pentru ecosistem"""

import numpy as np

from cellab.core.agents import (EMPTY, FIRST_FOX, GRASS, MAX_ENERGY, RABBIT, FOX,
                                ecosystem, make_animal, population)

NO_GRASS = {"grass_p": 0}


def test_rabbit_without_grass_dies_after_four_steps():
    grid = np.zeros((5, 5), dtype=int)
    grid[2, 2] = make_animal(RABBIT, MAX_ENERGY)
    rng = np.random.default_rng(0)
    counts = []
    for _ in range(4):
        grid = ecosystem(grid, NO_GRASS, "toroidal", rng)
        counts.append(population(grid)[0])
    assert counts == [1, 1, 1, 0]


def test_fox_eats_a_rabbit_next_to_it():
    grid = np.zeros((5, 5), dtype=int)
    grid[2, 2] = make_animal(FOX, 2)
    grid[2, 3] = make_animal(RABBIT, 1)
    new_grid = ecosystem(grid, NO_GRASS, "toroidal", np.random.default_rng(0))
    assert new_grid[2, 3] == make_animal(FOX, MAX_ENERGY)
    assert population(new_grid)[0] == 0


def test_rabbit_eats_grass_and_gets_a_baby():
    grid = np.full((5, 5), GRASS, dtype=int)
    grid[2, 2] = make_animal(RABBIT, 1 + 1)
    new_grid = ecosystem(grid, NO_GRASS, "toroidal", np.random.default_rng(0))
    rabbits, foxes = population(new_grid)
    assert rabbits == 2
    assert np.sum(new_grid == make_animal(RABBIT, MAX_ENERGY)) == 1


def test_counts_never_negative_and_same_seed_same_result():
    start = np.random.default_rng(1).choice(10, size=(20, 20))
    first = start
    second = start
    rng_one = np.random.default_rng(5)
    rng_two = np.random.default_rng(5)
    for _ in range(20):
        first = ecosystem(first, {"grass_p": 0.1}, "toroidal", rng_one)
        second = ecosystem(second, {"grass_p": 0.1}, "toroidal", rng_two)
        rabbits, foxes = population(first)
        assert rabbits >= 0
        assert foxes >= 0
        assert first.min() >= EMPTY
        assert first.max() < FIRST_FOX + MAX_ENERGY
    assert np.array_equal(first, second)
