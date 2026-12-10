"""teste pentru traffic (nagel-schreckenberg)"""

import numpy as np
import pytest

from cellab.core.agents import car_speed, traffic

NO_BRAKES = {"vmax": 5, "p": 0}


def test_lone_car_reaches_max_speed():
    road = np.zeros((1, 100), dtype=int)
    road[0, 0] = 1
    for _ in range(5):
        road = traffic(road, NO_BRAKES, "toroidal", None)
    assert car_speed(road.max()) == 5


def test_car_count_stays_the_same():
    rng = np.random.default_rng(0)
    road = np.zeros((1, 100), dtype=int)
    positions = rng.choice(100, 30, replace=False)
    road[0, positions] = 1
    for _ in range(50):
        road = traffic(road, {"vmax": 5, "p": 0.2}, "toroidal", rng)
        assert np.sum(road > 0) == 30


def test_car_stops_behind_another():
    road = np.zeros((1, 10), dtype=int)
    road[0, 0] = 6      # viteza 5
    road[0, 2] = 1      # masina oprita, doua celule in fata
    new_road = traffic(road, NO_BRAKES, "toroidal", None)
    # prima masina are o singura celula libera in fata
    assert new_road[0, 1] == 2
    assert new_road[0, 3] == 2


def test_no_brakes_gives_the_same_result_for_any_seed():
    road = np.zeros((1, 40), dtype=int)
    road[0, [0, 5, 6, 20]] = 1
    first = traffic(road, NO_BRAKES, "toroidal", np.random.default_rng(1))
    second = traffic(road, NO_BRAKES, "toroidal", np.random.default_rng(2))
    assert np.array_equal(first, second)


def test_fixed_boundary_is_rejected():
    road = np.zeros((1, 10), dtype=int)
    with pytest.raises(ValueError, match="wrap"):
        traffic(road, NO_BRAKES, "fixed", None)
