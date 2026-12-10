"""teste pentru optiunile noi din CellNet: 1d, raza mare, vedere pe toata grila"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cellab.ml.model import CellNet
from cellab.ml.predict import sample_step

LIFE_META = {"kind": "discrete", "states": [0, 1], "radius": 1, "boundary": "toroidal",
             "grid_size": [24, 24]}
TRAFFIC_META = {"kind": "discrete", "states": [0, 1, 2, 3, 4, 5, 6], "radius": 5,
                "boundary": "toroidal", "grid_size": [1, 100]}
SCHELLING_META = {"kind": "discrete", "states": [0, 1, 2], "radius": 1, "boundary": "toroidal",
                  "grid_size": [16, 16], "global_view": True}


def parameter_count(model):
    """cati parametri are reteaua"""
    total = 0
    for parameter in model.parameters():
        total = total + parameter.numel()
    return total


def test_life_network_is_the_same_size_as_before():
    assert parameter_count(CellNet(LIFE_META)) == 1730


def test_one_line_grid_with_radius_five():
    model = CellNet(TRAFFIC_META)
    output = model(torch.zeros(2, 7, 1, 100))
    assert output.shape == (2, 7, 1, 100)
    assert model.net[0].kernel_size == (1, 3)


def test_radius_five_sees_five_cells_away():
    model = CellNet(TRAFFIC_META)
    first = torch.zeros(1, 7, 1, 100)
    second = first.clone()
    second[0, 1, 0, 55] = 1
    difference = (model(second) - model(first)).abs().sum(dim=1)[0, 0]
    changed = torch.nonzero(difference > 0).flatten().tolist()
    assert min(changed) == 50
    assert max(changed) == 60


def test_global_view_shape():
    model = CellNet(SCHELLING_META)
    output = model(torch.zeros(2, 3, 16, 16))
    assert output.shape == (2, 3, 16, 16)


def test_sample_step_gives_valid_states():
    model = CellNet(SCHELLING_META)
    grid = np.random.default_rng(0).integers(0, 3, (16, 16))
    new_grid = sample_step(model, grid, SCHELLING_META, np.random.default_rng(1))
    assert new_grid.shape == (16, 16)
    for value in np.unique(new_grid):
        assert value in SCHELLING_META["states"]
