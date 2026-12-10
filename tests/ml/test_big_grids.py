"""test mic pentru masuratorile pe grile mari"""

import numpy as np
import pytest

pytest.importorskip("torch")

from cellab.io.load import load_automaton
from cellab.ml.big_grids import measure
from cellab.ml.model import CellNet

LIFE_META = {"kind": "discrete", "states": [0, 1], "radius": 1, "boundary": "toroidal",
             "grid_size": [24, 24]}


def test_measure_returns_accuracy_and_times():
    automaton = load_automaton("automata/examples/life.json")
    model = CellNet(LIFE_META)
    row = measure(model, LIFE_META, automaton, (40, 40), np.random.default_rng(0))
    assert row["shape"] == [40, 40]
    assert 0 <= row["accuracy"] <= 1
    assert row["network_seconds"] > 0
    assert row["simulator_seconds"] > 0
