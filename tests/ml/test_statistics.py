"""teste pentru evaluarea pe statistici"""

import numpy as np
import pytest

pytest.importorskip("torch")

from cellab.io.load import load_automaton
from cellab.ml.model import CellNet
from cellab.ml.statistics import compare_runs, stats, summarize

SCHELLING_META = {"kind": "discrete", "states": [0, 1, 2], "radius": 1, "boundary": "toroidal",
                  "grid_size": [12, 12], "global_view": True}


def test_stats_counts_states_and_segregation():
    grid = np.zeros((6, 6), dtype=int)
    grid[:, :3] = 1
    grid[:, 3:] = 2
    values = stats(grid, SCHELLING_META, "schelling")
    assert values["state_1"] == 18
    assert values["state_2"] == 18
    assert 0 < values["segregation"] <= 1


def test_compare_runs_gives_one_curve_per_start_grid():
    automaton = load_automaton("automata/examples/schelling.json")
    model = CellNet(SCHELLING_META)
    rng = np.random.default_rng(0)
    start_grids = rng.choice(3, size=(2, 12, 12), p=[0.1, 0.45, 0.45])
    simulator_curves, network_curves = compare_runs(model, SCHELLING_META, automaton, start_grids, steps=3)
    assert len(simulator_curves) == 2
    assert len(network_curves[0]) == 3
    summary = summarize(simulator_curves, network_curves)
    assert "segregation" in summary
    # simulatorul pastreaza numarul de agenti
    total = np.sum(start_grids[0] == 1)
    assert simulator_curves[0][-1]["state_1"] == total
