"""Verifică generarea și citirea seturilor de perechi pentru automate."""

import json
from pathlib import Path

import numpy as np
import pytest

from cellab.core.model import State
from cellab.core.step import step
from cellab.io.load import load_automaton
from cellab.ml.dataset import build_dataset, load_dataset, save_dataset

EXAMPLES = Path(__file__).resolve().parents[2] / "automata" / "examples"
DETERMINISTIC_AUTOMATA = ["life", "brians_brain", "forest_fire", "rule30", "diffusion"]
ALL_AUTOMATA = ["life", "brians_brain", "forest_fire", "forest_fire_random", "rule30", "diffusion"]
SMALL_SIMULATIONS = 10
SMALL_STEPS = 5
SMALL_SIZE = 8
BIG_SIZE = 12
SEED = 0


def build_small_dataset(name, seed=SEED):
    """Primește numele automatului și întoarce un set mic de perechi."""
    path = EXAMPLES / (name + ".json")
    return build_dataset(path, simulations=SMALL_SIMULATIONS, steps=SMALL_STEPS,
                         size=SMALL_SIZE, big_size=BIG_SIZE, seed=seed)


def test_same_seed_same_data():
    """Verifică dacă același seed produce aceleași grile și împărțiri."""
    first = build_small_dataset("life")
    second = build_small_dataset("life")
    assert np.array_equal(first["x"], second["x"])
    assert np.array_equal(first["y"], second["y"])
    assert np.array_equal(first["split"], second["split"])


@pytest.mark.parametrize("name", DETERMINISTIC_AUTOMATA)
def test_y_is_step_of_x(name):
    """Verifică fiecare pereche printr-un pas direct al automatului determinist."""
    automaton = load_automaton(EXAMPLES / (name + ".json"))
    data = build_small_dataset(name)
    for i in range(len(data["x"])):
        expected = step(automaton, State(data["x"][i])).grid
        if name == "diffusion":
            assert np.allclose(expected, data["y"][i])
        else:
            assert np.array_equal(expected, data["y"][i])


def test_no_simulation_in_two_splits():
    """Verifică dacă toate perechile unei simulări sunt într-un singur set."""
    data = build_small_dataset("life")
    for simulation in np.unique(data["sim"]):
        mask = data["sim"] == simulation
        splits = set(data["split"][mask])
        assert len(splits) == 1


@pytest.mark.parametrize("name", ALL_AUTOMATA)
def test_all_examples_work(name):
    """Verifică generarea perechilor mici și a grilelor mari pentru fiecare automat."""
    data = build_small_dataset(name)
    assert data["x"].shape == data["y"].shape
    assert data["big_x"].shape == data["big_y"].shape
    assert data["big_x"].shape[2] > data["x"].shape[2]


def test_rule30_stays_1d():
    """Verifică dacă grilele Rule 30 rămân pe un singur rând."""
    data = build_small_dataset("rule30")
    assert data["x"].shape[1] == 1


def test_save_load_roundtrip(tmp_path):
    """Verifică dacă salvarea și citirea păstrează grilele, seturile și metadatele."""
    data = build_small_dataset("life")
    path = tmp_path / "life.npz"
    save_dataset(data, path)
    loaded = load_dataset(path)
    for key in ["x", "y", "sim", "split", "big_x", "big_y"]:
        assert np.array_equal(loaded[key], data[key])
    assert isinstance(loaded["meta"], dict)
    assert loaded["meta"] == json.loads(data["meta"])
