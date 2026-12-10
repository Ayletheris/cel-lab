"""teste pentru automatele locale noi: cyclic, crystal, voter, sandpile"""

import json

import numpy as np
import pytest

from cellab.core.model import State
from cellab.core.step import step
from cellab.io.generation import generate_initial_state
from cellab.io.load import load_automaton, load_automaton_from_text
from cellab.io.validate import validate

EXAMPLES = "automata/examples/"
NEW_FILES = ["cyclic", "crystal", "crystal_any", "crystal_two", "voter", "sandpile"]


def voter_text(extra_rule):
    """un automat voter mic, cu o regula in plus"""
    data = {
        "grid": {"width": 3, "height": 3, "boundary": "wrap"},
        "states": [1, 2],
        "rules": [extra_rule],
        "init": {"type": "random", "percentages": {"1": 50, "2": 50}, "seed": 0},
    }
    return json.dumps(data)


@pytest.mark.parametrize("name", NEW_FILES)
def test_new_files_load_and_have_no_errors(name):
    automaton = load_automaton(EXAMPLES + name + ".json")
    problems = validate(json.loads(open(EXAMPLES + name + ".json").read()))
    errors = []
    for problem in problems:
        if problem.startswith("Eroare"):
            errors.append(problem)
    assert errors == []
    assert automaton.name != "automaton"


def test_voter_follows_the_majority():
    automaton = load_automaton(EXAMPLES + "voter.json")
    automaton.boundary = "fixed"
    grid = np.array([
        [2, 2, 2],
        [2, 1, 2],
        [1, 1, 1],
    ])
    new_grid = step(automaton, State(grid)).grid
    # centrul are 5 vecini in starea 2 si 3 in starea 1
    assert new_grid[1, 1] == 2


def test_voter_tie_keeps_the_cell():
    automaton = load_automaton(EXAMPLES + "voter.json")
    automaton.boundary = "fixed"
    grid = np.array([
        [2, 2, 2],
        [2, 1, 1],
        [1, 1, 1],
    ])
    new_grid = step(automaton, State(grid)).grid
    # centrul are 4 vecini in starea 2 si 4 in starea 1: ramane 1
    assert new_grid[1, 1] == 1


def test_more_than_needs_declared_states():
    rule = {"type": "count", "from": 1, "more_than": [2, 5], "to": 2}
    with pytest.raises(ValueError, match="more_than"):
        load_automaton_from_text(voter_text(rule))


def test_more_than_does_not_mix_with_count():
    rule = {"type": "count", "from": 1, "more_than": [2, 1], "count": 2, "in": [1], "to": 2}
    with pytest.raises(ValueError, match="nu se combina"):
        load_automaton_from_text(voter_text(rule))


def test_bad_density_is_rejected():
    data = json.loads(voter_text({"type": "count", "from": 1, "to": 1}))
    data["ml"] = {"density": [0.5, 0.1]}
    with pytest.raises(ValueError, match="ml.density"):
        load_automaton_from_text(json.dumps(data))


def test_crystal_grows_from_the_center():
    automaton = load_automaton(EXAMPLES + "crystal.json")
    state = generate_initial_state(automaton, automaton.init)
    for _ in range(10):
        state = step(automaton, state)
    assert state.grid.sum() > 1
    assert state.grid[20, 20] == 1


def test_cyclic_moves_to_the_next_state():
    automaton = load_automaton(EXAMPLES + "cyclic.json")
    grid = np.zeros((5, 5), dtype=int)
    grid[1, 1] = 1
    grid[1, 2] = 1
    new_grid = step(automaton, State(grid)).grid
    # celula (2, 2) e 0 si are doi vecini in starea 1
    assert new_grid[2, 2] == 1
    # celula (4, 4) are doar vecini 0, ramane 0
    assert new_grid[4, 4] == 0


def test_sandpile_topples_and_keeps_the_sand():
    automaton = load_automaton(EXAMPLES + "sandpile.json")
    automaton.boundary = "toroidal"
    grid = np.zeros((5, 5))
    grid[2, 2] = 4
    new_grid = step(automaton, State(grid)).grid
    assert new_grid[2, 2] == 0
    assert new_grid[1, 2] == 1
    assert new_grid.sum() == 4


def test_sandpile_dataset_uses_states_zero_to_seven():
    from cellab.ml.dataset import build_dataset

    data = build_dataset(EXAMPLES + "sandpile.json", simulations=4, steps=3, size=8, big_size=8)
    meta = json.loads(data["meta"])
    assert meta["kind"] == "discrete"
    assert meta["states"] == [0, 1, 2, 3, 4, 5, 6, 7]
    assert data["x"].max() <= 7
    assert data["y"].max() <= 7
