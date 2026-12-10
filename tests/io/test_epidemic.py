"""teste pentru epidemic: count cu o lista de stari si starile I1, I2, I3"""

import json

import numpy as np
import pytest

from cellab.core.model import State
from cellab.core.step import step
from cellab.io.load import load_automaton, load_automaton_from_text

EPIDEMIC = "automata/examples/epidemic.json"


def test_neighbors_from_a_list_of_states_are_added():
    automaton = load_automaton(EPIDEMIC)
    grid = np.zeros((5, 5), dtype=int)
    grid[1, 1] = 1
    grid[1, 3] = 3
    new_grid = step(automaton, State(grid)).grid
    # celula (1, 2) are un vecin in I1 si unul in I3: suma 2, se infecteaza
    assert new_grid[1, 2] == 1
    # celula (3, 3) are un singur vecin infectat: ramane sanatoasa
    assert new_grid[3, 3] == 0


def test_infection_lasts_three_turns():
    automaton = load_automaton(EPIDEMIC)
    grid = np.zeros((5, 5), dtype=int)
    grid[2, 2] = 1
    history = []
    state = State(grid)
    for _ in range(4):
        state = step(automaton, state)
        history.append(int(state.grid[2, 2]))
    assert history == [2, 3, 4, 4]


def test_count_list_with_undeclared_state_is_rejected():
    data = json.loads(open(EPIDEMIC).read())
    data["rules"][0]["count"] = [5]
    with pytest.raises(ValueError, match="stare nedeclarata"):
        load_automaton_from_text(json.dumps(data))


def test_empty_count_list_is_rejected():
    data = json.loads(open(EPIDEMIC).read())
    data["rules"][0]["count"] = []
    with pytest.raises(ValueError, match="lista nevida"):
        load_automaton_from_text(json.dumps(data))
