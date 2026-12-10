"""teste pentru furnica lui langton"""

import numpy as np
import pytest

from cellab.core.agents import (BLACK, EAST, NO_ANT, NORTH, SOUTH, WEST, WHITE,
                                cell_ant, cell_color, langton, make_state)
from cellab.core.model import State
from cellab.core.step import step
from cellab.io.load import load_automaton

TURNS = [
    (WHITE, NORTH, EAST), (WHITE, EAST, SOUTH), (WHITE, SOUTH, WEST), (WHITE, WEST, NORTH),
    (BLACK, NORTH, WEST), (BLACK, EAST, NORTH), (BLACK, SOUTH, EAST), (BLACK, WEST, SOUTH),
]


def find_ants(grid):
    """lista (r, c, directie) pentru toate furnicile din grila"""
    result = []
    for r, c in np.argwhere(cell_ant(grid) != NO_ANT):
        result.append((int(r), int(c), int(cell_ant(grid[r, c]))))
    return result


@pytest.mark.parametrize("color, start, expected", TURNS)
def test_turns(color, start, expected):
    grid = np.zeros((5, 5), dtype=int)
    grid[2, 2] = make_state(color, start)
    new_grid = langton(grid, {}, "toroidal", None)
    ants = find_ants(new_grid)
    assert len(ants) == 1
    assert ants[0][2] == expected
    # celula de pe care a plecat si-a schimbat culoarea
    assert cell_color(new_grid[2, 2]) == 1 - color


def test_ant_moves_one_cell():
    grid = np.zeros((5, 5), dtype=int)
    grid[2, 2] = make_state(WHITE, NORTH)
    new_grid = langton(grid, {}, "toroidal", None)
    # pe alb se intoarce spre est si merge o celula la dreapta
    assert find_ants(new_grid) == [(2, 3, EAST)]


def test_ant_leaves_a_fixed_grid():
    grid = np.zeros((3, 3), dtype=int)
    grid[1, 2] = make_state(WHITE, NORTH)
    new_grid = langton(grid, {}, "fixed", None)
    assert find_ants(new_grid) == []


def test_long_run_from_the_example():
    automaton = load_automaton("automata/examples/langton.json")
    automaton.boundary = "fixed"
    grid = np.zeros((80, 80), dtype=int)
    grid[40, 40] = make_state(WHITE, NORTH)
    state = State(grid)
    black_counts = []
    for i in range(3000):
        state = step(automaton, state)
        if i % 1000 == 999:
            black_counts.append(int(np.sum(cell_color(state.grid) == BLACK)))
    assert len(find_ants(state.grid)) == 1
    assert black_counts[-1] > black_counts[0] > 0
