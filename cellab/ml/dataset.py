"""Citirea perechilor de grile folosite de modelele ML."""

import json

import numpy as np

from cellab.core.model import State
from cellab.core.step import step

NUMERIC_MAX = 100.0


def load_dataset(path):
    """Primește calea unui fișier .npz și întoarce datele ca dict, cu meta decodat din JSON."""
    data = {}
    with np.load(path, allow_pickle=False) as archive:
        for key in archive.files:
            data[key] = archive[key]
    data["meta"] = json.loads(str(data["meta"]))
    return data


def part(data, name):
    """Primește datele și numele unui set și întoarce perechile x, y din acel set."""
    mask = data["split"] == name
    return data["x"][mask], data["y"][mask]


def is_numeric(automaton):
    """Primește un automat și spune dacă celulele lui conțin numere, nu stări."""
    return automaton.states == ["number"]


def random_grid(automaton, size, density, rng):
    """Primește un automat și un generator aleator și întoarce o grilă cu densitatea cerută."""
    height, width = size
    occupied = rng.random((height, width)) < density
    if is_numeric(automaton):
        values = rng.uniform(0, NUMERIC_MAX, size=(height, width))
        grid = np.zeros((height, width))
        grid[occupied] = values[occupied]
        return grid
    background = automaton.states[0]
    other_states = automaton.states[1:]
    grid = np.full((height, width), background, dtype=int)
    for r in range(height):
        for c in range(width):
            if occupied[r, c]:
                grid[r, c] = rng.choice(other_states)
    return grid


def grid_size_for(automaton, size):
    """Primește un automat și o mărime și întoarce forma grilei, păstrând automatele 1D pe un rând."""
    if automaton.grid_size[0] == 1:
        return (1, size * 4)
    return (size, size)


def simulate(automaton, shape, steps, rng):
    """Primește un automat și întoarce listele de grile înainte și după fiecare pas păstrat."""
    density = rng.uniform(0.1, 0.6)
    state = State(grid=random_grid(automaton, shape, density, rng), generation=0)
    xs = []
    ys = []
    for _ in range(steps):
        new_state = step(automaton, state, rng)
        is_empty = not np.any(state.grid)
        is_same = np.array_equal(new_state.grid, state.grid)
        if not (is_empty and is_same):
            xs.append(state.grid)
            ys.append(new_state.grid)
        state = new_state
    return xs, ys
