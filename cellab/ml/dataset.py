"""Citirea perechilor de grile folosite de modelele ML."""

import json
from pathlib import Path

import numpy as np

from cellab.core.model import State
from cellab.core.step import rule_kind, step
from cellab.io.load import load_automaton
from cellab.questions.stability import has_probability

NUMERIC_MAX = 100.0
TRAIN_PART = 0.7
VAL_PART = 0.15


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


def choose_splits(simulations, rng):
    """Primește numărul de simulări și întoarce setul ales pentru fiecare simulare."""
    order = rng.permutation(simulations)
    train_count = int(TRAIN_PART * simulations)
    val_count = int(VAL_PART * simulations)
    split_of = {}
    for position in range(simulations):
        simulation = order[position]
        if position < train_count:
            split_of[simulation] = "train"
        elif position < train_count + val_count:
            split_of[simulation] = "val"
        else:
            split_of[simulation] = "test"
    return split_of


def neighborhood_radius(automaton):
    """Primește un automat și întoarce raza vecinătății lui sau 1 dacă lipsește."""
    neighborhood = automaton.neighborhood
    if isinstance(neighborhood, dict):
        return neighborhood.get("radius", 1)
    return 1


def make_meta(automaton, path, seed, shape, big_shape, simulations, steps):
    """Primește parametrii generării și întoarce metadatele setului."""
    if is_numeric(automaton):
        kind = "numeric"
    else:
        kind = "discrete"
    return {
        "automaton_name": automaton.name,
        "source": str(path),
        "states": automaton.states,
        "radius": neighborhood_radius(automaton),
        "boundary": automaton.boundary,
        "kind": kind,
        "rule_kind": rule_kind(automaton.rules),
        "stochastic": has_probability(automaton),
        "seed": seed,
        "grid_size": list(shape),
        "big_grid_size": list(big_shape),
        "simulations": simulations,
        "steps": steps,
    }


def collect_regular_pairs(automaton, shape, steps, simulations, split_of, rng):
    """Primește simulările obișnuite și întoarce grilele, numerele și seturile lor."""
    x = []
    y = []
    sims = []
    splits = []
    for simulation in range(simulations):
        xs, ys = simulate(automaton, shape, steps, rng)
        for i in range(len(xs)):
            x.append(xs[i])
            y.append(ys[i])
            sims.append(simulation)
            splits.append(split_of[simulation])
    return {
        "x": np.stack(x),
        "y": np.stack(y),
        "sim": np.array(sims),
        "split": np.array(splits),
    }


def collect_big_pairs(automaton, shape, steps, simulations, rng):
    """Primește simulările mari și întoarce perechile folosite doar la evaluare."""
    big_x = []
    big_y = []
    for _ in range(max(1, simulations // 10)):
        xs, ys = simulate(automaton, shape, steps, rng)
        big_x.extend(xs)
        big_y.extend(ys)
    return {"big_x": np.stack(big_x), "big_y": np.stack(big_y)}


def build_dataset(path, simulations=500, steps=20, size=32, big_size=64, seed=0):
    """Primește un fișier de automat și întoarce perechile, seturile și metadatele lui."""
    automaton = load_automaton(path)
    rng = np.random.default_rng(seed)
    shape = grid_size_for(automaton, size)
    big_shape = grid_size_for(automaton, big_size)
    split_of = choose_splits(simulations, rng)
    regular = collect_regular_pairs(automaton, shape, steps, simulations, split_of, rng)
    big = collect_big_pairs(automaton, big_shape, steps, simulations, rng)
    meta = make_meta(automaton, path, seed, shape, big_shape, simulations, steps)
    data = {}
    data["x"] = regular["x"]
    data["y"] = regular["y"]
    data["sim"] = regular["sim"]
    data["split"] = regular["split"]
    data["big_x"] = big["big_x"]
    data["big_y"] = big["big_y"]
    data["meta"] = json.dumps(meta)
    return data


def save_dataset(data, out):
    """Primește un set și o cale și scrie fișierul .npz, creând folderul necesar."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        x=data["x"],
        y=data["y"],
        sim=data["sim"],
        split=data["split"],
        big_x=data["big_x"],
        big_y=data["big_y"],
        meta=data["meta"],
    )
