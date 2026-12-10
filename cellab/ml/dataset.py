"""Citirea perechilor de grile folosite de modelele ML."""

import json
from pathlib import Path

import numpy as np

from cellab.core.model import State
from cellab.core.step import rule_kind, step
from cellab.io.load import load_automaton
from cellab.ml.start_grids import agent_model, special_start
from cellab.questions.stability import has_probability

NUMERIC_MAX = 100.0
# modele nelocale: un agent se poate muta oriunde, deci reteaua vede si media pe grila
GLOBAL_MODELS = {"schelling", "ecosystem"}
MIN_DENSITY = 0.1
MAX_DENSITY = 0.6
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
    special = special_start(automaton, height, width, density, rng)
    if special is not None:
        return special
    occupied = rng.random((height, width)) < density
    if is_numeric(automaton):
        return random_numeric_grid(automaton, height, width, occupied, rng)
    background = automaton.states[0]
    other_states = automaton.states[1:]
    grid = np.full((height, width), background, dtype=int)
    for r in range(height):
        for c in range(width):
            if occupied[r, c]:
                grid[r, c] = rng.choice(other_states)
    return grid


def density_range(automaton):
    """cat de plina e grila de start (din "ml" in json, altfel intre 10% si 60%)"""
    if "density" in automaton.ml:
        return automaton.ml["density"][0], automaton.ml["density"][1]
    return MIN_DENSITY, MAX_DENSITY


def has_integer_values(automaton):
    """true daca grila numerica tine doar numere intregi mici (ex. sandpile)"""
    if not is_numeric(automaton):
        return False
    if "integer_values" not in automaton.ml:
        return False
    return automaton.ml["integer_values"]


def numeric_max(automaton):
    """cea mai mare valoare dintr-o grila numerica (din "ml" in json, altfel 100)"""
    if "numeric_max" in automaton.ml:
        return automaton.ml["numeric_max"]
    return NUMERIC_MAX


def random_numeric_grid(automaton, height, width, occupied, rng):
    """grila numerica aleatoare; la sandpile valorile sunt intregi intre 0 si numeric_max"""
    biggest = numeric_max(automaton)
    if has_integer_values(automaton):
        values = rng.integers(0, int(biggest) + 1, size=(height, width))
    else:
        values = rng.uniform(0, biggest, size=(height, width))
    grid = np.zeros((height, width))
    grid[occupied] = values[occupied]
    return grid


def grid_size_for(automaton, size):
    """Primește un automat și o mărime și întoarce forma grilei, păstrând automatele 1D pe un rând."""
    if automaton.grid_size[0] == 1:
        return (1, size * 4)
    return (size, size)


def simulate(automaton, shape, steps, rng):
    """Primește un automat și întoarce listele de grile înainte și după fiecare pas păstrat."""
    low, high = density_range(automaton)
    density = rng.uniform(low, high)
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
    states = automaton.states
    if has_integer_values(automaton):
        # numere intregi mici: le tratam ca stari 0, 1, ..., numeric_max
        kind = "discrete"
        states = list(range(int(numeric_max(automaton)) + 1))
    elif is_numeric(automaton):
        kind = "numeric"
    else:
        kind = "discrete"
    return {
        "automaton_name": automaton.name,
        "source": str(path),
        "states": states,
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
        "numeric_max": numeric_max(automaton),
        "global_view": agent_model(automaton) in GLOBAL_MODELS,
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
