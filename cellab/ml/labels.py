"""Etichete de stabilitate și ciclu pentru grile aleatoare."""

import json
from pathlib import Path

import numpy as np

from cellab.core.model import State
from cellab.core.step import rule_kind
from cellab.io.load import load_automaton
from cellab.ml.dataset import choose_splits
from cellab.ml.dataset import grid_size_for
from cellab.ml.dataset import is_numeric
from cellab.ml.dataset import neighborhood_radius
from cellab.ml.dataset import random_grid
from cellab.questions.stability import find_cycle, has_probability

STABLE = 0
CYCLE = 1
CLASS_COUNT = 2
MIN_DENSITY = 0.1
MAX_DENSITY = 0.6


def label_for(automaton, grid, max_steps=200):
    """Primește un automat și o grilă și întoarce STABLE, CYCLE sau None în limita de pași."""
    found = find_cycle(automaton, State(grid=grid), max_steps)
    if found is None:
        return None
    cycle_start, cycle_length = found
    if cycle_length == 1:
        return STABLE
    return CYCLE


def make_labels_meta(automaton, path, shape, count, max_steps, seed):
    """Primește parametrii setului de etichete și întoarce metadatele lui."""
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
        "count": count,
        "max_steps": max_steps,
        "labels": {"stable": STABLE, "cycle": CYCLE},
    }


def build_labels(path, count=2000, size=16, max_steps=200, seed=0):
    """Primește un automat și întoarce grile etichetate împărțite în train, val și test."""
    automaton = load_automaton(path)
    rng = np.random.default_rng(seed)
    shape = grid_size_for(automaton, size)
    grids = []
    labels = []
    while len(grids) < count:
        density = rng.uniform(MIN_DENSITY, MAX_DENSITY)
        grid = random_grid(automaton, shape, density, rng)
        label = label_for(automaton, grid, max_steps)
        if label is not None:
            grids.append(grid)
            labels.append(label)
    split_of = choose_splits(count, rng)
    splits = []
    for i in range(count):
        splits.append(split_of[i])
    meta = make_labels_meta(automaton, path, shape, count, max_steps, seed)
    return {
        "x": np.stack(grids),
        "label": np.array(labels),
        "split": np.array(splits),
        "meta": json.dumps(meta),
    }


def save_labels(data, out):
    """Primește grile etichetate și o cale și le salvează într-un fișier .npz."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        x=data["x"],
        label=data["label"],
        split=data["split"],
        meta=data["meta"],
    )
