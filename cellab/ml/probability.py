"""Măsurarea probabilităților învățate pentru Forest Fire Random."""

import numpy as np

from cellab.core.neighborhood import make_kernel
from cellab.core.neighbors import count_neighbors
from cellab.ml.predict import predict_proba

EMPTY = 0
TREE = 1
FIRE = 2


def learned_probabilities(model, x, meta):
    """Calculează probabilitățile medii pe celulele eligibile pentru fiecare regulă."""
    probabilities = predict_proba(model, x, meta)
    tree_channel = meta["states"].index(TREE)
    fire_channel = meta["states"].index(FIRE)
    kernel = make_kernel("moore", 1)
    empty_values = []
    lonely_tree_values = []
    for grid, grid_probabilities in zip(x, probabilities):
        fire_neighbors = count_neighbors(grid, FIRE, kernel, meta["boundary"])
        empty = grid == EMPTY
        lonely_tree = (grid == TREE) & (fire_neighbors == 0)
        empty_values.extend(grid_probabilities[tree_channel][empty])
        lonely_tree_values.extend(grid_probabilities[fire_channel][lonely_tree])

    return {
        "empty_to_tree": float(np.mean(empty_values)),
        "tree_to_fire": float(np.mean(lonely_tree_values)),
    }
