"""Conversia între grile NumPy și tensori pentru rețea."""

import numpy as np
import torch

NUMERIC_SCALE = 100.0


def numeric_scale(meta):
    """cu cat impartim valorile numerice ca sa ajunga intre 0 si 1"""
    if "numeric_max" in meta:
        return meta["numeric_max"]
    return NUMERIC_SCALE


def state_indexes(grids, states):
    """Înlocuiește fiecare stare cu poziția ei în lista de stări."""
    indexes = np.zeros(grids.shape, dtype=int)
    for position, state in enumerate(states):
        indexes[grids == state] = position
    return indexes


def encode(grids, meta):
    """Transformă grilele (N, H, W) în tensori float32 (N, C, H, W)."""
    if meta["kind"] == "numeric":
        scaled = grids / numeric_scale(meta)
        with_channel = np.expand_dims(scaled, axis=1)
        return torch.tensor(with_channel, dtype=torch.float32)

    states = meta["states"]
    count, height, width = grids.shape
    one_hot = np.zeros((count, len(states), height, width), dtype=np.float32)
    for position, state in enumerate(states):
        one_hot[:, position] = grids == state
    return torch.tensor(one_hot)


def target(grids, meta):
    """Pregătește răspunsul corect în forma cerută de funcția de pierdere."""
    if meta["kind"] == "numeric":
        return encode(grids, meta)
    return torch.tensor(state_indexes(grids, meta["states"]), dtype=torch.long)


def decode(output, meta):
    """Transformă ieșirea rețelei în grile NumPy."""
    values = output.detach().cpu().numpy()
    if meta["kind"] == "numeric":
        return values[:, 0] * numeric_scale(meta)

    best_position = values.argmax(axis=1)
    grids = np.zeros(best_position.shape, dtype=int)
    for position, state in enumerate(meta["states"]):
        grids[best_position == position] = state
    return grids
