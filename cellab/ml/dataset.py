"""Citirea perechilor de grile folosite de modelele ML."""

import json

import numpy as np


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
