"""Încărcarea modelelor și predicția evoluției grilelor."""

import json
from pathlib import Path

import numpy as np
import torch

from cellab.ml.encode import decode, encode
from cellab.ml.model import CellNet


def load_model(path):
    """Încarcă modelul pe CPU și metadatele din fișierul JSON alăturat."""
    path = Path(path)
    info = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    meta = info["meta"]
    model = CellNet(meta)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    return model, meta


def model_device(model):
    """pe ce device sunt ponderile modelului (cpu sau cuda)"""
    first_parameter = next(model.parameters())
    return first_parameter.device


def predict(model, grids, meta):
    """Prezice pasul următor pentru grilele de forma (N, H, W)."""
    model.eval()
    with torch.no_grad():
        inputs = encode(grids, meta).to(model_device(model))
        output = model(inputs)
    return decode(output, meta)


def predict_proba(model, grids, meta):
    """Întoarce softmax-ul pe canale, cu forma (N, K, H, W)."""
    model.eval()
    with torch.no_grad():
        inputs = encode(grids, meta).to(model_device(model))
        output = model(inputs)
        probabilities = torch.softmax(output, dim=1)
    return probabilities.cpu().numpy()


def rollout(model, grid, steps, meta):
    """Prezice mai mulți pași, folosind ultima predicție drept intrare."""
    grids = []
    current = grid
    for _ in range(steps):
        batch = np.expand_dims(current, axis=0)
        current = predict(model, batch, meta)[0]
        grids.append(current)
    return grids


def sample_step(model, grid, meta, rng):
    """un pas in care fiecare celula e aleasa la intamplare dupa probabilitatile retelei"""
    batch = np.expand_dims(grid, axis=0)
    probabilities = predict_proba(model, batch, meta)[0]    # (K, H, W)
    states = meta["states"]
    height, width = grid.shape
    new_grid = np.zeros(grid.shape, dtype=int)
    for r in range(height):
        for c in range(width):
            cell_probabilities = probabilities[:, r, c].astype(float)
            # impartim la suma ca sa dea exact 1 (float32 poate da 0.9999999)
            cell_probabilities = cell_probabilities / cell_probabilities.sum()
            position = rng.choice(len(states), p=cell_probabilities)
            new_grid[r, c] = states[position]
    return new_grid
