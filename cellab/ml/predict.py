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


def predict(model, grids, meta):
    """Prezice pasul următor pentru grilele de forma (N, H, W)."""
    model.eval()
    with torch.no_grad():
        output = model(encode(grids, meta))
    return decode(output, meta)


def predict_proba(model, grids, meta):
    """Întoarce softmax-ul pe canale, cu forma (N, K, H, W)."""
    model.eval()
    with torch.no_grad():
        output = model(encode(grids, meta))
        probabilities = torch.softmax(output, dim=1)
    return probabilities.numpy()


def rollout(model, grid, steps, meta):
    """Prezice mai mulți pași, folosind ultima predicție drept intrare."""
    grids = []
    current = grid
    for _ in range(steps):
        batch = np.expand_dims(current, axis=0)
        current = predict(model, batch, meta)[0]
        grids.append(current)
    return grids
