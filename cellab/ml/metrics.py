"""Scoruri și predicții de bază pentru evaluarea grilelor."""

import numpy as np


def metrics(predicted, true, meta):
    """Primește grile (N, H, W) și întoarce scorurile potrivite tipului lor."""
    if meta["kind"] == "numeric":
        difference = predicted - true
        mae = float(np.abs(difference).mean())
        mse = float((difference * difference).mean())
        return {"mae": mae, "mse": mse}

    per_state = {}
    for state in meta["states"]:
        mask = true == state
        if mask.any():
            per_state[str(state)] = float((predicted[mask] == state).mean())

    correct = predicted == true
    whole_grid_correct = correct.all(axis=(1, 2))
    return {
        "cell_acc": float(correct.mean()),
        "per_state": per_state,
        "balanced_acc": float(np.mean(list(per_state.values()))),
        "grid_exact": float(whole_grid_correct.mean()),
    }


def baseline_same(x):
    """Primește grile și întoarce copii ale lor ca predicții pentru pasul următor."""
    return x.copy()


def baseline_majority(x, y_train):
    """Prezice în fiecare celulă starea cea mai frecventă din setul de antrenare."""
    values, counts = np.unique(y_train, return_counts=True)
    most_common = values[counts.argmax()]
    return np.full(x.shape, most_common)
