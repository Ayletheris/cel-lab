"""Verifică scorurile și predicțiile de bază pe grile mici."""

import numpy as np

from cellab.ml.metrics import baseline_majority, baseline_same, metrics


def test_identical_discrete_grids_have_perfect_scores():
    true = np.array([[[0, 1], [1, 0]]])
    result = metrics(true.copy(), true, {"kind": "discrete", "states": [0, 1]})

    assert result == {
        "cell_acc": 1.0,
        "per_state": {"0": 1.0, "1": 1.0},
        "balanced_acc": 1.0,
        "grid_exact": 1.0,
    }


def test_always_dead_has_half_balanced_accuracy():
    true = np.array([[[0, 0, 0, 0, 0], [0, 0, 0, 0, 1]]])
    predicted = np.zeros_like(true)
    result = metrics(predicted, true, {"kind": "discrete", "states": [0, 1]})

    assert result == {
        "cell_acc": 0.9,
        "per_state": {"0": 1.0, "1": 0.0},
        "balanced_acc": 0.5,
        "grid_exact": 0.0,
    }


def test_numeric_grids_one_unit_apart():
    true = np.array([[[0.0, 2.0], [3.0, 5.0]]])
    result = metrics(true + 1, true, {"kind": "numeric"})

    assert result == {"mae": 1.0, "mse": 1.0}


def test_baseline_same_copies_input():
    x = np.array([[[0, 1]]])
    predicted = baseline_same(x)

    assert np.array_equal(predicted, x)
    assert predicted is not x


def test_baseline_majority_fills_input_shape():
    x = np.zeros((2, 1, 2), dtype=int)
    y_train = np.array([[[1, 1], [0, 1]]])

    assert np.array_equal(baseline_majority(x, y_train), np.ones_like(x))
