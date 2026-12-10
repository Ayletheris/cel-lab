"""Verifică imaginile și aranjarea pașilor pentru Rule 30."""

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("matplotlib")

from cellab.core.model import State
from cellab.core.step import step
from cellab.io.load import load_automaton
from cellab.ml import plots


def test_plot_functions_write_png_files(tmp_path):
    model_json = tmp_path / "model.json"
    model_json.write_text(json.dumps({"history": [
        {"epoch": 1, "train_loss": 0.5, "val_loss": 0.6},
        {"epoch": 2, "train_loss": 0.2, "val_loss": 0.3},
    ]}), encoding="utf-8")
    grid = np.array([[0, 1], [1, 0]])
    paths = [tmp_path / "loss.png", tmp_path / "example.png", tmp_path / "rollout.png"]

    plots.plot_loss(model_json, paths[0])
    plots.plot_prediction(grid, grid, grid, paths[1], "Test")
    plots.plot_rollout([0.75, 1.0], paths[2])

    for path in paths:
        assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_rule30_rows_show_successive_steps(monkeypatch):
    source = Path(__file__).resolve().parents[2] / "automata" / "examples" / "rule30.json"
    automaton = load_automaton(source)
    meta = {"source": str(source)}
    first_grid = np.zeros((1, 31), dtype=int)
    first_grid[0, 15] = 1
    monkeypatch.setattr(plots, "predict", lambda model, grids, info: np.stack([
        step(automaton, State(grid)).grid for grid in grids
    ]))

    current, predicted, true = plots.rule30_rows(object(), meta, first_grid)

    assert current.shape == predicted.shape == true.shape == (30, 31)
    assert np.array_equal(predicted, true)
    assert np.array_equal(current[1:], true[:-1])
    assert np.count_nonzero(true) > 30
