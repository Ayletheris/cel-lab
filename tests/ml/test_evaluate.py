"""Verifică raportul de evaluare și afișarea scorului de test."""

import json
import sys
from types import ModuleType

import numpy as np
import pytest

from cellab.cli.commands import main
from cellab.ml import evaluate as evaluation


@pytest.mark.parametrize("kind", ["discrete", "numeric"])
def test_evaluate_writes_scores_for_each_split(tmp_path, monkeypatch, kind):
    meta = {
        "automaton_name": "Test", "kind": kind, "states": [0, 1],
        "stochastic": False, "grid_size": [2, 2], "radius": 1,
    }
    if kind == "numeric":
        train_y = np.array([[[1.0, 2.0]]])
        val_y = np.array([[[2.0, 3.0]]])
        test_y = np.array([[[3.0, 4.0]]])
    else:
        train_y = np.array([[[0, 1]]])
        val_y = np.array([[[1, 0]]])
        test_y = np.array([[[0, 1]]])
    y = np.concatenate([train_y, val_y, test_y])
    x = np.zeros_like(y)
    dataset = tmp_path / "sample.npz"
    np.savez(
        dataset, x=x, y=y, split=np.array(["train", "val", "test"]),
        big_x=x[:1], big_y=y[:1], meta=json.dumps(meta),
    )
    fake_predict = ModuleType("cellab.ml.predict")
    fake_predict.load_model = lambda path: (object(), meta)
    fake_predict.predict = lambda model, grids, info: grids
    monkeypatch.setitem(sys.modules, "cellab.ml.predict", fake_predict)
    monkeypatch.setattr(evaluation, "rollout_accuracy", lambda model, info, grids: [0.25] * 10)
    monkeypatch.setattr(evaluation, "all_neighborhoods_test", lambda model, info: {
        "total": 512, "correct": 511,
    })

    output = tmp_path / "reports" / "sample.json"
    result = evaluation.evaluate(tmp_path / "sample.pt", dataset, out=output)

    assert json.loads(output.read_text(encoding="utf-8")) == result
    assert set(result["network"]) == {"train", "val", "test", "big"}
    assert set(result["baseline_same"]) == {"train", "val", "test"}
    assert result["rollout"] == [0.25] * 10
    if kind == "discrete":
        assert set(result["baseline_majority"]) == {"train", "val", "test"}
        assert result["network"]["test"]["balanced_acc"] == 0.5
        assert result["all_neighborhoods"] == {"total": 512, "correct": 511}
    else:
        assert result["baseline_majority"] == {}
        assert result["network"]["test"]["mae"] == 3.5
        assert "all_neighborhoods" not in result


def test_all_patches_covers_every_binary_neighborhood():
    patches = evaluation.all_patches([0, 1])

    assert patches.shape == (512, 3, 3)
    assert np.unique(patches.reshape(512, 9), axis=0).shape[0] == 512


def test_rollout_compares_each_step_with_simulator(monkeypatch):
    from pathlib import Path

    source = Path(__file__).resolve().parents[2] / "automata" / "examples" / "life.json"
    automaton = evaluation.load_automaton(source)
    meta = {"source": str(source), "kind": "discrete"}
    fake_predict = ModuleType("cellab.ml.predict")
    fake_predict.predict = lambda model, grids, info: evaluation.simulate_all(automaton, grids)
    monkeypatch.setitem(sys.modules, "cellab.ml.predict", fake_predict)
    grids = np.array([[[0, 1, 0], [1, 1, 0], [0, 0, 0]]])

    assert evaluation.rollout_accuracy(object(), meta, grids, steps=3) == [1.0, 1.0, 1.0]


def test_numeric_rollout_reports_mae(monkeypatch):
    from pathlib import Path

    source = Path(__file__).resolve().parents[2] / "automata" / "examples" / "diffusion.json"
    automaton = evaluation.load_automaton(source)
    meta = {"source": str(source), "kind": "numeric"}
    fake_predict = ModuleType("cellab.ml.predict")
    fake_predict.predict = lambda model, grids, info: np.zeros_like(grids)
    monkeypatch.setitem(sys.modules, "cellab.ml.predict", fake_predict)
    grids = np.array([[[0.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 0.0]]])
    expected = float(np.abs(evaluation.simulate_all(automaton, grids)).mean())

    assert evaluation.rollout_accuracy(object(), meta, grids, steps=1) == [expected]


def test_evaluate_command_highlights_test_score(tmp_path, monkeypatch, capsys):
    result = {
        "network": {name: {"balanced_acc": score} for name, score in
                    [("train", 1.0), ("val", 0.9), ("test", 0.8), ("big", 0.7)]},
        "baseline_same": {name: {"balanced_acc": 0.5} for name in
                          ["train", "val", "test"]},
        "baseline_majority": {name: {"balanced_acc": 0.5} for name in
                              ["train", "val", "test"]},
    }
    monkeypatch.setattr(evaluation, "evaluate", lambda model, dataset, out: result)

    assert main(["evaluate", "model.pt", "sample.npz", "--out", str(tmp_path / "out.json")]) == 0
    output = capsys.readouterr().out
    assert "TEST" in output
    assert "0.8000" in output
    assert "ramane la fel" in output
    assert "starea frecventa" in output
