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
    meta = {"automaton_name": "Test", "kind": kind, "states": [0, 1]}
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

    output = tmp_path / "reports" / "sample.json"
    result = evaluation.evaluate(tmp_path / "sample.pt", dataset, out=output)

    assert json.loads(output.read_text(encoding="utf-8")) == result
    assert set(result["network"]) == {"train", "val", "test", "big"}
    assert set(result["baseline_same"]) == {"train", "val", "test"}
    if kind == "discrete":
        assert set(result["baseline_majority"]) == {"train", "val", "test"}
        assert result["network"]["test"]["balanced_acc"] == 0.5
    else:
        assert result["baseline_majority"] == {}
        assert result["network"]["test"]["mae"] == 3.5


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
