"""Verifică Livrabilul 3 prin comenzile folosite de utilizator."""

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from cellab.cli.commands import main
from cellab.ml import train as training


EXAMPLES = Path(__file__).resolve().parents[2] / "automata" / "examples"


@pytest.fixture(scope="module", autouse=True)
def limit_torch_threads():
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous_threads)


def train_example(name, tmp_path):
    dataset = str(tmp_path / "d.npz")
    model = str(tmp_path / "m.pt")
    assert main([
        "dataset", str(EXAMPLES / f"{name}.json"),
        "--simulations", "30", "--steps", "5", "--size", "8",
        "--big-size", "16", "--out", dataset,
    ]) == 0
    assert main([
        "train", dataset, "--epochs", "60", "--patience", "60", "--out", model,
    ]) == 0
    return dataset, model


def evaluate_example(name, tmp_path):
    dataset, model = train_example(name, tmp_path)
    report = tmp_path / "r.json"
    assert main(["evaluate", model, dataset, "--out", str(report)]) == 0
    assert report.is_file()
    return json.loads(report.read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", ["life", "brians_brain", "rule30", "diffusion"])
def test_network_beats_copy_baseline_on_test(name, tmp_path):
    report = evaluate_example(name, tmp_path)
    network = report["network"]["test"]
    baseline = report["baseline_same"]["test"]
    if name == "diffusion":
        assert network["mae"] < baseline["mae"]
    else:
        assert network["balanced_acc"] > baseline["balanced_acc"]


def test_stochastic_automaton_reports_probabilities(tmp_path):
    report = evaluate_example("forest_fire_random", tmp_path)
    probabilities = report["learned_probabilities"]
    for transition in ("empty_to_tree", "tree_to_fire"):
        assert 0.0 <= probabilities[transition] <= 1.0


def test_training_only_uses_train_and_validation(tmp_path, monkeypatch):
    requested_splits = []
    original_part = training.part

    def record_split(data, name):
        requested_splits.append(name)
        return original_part(data, name)

    monkeypatch.setattr(training, "part", record_split)
    _, model = train_example("life", tmp_path)
    history = json.loads(Path(model).with_suffix(".json").read_text(encoding="utf-8"))["history"]
    assert set(requested_splits) == {"train", "val"}
    assert len(history) == 60
    for epoch in history:
        assert set(epoch) == {"epoch", "train_loss", "val_loss"}
