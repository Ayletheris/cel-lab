"""Verifică antrenarea și predicțiile modelelor pentru grile."""

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cellab.ml.dataset import build_dataset, load_dataset, part, save_dataset
from cellab.ml.encode import decode, encode, target
from cellab.ml.model import CellNet
from cellab.ml.predict import load_model, predict, rollout
from cellab.ml.train import make_loss, train, train_one_epoch


LIFE_PATH = Path(__file__).resolve().parents[2] / "automata" / "examples" / "life.json"
LIFE_META = {"kind": "discrete", "states": [0, 1], "radius": 1, "boundary": "toroidal"}


@pytest.fixture(scope="module", autouse=True)
def limit_torch_threads():
    """Limitează paralelismul pentru loturile mici și restaurează setarea."""
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous_threads)


@pytest.fixture
def life_dataset(tmp_path):
    """Salvează un set Life mic, cu simulări separate pe subseturi."""
    path = tmp_path / "life.npz"
    data = build_dataset(LIFE_PATH, simulations=10, steps=5, size=8)
    save_dataset(data, path)
    return path


@pytest.mark.parametrize(
    ("meta", "cells"),
    [
        ({"kind": "discrete", "states": [0, 1]}, [[0, 1], [1, 0]]),
        ({"kind": "discrete", "states": [0, 1, 2]}, [[2, 1], [0, 2]]),
        ({"kind": "numeric"}, [[0.0, 12.345], [75.7, 100.0]]),
    ],
)
def test_encode_decode_roundtrip(meta, cells):
    grids = np.array([cells])
    decoded = decode(encode(grids, meta), meta)
    assert decoded.shape == grids.shape
    if meta["kind"] == "numeric":
        assert np.allclose(decoded, grids)
    else:
        assert np.array_equal(decoded, grids)


@pytest.mark.parametrize(("height", "width"), [(8, 8), (32, 32), (1, 50)])
def test_output_shape(height, width):
    model = CellNet(LIFE_META)
    inputs = torch.zeros(2, 2, height, width)
    with torch.no_grad():
        assert model(inputs).shape == inputs.shape


def test_can_overfit_tiny_set(life_dataset):
    data = load_dataset(life_dataset)
    meta = data["meta"]
    x, y = part(data, "train")
    grids, expected = x[:20], y[:20]
    assert grids.shape == (20, 8, 8)

    torch.manual_seed(0)
    model = CellNet(meta)
    loss_fn = make_loss(meta, expected)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    inputs, targets = encode(grids, meta), target(expected, meta)
    generator = torch.Generator().manual_seed(0)
    for _ in range(300):
        train_one_epoch(model, loss_fn, optimizer, inputs, targets, len(grids), generator)

    assert np.array_equal(predict(model, grids, meta), expected)


def test_same_seed_same_result(life_dataset, tmp_path):
    _, _, first = train(
        life_dataset, epochs=3, batch_size=8, seed=7, out=tmp_path / "first.pt"
    )
    _, _, second = train(
        life_dataset, epochs=3, batch_size=8, seed=7, out=tmp_path / "second.pt"
    )
    assert len(first) == 3
    assert first == second


def test_save_load_same_predictions(life_dataset, tmp_path):
    checkpoint = tmp_path / "model.pt"
    model, meta, _ = train(life_dataset, epochs=3, batch_size=8, out=checkpoint)
    restored, restored_meta = load_model(checkpoint)
    grids, _ = part(load_dataset(life_dataset), "test")

    assert restored_meta == meta
    assert np.array_equal(predict(restored, grids, restored_meta), predict(model, grids, meta))


def test_fixed_steps_with_small_subset_and_radius_override(life_dataset, tmp_path, monkeypatch):
    optimizer_step = torch.optim.Adam.step
    updates = []

    def count_step(optimizer, *args, **kwargs):
        updates.append(1)
        return optimizer_step(optimizer, *args, **kwargs)

    monkeypatch.setattr(torch.optim.Adam, "step", count_step)
    checkpoint = tmp_path / "radius_0.pt"
    train(
        life_dataset, epochs=1, batch_size=8, patience=1, out=checkpoint,
        meta_override={"radius": 0}, train_size=2, optimizer_steps=7,
    )
    restored, meta = load_model(checkpoint)
    assert len(updates) == 7
    assert meta["radius"] == 0
    assert restored.net[0].kernel_size == (1, 1)
    assert load_dataset(life_dataset)["meta"]["radius"] == 1


def test_rollout_shape():
    model = CellNet(LIFE_META)
    grid = np.zeros((8, 8), dtype=int)
    grids = rollout(model, grid, 3, LIFE_META)
    assert len(grids) == 3
    assert all(prediction.shape == grid.shape for prediction in grids)
