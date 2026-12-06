"""Antrenarea rețelei și selectarea modelului pe setul de validare."""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from cellab.ml.dataset import load_dataset, part
from cellab.ml.encode import encode, state_indexes, target
from cellab.ml.model import CellNet


def class_weights(y, meta):
    """Calculează ponderi mai mari pentru stările rare din antrenare."""
    indexes = state_indexes(y, meta["states"])
    counts = np.bincount(indexes.ravel(), minlength=len(meta["states"]))
    counts = np.maximum(counts, 1)
    weights = counts.sum() / counts / len(counts)
    return torch.tensor(np.sqrt(weights), dtype=torch.float32)


def make_loss(meta, y_train):
    """Alege funcția de pierdere potrivită automatului."""
    if meta["kind"] == "numeric":
        return nn.MSELoss()
    if meta["stochastic"]:
        # Ponderile de clasă ar distorsiona probabilitățile învățate.
        return nn.CrossEntropyLoss()
    return nn.CrossEntropyLoss(weight=class_weights(y_train, meta))


def train_one_epoch(model, loss_fn, optimizer, x, y, batch_size, generator):
    """Antrenează modelul pe toate loturile și întoarce pierderea medie."""
    model.train()
    order = torch.randperm(len(x), generator=generator)
    total = 0.0
    for start in range(0, len(x), batch_size):
        batch = order[start:start + batch_size]
        loss = loss_fn(model(x[batch]), y[batch])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item() * len(batch)
    return total / len(x)


def validation_loss(model, loss_fn, x, y):
    """Calculează pierderea pe validare fără actualizarea modelului."""
    model.eval()
    with torch.no_grad():
        loss = loss_fn(model(x), y)
    return loss.item()


def train(
    dataset_path, epochs=30, batch_size=64, lr=0.001, patience=5, seed=0,
    out="models/model.pt", log=print,
):
    """Antrenează rețeaua și întoarce modelul cu cea mai bună validare."""
    if epochs < 1 or batch_size < 1 or patience < 1:
        raise ValueError("epochs, batch_size și patience trebuie să fie cel puțin 1")

    torch.manual_seed(seed)
    data = load_dataset(dataset_path)
    meta = data["meta"]
    x_train, y_train = part(data, "train")
    x_val, y_val = part(data, "val")
    if len(x_train) == 0 or len(x_val) == 0:
        raise ValueError("Seturile de antrenare și validare trebuie să conțină grile")

    model = CellNet(meta)
    loss_fn = make_loss(meta, y_train)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    train_inputs = encode(x_train, meta)
    train_targets = target(y_train, meta)
    val_inputs = encode(x_val, meta)
    val_targets = target(y_val, meta)
    generator = torch.Generator().manual_seed(seed)

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    best_loss = None
    epochs_without_progress = 0
    history = []
    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(
            model, loss_fn, optimizer, train_inputs, train_targets, batch_size, generator
        )
        val_loss = validation_loss(model, loss_fn, val_inputs, val_targets)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        log(f"epoca {epoch}: train {train_loss:.4f}  val {val_loss:.4f}")
        if best_loss is None or val_loss < best_loss:
            best_loss = val_loss
            epochs_without_progress = 0
            torch.save(model.state_dict(), out)
        else:
            epochs_without_progress += 1
            if epochs_without_progress == patience:
                break

    settings = {"epochs": epochs, "batch_size": batch_size, "lr": lr, "seed": seed}
    info = {"meta": meta, "history": history, "settings": settings}
    out.with_suffix(".json").write_text(json.dumps(info), encoding="utf-8")
    model.load_state_dict(torch.load(out, weights_only=True))
    return model, meta, history
