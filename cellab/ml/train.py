"""Antrenarea rețelei și selectarea modelului pe setul de validare."""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from cellab.ml.dataset import load_dataset, part
from cellab.ml.encode import encode, state_indexes, target
from cellab.ml.model import CellNet


def pick_device(name="auto"):
    """pe ce antrenam: "cuda" (placa video, ex. pe kaggle), "cpu", sau "auto" = cuda daca exista"""
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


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


def update_batch(model, loss_fn, optimizer, x, y):
    """Aplică o actualizare a ponderilor și întoarce pierderea lotului."""
    optimizer.zero_grad()
    loss = loss_fn(model(x), y)
    loss.backward()
    optimizer.step()
    return loss.item()


def train_one_epoch(model, loss_fn, optimizer, x, y, batch_size, generator):
    """Antrenează modelul pe toate loturile și întoarce pierderea medie."""
    model.train()
    order = torch.randperm(len(x), generator=generator)
    order = order.to(x.device)
    total = 0.0
    for start in range(0, len(x), batch_size):
        batch = order[start:start + batch_size]
        total += update_batch(model, loss_fn, optimizer, x[batch], y[batch]) * len(batch)
    return total / len(x)


def validation_loss(model, loss_fn, x, y):
    """Calculează pierderea pe validare fără actualizarea modelului."""
    model.eval()
    with torch.no_grad():
        loss = loss_fn(model(x), y)
    return loss.item()


def train(
    dataset_path, epochs=30, batch_size=64, lr=0.001, patience=5, seed=0,
    out="models/model.pt", log=print, *, meta_override=None, train_size=None,
    optimizer_steps=None, device="auto",
):
    """Selectează modelul pe validare sau păstrează ultimul pas din bugetul fix."""
    if epochs < 1 or batch_size < 1 or patience < 1:
        raise ValueError("epochs, batch_size și patience trebuie să fie cel puțin 1")

    torch.manual_seed(seed)
    data = load_dataset(dataset_path)
    meta = dict(data["meta"], **(meta_override or {}))
    x_train, y_train = part(data, "train")
    x_val, y_val = part(data, "val")
    if len(x_train) == 0 or len(x_val) == 0:
        raise ValueError("Seturile de antrenare și validare trebuie să conțină grile")
    if train_size is not None:
        if not 1 <= train_size <= len(x_train):
            raise ValueError("train_size trebuie să fie între 1 și mărimea setului train")
        subset = np.random.default_rng(seed).permutation(len(x_train))[:train_size]
        x_train, y_train = x_train[subset], y_train[subset]
    if optimizer_steps is not None and optimizer_steps < 1:
        raise ValueError("optimizer_steps trebuie să fie cel puțin 1")

    device = pick_device(device)
    model = CellNet(meta).to(device)
    loss_fn = make_loss(meta, y_train).to(device)     # muta si ponderile pe acelasi device
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    train_inputs = encode(x_train, meta).to(device)
    train_targets = target(y_train, meta).to(device)
    val_inputs = encode(x_val, meta).to(device)
    val_targets = target(y_val, meta).to(device)
    generator = torch.Generator().manual_seed(seed)

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    settings = {"epochs": epochs, "batch_size": batch_size, "lr": lr, "seed": seed}
    if train_size is not None:
        settings["train_size"] = train_size
    if optimizer_steps is None:
        history = train_with_validation(
            model, loss_fn, optimizer, train_inputs, train_targets, val_inputs,
            val_targets, generator, epochs, batch_size, patience, out, log,
        )
    else:
        settings["optimizer_steps"] = optimizer_steps
        model.train()
        total_loss = 0.0
        for _ in range(optimizer_steps):
            batch = torch.randint(len(train_inputs), (batch_size,), generator=generator)
            batch = batch.to(device)
            total_loss += update_batch(
                model, loss_fn, optimizer, train_inputs[batch], train_targets[batch],
            )
        history = [{
            "epoch": 1,
            "optimizer_steps": optimizer_steps,
            "train_loss": total_loss / optimizer_steps,
            "val_loss": validation_loss(model, loss_fn, val_inputs, val_targets),
        }]
        torch.save(model.state_dict(), out)

    info = {"meta": meta, "history": history, "settings": settings}
    out.with_suffix(".json").write_text(json.dumps(info), encoding="utf-8")
    model.load_state_dict(torch.load(out, map_location=device, weights_only=True))
    model.to("cpu")          # predictia si evaluarea se fac pe cpu
    return model, meta, history


def train_with_validation(
    model, loss_fn, optimizer, train_inputs, train_targets, val_inputs,
    val_targets, generator, epochs, batch_size, patience, out, log,
):
    """Salvează ponderile cu cea mai mică pierdere pe validare."""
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

    return history
