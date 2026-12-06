"""Clasificarea evoluției pe termen lung din grila inițială."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn

from cellab.ml.dataset import load_dataset
from cellab.ml.encode import encode
from cellab.ml.labels import CLASS_COUNT, CYCLE, STABLE
from cellab.ml.train import train_one_epoch, validation_loss


class FateNet(nn.Module):
    """Prezice clasa stabilă (0) sau ciclică (1) din grila inițială."""

    def __init__(self, state_count, hidden=32):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(state_count, hidden, 3, padding=1, padding_mode="circular"),
            nn.ReLU(),
            nn.Conv2d(hidden, hidden, 3, padding=1, padding_mode="circular"),
            nn.ReLU(),
            nn.Conv2d(hidden, hidden, 3, padding=1, padding_mode="circular"),
            nn.ReLU(),
        )
        self.head = nn.Linear(hidden, CLASS_COUNT)

    def forward(self, x):
        """Calculează scorurile celor două clase pentru fiecare grilă."""
        features = self.features(x)
        average = features.mean(dim=(2, 3))
        return self.head(average)


def labeled_part(data, name):
    """Întoarce grilele și etichetele unui subset."""
    mask = data["split"] == name
    return data["x"][mask], data["label"][mask]


def density_threshold(density, labels):
    """Alege pe validare pragul pentru regula densitate mică → stabil."""
    thresholds = np.append(-1.0, np.unique(density))
    predictions = np.where(density[None, :] <= thresholds[:, None], STABLE, CYCLE)
    accuracies = np.mean(predictions == labels, axis=1)
    return float(thresholds[accuracies.argmax()])


def train_classifier(
    dataset_path, epochs=30, batch_size=64, lr=0.001, patience=5, seed=0, out=None
):
    """Antrenează FateNet și evaluează modelul și ambele baseline-uri pe test."""
    if min(epochs, batch_size, patience) < 1:
        raise ValueError("epochs, batch_size și patience trebuie să fie cel puțin 1")
    data = load_dataset(dataset_path)
    meta = data["meta"]
    x_train, y_train = labeled_part(data, "train")
    x_val, y_val = labeled_part(data, "val")
    x_test, y_test = labeled_part(data, "test")
    if min(len(x_train), len(x_val), len(x_test)) == 0:
        raise ValueError("Seturile de antrenare, validare și test trebuie să conțină grile")

    torch.manual_seed(seed)
    train_inputs = encode(x_train, meta)
    train_labels = torch.tensor(y_train, dtype=torch.long)
    val_inputs = encode(x_val, meta)
    val_labels = torch.tensor(y_val, dtype=torch.long)
    model = FateNet(train_inputs.shape[1])
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    generator = torch.Generator().manual_seed(seed)
    best_loss = float("inf")
    best_epoch = 0
    history = []
    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(
            model, loss_fn, optimizer, train_inputs, train_labels, batch_size, generator
        )
        val_loss = validation_loss(model, loss_fn, val_inputs, val_labels)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        if epoch == 1 or val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            best_weights = deepcopy(model.state_dict())
        elif epoch - best_epoch >= patience:
            break
    model.load_state_dict(best_weights)
    model.eval()

    # Starea de fundal este prima stare din metadatele generatorului de etichete.
    background = meta["states"][0]
    val_density = np.mean(x_val != background, axis=(1, 2))
    threshold = density_threshold(val_density, y_val)
    majority = int(np.bincount(y_train, minlength=CLASS_COUNT).argmax())

    with torch.no_grad():
        predictions = model(encode(x_test, meta)).argmax(dim=1).numpy()
    test_density = np.mean(x_test != background, axis=(1, 2))
    density_predictions = np.where(test_density <= threshold, STABLE, CYCLE)
    report = {
        "meta": meta,
        "settings": {
            "epochs": epochs, "batch_size": batch_size, "lr": lr,
            "patience": patience, "seed": seed,
        },
        "history": history,
        "best_epoch": best_epoch,
        "test_count": len(y_test),
        "test_class_counts": np.bincount(y_test, minlength=CLASS_COUNT).tolist(),
        "test_accuracy": float(np.mean(predictions == y_test)),
        "majority_baseline": {
            "class": majority,
            "test_accuracy": float(np.mean(majority == y_test)),
        },
        "density_baseline": {
            "stable_at_or_below": threshold,
            "test_accuracy": float(np.mean(density_predictions == y_test)),
        },
    }

    if out is None:
        name = Path(meta["source"]).stem
        out = Path("results") / f"{name}_fate.json"
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return model, report
