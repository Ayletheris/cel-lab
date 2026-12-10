"""Experimenteaza predictia urmatorului bit din coloana centrala Rule 30."""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from cellab.core.model import State
from cellab.core.step import step
from cellab.io.load import load_automaton
from cellab.ml.train import train_one_epoch


ROOT = Path(__file__).resolve().parents[2]


def center_column(generations):
    """Intoarce bitul initial si bitii din centrul generatiilor urmatoare."""
    if generations < 0:
        raise ValueError("Numarul de generatii trebuie sa fie nenegativ.")
    automaton = load_automaton(ROOT / "automata/examples/rule30.json")
    width = 2 * generations + 3
    center = width // 2
    automaton.grid_size = [1, width]
    grid = np.zeros((1, width), dtype=int)
    grid[0, center] = 1
    state = State(grid)
    column = [1]
    for _ in range(generations):
        state = step(automaton, state)
        column.append(int(state.grid[0, center]))
    return np.array(column)


def windows(column, k):
    """Asociaza fiecare fereastra de k biti cu bitul imediat urmator."""
    if not 0 < k < len(column):
        raise ValueError("k trebuie sa fie intre 1 si lungimea coloanei minus 1.")
    examples = np.lib.stride_tricks.sliding_window_view(column, k + 1)
    return examples[:, :-1].copy(), examples[:, -1].copy()


def evaluate_window(column, k, epochs, batch_size, seed):
    """Antreneaza pe primul segment si evalueaza modelul de la ultima epoca."""
    inputs, targets = windows(column, k)
    train_end = 70 * len(targets) // 100
    val_end = 85 * len(targets) // 100
    if not 0 < train_end < val_end < len(targets):
        raise ValueError("Sunt necesare exemple in toate cele trei seturi.")
    parts = {
        "train": slice(0, train_end),
        "val": slice(train_end, val_end),
        "test": slice(val_end, None),
    }

    x = torch.as_tensor(inputs, dtype=torch.float32)
    y = torch.as_tensor(targets, dtype=torch.long)
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = nn.Sequential(nn.Linear(k, 64), nn.ReLU(), nn.Linear(64, 2))
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    for _ in range(epochs):
        train_one_epoch(
            model, loss_fn, optimizer, x[:train_end], y[:train_end],
            batch_size, generator,
        )

    majority_bit = int(np.bincount(targets[:train_end], minlength=2).argmax())
    model.eval()
    with torch.no_grad():
        predictions = model(x).argmax(dim=1).numpy()

    scores = {"k": k, "majority_bit": majority_bit}
    for name, part in parts.items():
        actual = targets[part]
        scores[name] = {
            "examples": len(actual),
            "accuracy": float(np.mean(predictions[part] == actual)),
            "majority_baseline": float(np.mean(actual == majority_bit)),
            "majority_fraction": float(np.bincount(actual).max() / len(actual)),
        }
    return scores


def main():
    """Ruleaza experimentul complet si scrie acuratetile in results."""
    generations = 3000
    epochs = 200
    batch_size = 64
    seed = 0
    torch.set_num_threads(1)
    column = center_column(generations)
    report = {
        "generations": generations,
        "epochs": epochs,
        "batch_size": batch_size,
        "seed": seed,
        "results": [
            evaluate_window(column, k, epochs, batch_size, seed)
            for k in (8, 16, 32, 64)
        ],
    }
    output = ROOT / "results/rule30_center.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
