"""Grafice pentru antrenare, predicții și rularea pe mai mulți pași."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cellab.core.model import State
from cellab.core.step import step
from cellab.io.load import load_automaton
from cellab.ml.dataset import load_dataset, part
from cellab.ml.predict import load_model, predict


def plot_loss(model_json, out):
    """Desenează loss-ul pe antrenare și validare pentru fiecare epocă."""
    history = json.loads(Path(model_json).read_text(encoding="utf-8"))["history"]
    epochs = []
    train_losses = []
    val_losses = []
    for row in history:
        epochs.append(row["epoch"])
        train_losses.append(row["train_loss"])
        val_losses.append(row["val_loss"])

    figure, axis = plt.subplots(figsize=(6, 4))
    axis.plot(epochs, train_losses, label="train")
    axis.plot(epochs, val_losses, label="validare")
    axis.set_xlabel("epoca")
    axis.set_ylabel("loss")
    axis.set_yscale("log")
    axis.legend()
    figure.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(figure)


def plot_prediction(x, predicted, true, out, title=""):
    """Arată grila curentă, rețeaua, simulatorul și celulele greșite."""
    mistakes = predicted != true
    images = [x, predicted, true, mistakes]
    names = ["acum", "retea", "simulator", "greseli"]
    low = min(float(np.min(image)) for image in images[:3])
    high = max(float(np.max(image)) for image in images[:3])
    figure, axes = plt.subplots(1, 4, figsize=(12, 3))
    for index, axis in enumerate(axes):
        if names[index] == "greseli":
            axis.imshow(images[index], cmap="Reds", vmin=0, vmax=1,
                        interpolation="nearest", aspect="auto")
        else:
            axis.imshow(images[index], cmap="viridis", vmin=low, vmax=high,
                        interpolation="nearest", aspect="auto")
        axis.set_title(names[index])
        axis.axis("off")
    figure.suptitle(title)
    figure.subplots_adjust(top=0.78)
    figure.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(figure)


def plot_rollout(scores, out, kind="discrete"):
    """Desenează acuratețea sau MAE în funcție de pasul de simulare."""
    figure, axis = plt.subplots(figsize=(6, 4))
    axis.plot(range(1, len(scores) + 1), scores, marker="o")
    axis.set_xlabel("pas")
    axis.set_ylabel("MAE" if kind == "numeric" else "acuratete celule")
    axis.set_xticks(range(1, len(scores) + 1))
    if kind != "numeric":
        axis.set_ylim(0, 1.05)
    axis.grid(alpha=0.25)
    figure.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(figure)


def rule30_rows(model, meta, first_grid, steps=30):
    """Așază 30 de pași Rule 30 unul sub altul pentru comparația vizuală."""
    automaton = load_automaton(meta["source"])
    simulator_grid = first_grid.copy()
    network_grid = first_grid.copy()
    current_rows = []
    predicted_rows = []
    true_rows = []
    for _ in range(steps):
        current_rows.append(simulator_grid[0].copy())
        simulator_grid = step(automaton, State(simulator_grid)).grid
        network_grid = predict(model, network_grid[None], meta)[0]
        predicted_rows.append(network_grid[0].copy())
        true_rows.append(simulator_grid[0].copy())
    return np.stack(current_rows), np.stack(predicted_rows), np.stack(true_rows)


def make_plots(model_path, dataset_path, result_path=None, out_dir="results"):
    """Scrie cele trei imagini pentru un model și întoarce căile lor."""
    model_path = Path(model_path)
    dataset_path = Path(dataset_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = dataset_path.stem
    if result_path is None:
        result_path = out_dir / f"{name}.json"
    report = json.loads(Path(result_path).read_text(encoding="utf-8"))
    model, meta = load_model(model_path)
    data = load_dataset(dataset_path)
    x_test, y_test = part(data, "test")

    loss_path = out_dir / f"{name}_loss.png"
    plot_loss(model_path.with_suffix(".json"), loss_path)

    if meta["rule_kind"] == "table" and x_test.shape[1] == 1:
        first_grid = np.zeros_like(x_test[0])
        first_grid[0, first_grid.shape[1] // 2] = meta["states"][1]
        current, predicted, true = rule30_rows(model, meta, first_grid)
    else:
        current = x_test[0]
        predicted = predict(model, x_test[:1], meta)[0]
        true = y_test[0]
    example_path = out_dir / f"{name}_example.png"
    title = meta["automaton_name"]
    if title == "automaton":
        title = name.replace("_", " ").title()
    plot_prediction(current, predicted, true, example_path, title)

    paths = {"loss": loss_path, "example": example_path}
    if "rollout" in report:
        rollout_path = out_dir / f"{name}_rollout.png"
        plot_rollout(report["rollout"], rollout_path, meta["kind"])
        paths["rollout"] = rollout_path
    return paths


def main(argv=None):
    """Generează imaginile din linia de comandă pentru un model și un set."""
    parser = argparse.ArgumentParser(prog="python -m cellab.ml.plots")
    parser.add_argument("model", help="checkpointul .pt al rețelei")
    parser.add_argument("dataset", help="setul .npz evaluat")
    parser.add_argument("--result", help="raportul de evaluare .json")
    parser.add_argument("--out-dir", default="results", help="directorul imaginilor")
    args = parser.parse_args(argv)
    paths = make_plots(args.model, args.dataset, args.result, args.out_dir)
    for path in paths.values():
        print("salvat in", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
