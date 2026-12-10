"""Măsoară efectul vecinilor și al numărului de perechi de train pe Life."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from matplotlib.figure import Figure
import torch

from cellab.ml.dataset import load_dataset, part
from cellab.ml.metrics import baseline_same, metrics
from cellab.ml.predict import predict
from cellab.ml.train import train


def save_plot(report, path):
    """Desenează ambele experimente pe aceeași scară de acuratețe."""
    figure = Figure(figsize=(10, 4), layout="constrained")
    neighbors, sizes = figure.subplots(1, 2, sharey=True)
    control = report["neighbors"]
    baseline = control["baseline_same"]
    bars = neighbors.bar(
        ["Copiere", "Rază 0", "Rază 1"],
        [baseline, control["radius_0"], control["radius_1"]],
        color=["#64748b", "#d97706", "#2563eb"],
    )
    neighbors.bar_label(bars, fmt="%.4f", padding=3)
    neighbors.set(title="Efectul vecinilor", ylabel="Balanced accuracy pe TEST", ylim=(0, 1.12))

    counts = [row["train_pairs"] for row in report["data_size"]]
    scores = [row["balanced_acc"] for row in report["data_size"]]
    sizes.plot(counts, scores, "o-", color="#2563eb", label="CellNet (rază 1)")
    sizes.axhline(baseline, linestyle="--", color="#64748b", label="Copiere")
    sizes.set(xscale="log", xlabel="Perechi de antrenare", title="Efectul volumului de date")
    sizes.set_xticks(counts, labels=[str(count) for count in counts], rotation=30, ha="right")
    sizes.annotate(
        f"{scores[0]:.6f}", (counts[0], scores[0]), xytext=(3, 10),
        textcoords="offset points", color="#1e40af",
    )
    sizes.legend(loc="lower right")
    for axis in (neighbors, sizes):
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
    figure.savefig(path, dpi=160)


def run(dataset_path, output_dir):
    """Folosește subseturi incluse unul în altul și un singur set TEST."""
    data = load_dataset(dataset_path)
    meta = data["meta"]
    train_count = int((data["split"] == "train").sum())
    if meta["automaton_name"] != "Game of Life" or meta["radius"] != 1 or train_count <= 1000:
        raise ValueError("Este necesar un dataset Life cu rază 1 și peste 1000 de perechi de train.")
    x_test, y_test = part(data, "test")
    settings = {"optimizer_steps": 2000, "batch_size": 16, "lr": 0.001, "seed": 0}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    def score(train_size, radius, checkpoint):
        model, model_meta, _ = train(
            dataset_path, **settings, train_size=train_size,
            meta_override={"radius": radius}, out=checkpoint,
        )
        return metrics(predict(model, x_test, model_meta), y_test, model_meta)["balanced_acc"]

    with TemporaryDirectory(dir=output_dir) as temporary:
        checkpoint = Path(temporary) / "control.pt"
        no_neighbors = score(train_count, 0, checkpoint)
        data_size = []
        for count in (10, 50, 200, 1000, train_count):
            accuracy = score(count, 1, checkpoint)
            data_size.append({"train_pairs": count, "balanced_acc": accuracy})
            print(f"{count} perechi: {accuracy:.8f} pe TEST", flush=True)

    report = {
        "dataset": {**meta, "test_pairs": len(x_test)},
        "settings": settings,
        "neighbors": {
            "baseline_same": metrics(baseline_same(x_test), y_test, meta)["balanced_acc"],
            "radius_0": no_neighbors,
            "radius_1": data_size[-1]["balanced_acc"],
        },
        "data_size": data_size,
    }
    save_plot(report, output_dir / "data_size.png")
    (output_dir / "control.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    run(args.dataset, args.output_dir)


if __name__ == "__main__":
    main()
