"""grile mari: reteaua antrenata pe grile mici, folosita pe grile pana la 1024 x 1024.

reteaua e complet convolutionala, deci merge pe orice marime. pentru fiecare marime
masuram acuratetea fata de simulator si cat dureaza un pas cu fiecare.

rulare: python -m cellab.ml.big_grids
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from cellab.core.model import State
from cellab.core.step import step
from cellab.io.load import load_automaton
from cellab.ml.dataset import random_grid

SIZES_2D = [64, 128, 256, 512, 1024]
LENGTHS_1D = [1000, 10000, 100000]
AUTOMATA_2D = ["life", "brians_brain", "forest_fire"]
AUTOMATA_1D = ["rule30"]
GRIDS_PER_SIZE = 5
ROLLOUT_STEPS = 50


def simulator_step(automaton, grids):
    """un pas cu simulatorul pentru fiecare grila"""
    result = []
    for grid in grids:
        result.append(step(automaton, State(grid)).grid)
    return np.stack(result)


def measure(model, meta, automaton, shape, rng):
    """acuratetea si timpii pentru cateva grile random de forma data"""
    from cellab.ml.predict import predict

    grids = []
    for _ in range(GRIDS_PER_SIZE):
        density = rng.uniform(0.1, 0.6)
        grids.append(random_grid(automaton, shape, density, rng))
    grids = np.stack(grids)

    start = time.perf_counter()
    true_grids = simulator_step(automaton, grids)
    simulator_time = time.perf_counter() - start

    start = time.perf_counter()
    predicted = predict(model, grids, meta)
    network_time = time.perf_counter() - start

    accuracy = float(np.mean(predicted == true_grids))
    return {
        "shape": list(shape),
        "accuracy": accuracy,
        "simulator_seconds": simulator_time / GRIDS_PER_SIZE,
        "network_seconds": network_time / GRIDS_PER_SIZE,
    }


def measure_automaton(name, model_dir, rng):
    """masuratorile pe toate marimile pentru un automat"""
    from cellab.ml.predict import load_model

    model, meta = load_model(Path(model_dir) / (name + ".pt"))
    automaton = load_automaton(meta["source"])
    rows = []
    if meta["grid_size"][0] == 1:
        for length in LENGTHS_1D:
            rows.append(measure(model, meta, automaton, (1, length), rng))
    else:
        for size in SIZES_2D:
            rows.append(measure(model, meta, automaton, (size, size), rng))
    return rows


def column(rows, key):
    """o lista cu valoarea key din fiecare rand"""
    values = []
    for row in rows:
        values.append(row[key])
    return values


def cell_counts(rows):
    """numarul de celule pentru fiecare marime de grila"""
    values = []
    for row in rows:
        values.append(row["shape"][0] * row["shape"][1])
    return values


def plot_accuracy(results, out):
    """acuratetea retelei fata de simulator, in functie de numarul de celule"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure(figsize=(7, 4))
    for name in results:
        rows = results[name]
        plt.plot(cell_counts(rows), column(rows, "accuracy"), marker="o", label=name)
    plt.xscale("log")
    plt.xlabel("numar de celule")
    plt.ylabel("acuratete fata de simulator")
    plt.legend()
    plt.savefig(out, dpi=120, bbox_inches="tight")
    plt.close()


def plot_time(results, out):
    """cat dureaza un pas cu reteaua si cu simulatorul"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure(figsize=(7, 4))
    for name in results:
        rows = results[name]
        cells = cell_counts(rows)
        plt.plot(cells, column(rows, "network_seconds"), marker="o", label=name + " retea")
        plt.plot(cells, column(rows, "simulator_seconds"), marker="x", linestyle="--",
                 label=name + " simulator")
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("numar de celule")
    plt.ylabel("secunde pe pas (o grila)")
    plt.legend(fontsize=7)
    plt.savefig(out, dpi=120, bbox_inches="tight")
    plt.close()


def big_life_rollout(model_dir, out_dir, size=1024, steps=ROLLOUT_STEPS):
    """life pe 1024 x 1024: 50 de pasi cu reteaua, 50 cu simulatorul, plus diferentele"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from cellab.ml.predict import load_model, rollout

    model, meta = load_model(Path(model_dir) / "life.pt")
    automaton = load_automaton(meta["source"])
    rng = np.random.default_rng(0)
    start_grid = random_grid(automaton, (size, size), 0.3, rng)
    network_grid = rollout(model, start_grid, steps, meta)[-1]
    state = State(start_grid)
    for _ in range(steps):
        state = step(automaton, state)
    differences = network_grid != state.grid

    figure, axes = plt.subplots(1, 3, figsize=(15, 5))
    images = [network_grid, state.grid, differences]
    titles = ["retea, 50 de pasi", "simulator, 50 de pasi", "diferente"]
    for i in range(3):
        axes[i].imshow(images[i], cmap="binary", interpolation="nearest")
        axes[i].set_title(titles[i])
        axes[i].axis("off")
    figure.savefig(Path(out_dir) / "big_grids_life_1024.png", dpi=150, bbox_inches="tight")
    plt.close(figure)
    return int(np.sum(differences))


def main(argv=None):
    """masoara toate automatele si scrie results/big_grids.json si graficele"""
    parser = argparse.ArgumentParser(prog="python -m cellab.ml.big_grids")
    parser.add_argument("--models", default="models", help="folderul cu modelele .pt")
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    results = {}
    for name in AUTOMATA_2D + AUTOMATA_1D:
        results[name] = measure_automaton(name, args.models, rng)
        print("gata:", name)
    plot_accuracy(results, out_dir / "big_grids_accuracy.png")
    plot_time(results, out_dir / "big_grids_time.png")
    wrong_cells = big_life_rollout(args.models, out_dir)
    report = {"sizes": results, "life_1024_rollout_wrong_cells": wrong_cells}
    (out_dir / "big_grids.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("celule gresite dupa 50 de pasi pe 1024 x 1024:", wrong_cells)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
