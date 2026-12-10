"""evaluare pe statistici, pentru automatele aleatoare si nelocale.

la schelling sau la ecosistem nimeni nu poate ghici exact unde se muta un agent.
de aceea nu comparam celula cu celula, ci rulam simulatorul si reteaua singure,
din aceleasi grile de start, si comparam numerele: cate celule are fiecare stare,
segregarea (schelling), cati iepuri si cate vulpi sunt (ecosistem).

rulare: python -m cellab.ml.statistics models/schelling.pt data/datasets/schelling.npz
"""

import argparse
import json
from pathlib import Path

import numpy as np

from cellab.core.agents import population, segregation
from cellab.core.model import State
from cellab.core.step import step
from cellab.io.load import load_automaton
from cellab.ml.dataset import load_dataset, part
from cellab.ml.start_grids import agent_model

RUNS = 20
STEPS = 50


def stats(grid, meta, model_name):
    """numerele pe care le comparam: celule pe stari plus metrica proprie automatului"""
    values = {}
    for state in meta["states"]:
        values["state_" + str(state)] = int(np.sum(grid == state))
    if model_name == "schelling":
        values["segregation"] = segregation(grid, meta["boundary"])
    if model_name == "ecosystem":
        rabbits, foxes = population(grid)
        values["rabbits"] = rabbits
        values["foxes"] = foxes
    return values


def run_both(model, meta, automaton, start_grid, steps, rng):
    """ruleaza simulatorul si reteaua din aceeasi grila; intoarce cele doua curbe"""
    from cellab.ml.predict import sample_step

    model_name = agent_model(automaton)
    simulator_grid = start_grid.copy()
    network_grid = start_grid.copy()
    simulator_curve = []
    network_curve = []
    for _ in range(steps):
        simulator_grid = step(automaton, State(simulator_grid), rng).grid
        network_grid = sample_step(model, network_grid, meta, rng)
        simulator_curve.append(stats(simulator_grid, meta, model_name))
        network_curve.append(stats(network_grid, meta, model_name))
    return simulator_curve, network_curve


def compare_runs(model, meta, automaton, start_grids, steps=STEPS, seed=0):
    """pentru fiecare grila de start (din test): curba simulatorului si a retelei"""
    rng = np.random.default_rng(seed)
    simulator_curves = []
    network_curves = []
    for start_grid in start_grids:
        simulator_curve, network_curve = run_both(model, meta, automaton, start_grid, steps, rng)
        simulator_curves.append(simulator_curve)
        network_curves.append(network_curve)
    return simulator_curves, network_curves


def curve_matrix(curves, name):
    """din lista de curbe face o matrice (rulari, pasi) pentru o singura statistica"""
    rows = []
    for curve in curves:
        row = []
        for values in curve:
            row.append(values[name])
        rows.append(row)
    return np.array(rows, dtype=float)


def relative_error(simulator_values, network_values):
    """diferenta dintre medii la ultimul pas, impartita la valoarea simulatorului"""
    simulator_mean = float(simulator_values[:, -1].mean())
    network_mean = float(network_values[:, -1].mean())
    difference = abs(network_mean - simulator_mean)
    if abs(simulator_mean) < 1:
        return difference
    return difference / abs(simulator_mean)


def summarize(simulator_curves, network_curves):
    """pentru fiecare statistica: media la ultimul pas si eroarea relativa"""
    summary = {}
    names = list(simulator_curves[0][0].keys())
    for name in names:
        simulator_values = curve_matrix(simulator_curves, name)
        network_values = curve_matrix(network_curves, name)
        summary[name] = {
            "simulator_last": float(simulator_values[:, -1].mean()),
            "network_last": float(network_values[:, -1].mean()),
            "relative_error": relative_error(simulator_values, network_values),
        }
    return summary


def agent_drift(network_curves, start_grids, meta):
    """cat aluneca numarul de celule nevide la retea (simulatorul il pastreaza la schelling)"""
    background = meta["states"][0]
    start_counts = []
    for grid in start_grids:
        start_counts.append(int(np.sum(grid != background)))
    end_counts = []
    for curve in network_curves:
        last = curve[-1]
        total = 0
        for state in meta["states"]:
            if state != background:
                total = total + last["state_" + str(state)]
        end_counts.append(total)
    return {"start_mean": float(np.mean(start_counts)), "network_end_mean": float(np.mean(end_counts))}


def plot_curves(simulator_curves, network_curves, name, out):
    """media si banda min-max pe toate rularile, simulatorul fata de retea"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    simulator_values = curve_matrix(simulator_curves, name)
    network_values = curve_matrix(network_curves, name)
    steps = np.arange(1, simulator_values.shape[1] + 1)
    plt.figure(figsize=(6, 4))
    for values, label in [(simulator_values, "simulator"), (network_values, "retea")]:
        plt.plot(steps, values.mean(axis=0), label=label)
        plt.fill_between(steps, values.min(axis=0), values.max(axis=0), alpha=0.2)
    plt.xlabel("pas")
    plt.ylabel(name)
    plt.legend()
    plt.savefig(out, dpi=120, bbox_inches="tight")
    plt.close()


def main_statistic(summary):
    """statistica pe care o desenam: metrica proprie daca exista, altfel prima stare"""
    for name in ["segregation", "rabbits"]:
        if name in summary:
            return name
    names = list(summary.keys())
    return names[1]


def run_statistics(model_path, dataset_path, out_dir="results", runs=RUNS, steps=STEPS):
    """ruleaza comparatia, scrie <nume>_stats.json si <nume>_stats.png"""
    from cellab.ml.predict import load_model

    model, meta = load_model(model_path)
    data = load_dataset(dataset_path)
    x_test, _ = part(data, "test")
    automaton = load_automaton(meta["source"])
    start_grids = x_test[:runs]
    simulator_curves, network_curves = compare_runs(model, meta, automaton, start_grids, steps)
    summary = summarize(simulator_curves, network_curves)
    result = {
        "runs": len(start_grids),
        "steps": steps,
        "statistics": summary,
        "agent_drift": agent_drift(network_curves, start_grids, meta),
    }
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = Path(dataset_path).stem
    (out_dir / (name + "_stats.json")).write_text(json.dumps(result, indent=2), encoding="utf-8")
    plot_curves(simulator_curves, network_curves, main_statistic(summary), out_dir / (name + "_stats.png"))
    if "foxes" in summary:
        plot_curves(simulator_curves, network_curves, "foxes", out_dir / (name + "_stats_foxes.png"))
    return result


def main(argv=None):
    """linia de comanda: model, set de date si folderul pentru rezultate"""
    parser = argparse.ArgumentParser(prog="python -m cellab.ml.statistics")
    parser.add_argument("model")
    parser.add_argument("dataset")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--runs", type=int, default=RUNS)
    parser.add_argument("--steps", type=int, default=STEPS)
    args = parser.parse_args(argv)
    result = run_statistics(args.model, args.dataset, args.out_dir, args.runs, args.steps)
    for name in result["statistics"]:
        values = result["statistics"][name]
        print(name, round(values["simulator_last"], 3), round(values["network_last"], 3),
              "eroare relativa", round(values["relative_error"], 3))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
