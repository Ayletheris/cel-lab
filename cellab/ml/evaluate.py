"""Evaluarea modelului și a predicțiilor de bază pe seturile de grile."""

import itertools
import json
from pathlib import Path

import numpy as np

from cellab.core.model import State
from cellab.core.step import step
from cellab.io.load import load_automaton
from cellab.ml.dataset import load_dataset, part
from cellab.ml.metrics import baseline_majority, baseline_same, metrics


def simulate_all(automaton, grids):
    """Simulează un pas pentru fiecare grilă și întoarce grilele următoare."""
    next_grids = []
    for grid in grids:
        next_state = step(automaton, State(grid))
        next_grids.append(next_state.grid)
    return np.stack(next_grids)


def rollout_accuracy(model, meta, x_test, steps=10, count=50):
    """Compară evoluția rețelei cu simulatorul la fiecare pas; numeric întoarce MAE."""
    from cellab.ml.predict import predict

    automaton = load_automaton(meta["source"])
    simulator_grids = x_test[:count].copy()
    network_grids = x_test[:count].copy()
    scores = []
    for _ in range(steps):
        simulator_grids = simulate_all(automaton, simulator_grids)
        network_grids = predict(model, network_grids, meta)
        if meta["kind"] == "numeric":
            scores.append(float(np.abs(simulator_grids - network_grids).mean()))
        else:
            scores.append(float((simulator_grids == network_grids).mean()))
    return scores


def all_patches(states):
    """Construiește toate vecinătățile 3×3 posibile pentru stările primite."""
    patches = []
    for values in itertools.product(states, repeat=9):
        patches.append(np.array(values).reshape(3, 3))
    return np.stack(patches)


def all_neighborhoods_test(model, meta):
    """Numără centrele prezise corect pentru toate vecinătățile 3×3."""
    from cellab.ml.model import CellNet
    from cellab.ml.predict import predict

    automaton = load_automaton(meta["source"])
    automaton.boundary = "fixed"
    fixed_meta = dict(meta)
    fixed_meta["boundary"] = "fixed"
    fixed_model = CellNet(fixed_meta)
    fixed_model.load_state_dict(model.state_dict())
    fixed_model.eval()
    patches = all_patches(meta["states"])
    true_centers = simulate_all(automaton, patches)[:, 1, 1]
    predicted_centers = predict(fixed_model, patches, fixed_meta)[:, 1, 1]
    correct = int(np.sum(predicted_centers == true_centers))
    return {"total": len(patches), "correct": correct}


def is_forest_fire(meta):
    """learned_probabilities stie doar regulile de la forest fire"""
    return meta["automaton_name"].startswith("Forest Fire")


def evaluate(model_path, dataset_path, out=None):
    """Calculează scorurile pe train, validare și test; testul este cel raportat."""
    from cellab.ml.predict import load_model, predict

    model, meta = load_model(model_path)
    data = load_dataset(dataset_path)
    _, y_train = part(data, "train")
    result = {
        "automaton": meta["automaton_name"],
        "network": {},
        "baseline_same": {},
        "baseline_majority": {},
    }
    for name in ["train", "val", "test"]:
        x, y = part(data, name)
        result["network"][name] = metrics(predict(model, x, meta), y, meta)
        result["baseline_same"][name] = metrics(baseline_same(x), y, meta)
        if meta["kind"] == "discrete":
            majority = baseline_majority(x, y_train)
            result["baseline_majority"][name] = metrics(majority, y, meta)

    big_predicted = predict(model, data["big_x"], meta)
    result["network"]["big"] = metrics(big_predicted, data["big_y"], meta)
    x_test, y_test = part(data, "test")
    if meta["stochastic"]:
        from cellab.ml.probability import compare_transitions, learned_probabilities

        result["transitions"] = compare_transitions(model, x_test, y_test, meta)
        if is_forest_fire(meta):
            result["learned_probabilities"] = learned_probabilities(model, x_test, meta)
    else:
        result["rollout"] = rollout_accuracy(model, meta, x_test)
        is_2d = meta["grid_size"][0] > 1
        has_3x3_neighborhood = meta["kind"] == "discrete" and meta["radius"] == 1
        if is_2d and has_3x3_neighborhood and len(meta["states"]) ** 9 <= 20_000:
            result["all_neighborhoods"] = all_neighborhoods_test(model, meta)

    if out is None:
        out = "results/" + Path(dataset_path).stem + ".json"
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
