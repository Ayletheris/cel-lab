"""Evaluarea modelului și a predicțiilor de bază pe seturile de grile."""

import json
from pathlib import Path

from cellab.ml.dataset import load_dataset, part
from cellab.ml.metrics import baseline_majority, baseline_same, metrics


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
    if out is None:
        out = "results/" + Path(dataset_path).stem + ".json"
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
