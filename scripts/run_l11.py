"""Generează datele, antrenează, evaluează și desenează rezultatele Livrabilului 3."""

import argparse
from pathlib import Path

import torch

from cellab.ml.dataset import build_dataset, save_dataset
from cellab.ml.evaluate import evaluate
from cellab.ml.plots import make_plots
from cellab.ml.train import train

AUTOMATA = [
    "life", "brians_brain", "forest_fire", "forest_fire_random", "rule30", "diffusion",
    "cyclic", "crystal", "voter", "sandpile", "epidemic", "epidemic_random",
    "langton", "traffic", "traffic_random", "falling_sand",
    "schelling", "ecosystem",
]
FULL = {"simulations": 500, "steps": 20, "size": 32, "big_size": 64, "epochs": 50}
QUICK = {"simulations": 60, "steps": 8, "size": 16, "big_size": 32, "epochs": 8}
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def quiet(text):
    """Nu afișează liniile de la fiecare epocă."""
    pass


def run_one(name, settings, output_root=Path("."), device="auto"):
    """Generează datele, antrenează, evaluează și desenează un automat."""
    output_root = Path(output_root)
    data_path = output_root / "data" / "datasets" / f"{name}.npz"
    model_path = output_root / "models" / f"{name}.pt"
    results_dir = output_root / "results"
    result_path = results_dir / f"{name}.json"
    automaton_path = PROJECT_ROOT / "automata" / "examples" / f"{name}.json"

    data = build_dataset(
        automaton_path, settings["simulations"], settings["steps"],
        settings["size"], settings["big_size"], 0,
    )
    save_dataset(data, data_path)
    train(data_path, epochs=settings["epochs"], seed=0, out=model_path, log=quiet, device=device)
    report = evaluate(model_path, data_path, out=result_path)
    make_plots(model_path, data_path, result_path=result_path, out_dir=results_dir)
    return report


def table_row(name, report):
    """Formatează scorurile de TEST și verificările suplimentare într-un rând Markdown."""
    metric = "mae" if "mae" in report["network"]["test"] else "balanced_acc"
    baseline = report["baseline_same"]["test"][metric]
    network = report["network"]
    values = [f"{name}", f"{baseline:.4f}"]
    for split in ["train", "val", "test", "big"]:
        values.append(f"{network[split][metric]:.4f}")

    if "rollout" in report:
        values.append(f"{report['rollout'][-1]:.4f}")
    elif "learned_probabilities" in report:
        probabilities = report["learned_probabilities"]
        values.append(
            f"P(0→1)={probabilities['empty_to_tree']:.4f}; "
            f"P(1→2 fără foc vecin)={probabilities['tree_to_fire']:.4f}"
        )
    else:
        values.append("—")

    neighborhoods = report.get("all_neighborhoods")
    if neighborhoods is None:
        values.append("—")
    else:
        values.append(f"{neighborhoods['correct']}/{neighborhoods['total']}")
    return "| " + " | ".join(values) + " |"


def write_table(rows, out):
    """Scrie tabelul final, cu MAE pentru Diffusion și TEST drept rezultat raportat."""
    lines = [
        "# Rezultate Livrabilul 3",
        "",
        "Scorurile discrete sunt balanced_acc (mai mare e mai bine). "
        "Pentru diffusion scorurile și valoarea la pasul 10 sunt MAE (mai mic e mai bine). "
        "Baseline-ul este «rămâne la fel». Scorul raportat este cel de pe TEST.",
        "",
        "| automat | baseline (test) | retea train | retea val | retea TEST | "
        "grila mare | 10 pasi | toate vecinatatile |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |",
    ]
    for name, report in rows:
        lines.append(table_row(name, report))
    lines.append("")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def main(argv=None):
    """Rulează toate automatele sau selecția cerută și scrie tabelul final."""
    parser = argparse.ArgumentParser(prog="python scripts/run_l11.py")
    parser.add_argument("--quick", action="store_true", help="varianta mica, pentru laborator")
    parser.add_argument("--only", nargs="+", choices=AUTOMATA, default=AUTOMATA)
    parser.add_argument("--output-root", default=".", help="directorul pentru date, modele si rezultate")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                        help="auto = placa video (cuda) daca exista, altfel cpu")
    args = parser.parse_args(argv)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    settings = QUICK if args.quick else FULL
    rows = []
    for name in args.only:
        rows.append((name, run_one(name, settings, args.output_root, args.device)))
        print("gata:", name)
    table_path = write_table(rows, Path(args.output_root) / "results" / "tabel.md")
    print("salvat in", table_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
