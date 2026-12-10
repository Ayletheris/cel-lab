"""Generează datele, antrenează, evaluează și desenează rezultatele Livrabilului 3."""

import argparse
from pathlib import Path

import torch

from cellab.ml.dataset import build_dataset, save_dataset
from cellab.ml.evaluate import evaluate
from cellab.ml.plots import make_plots
from cellab.ml.statistics import run_statistics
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
CATEGORIES = {
    "A": ["life", "brians_brain", "forest_fire", "cyclic", "crystal", "voter", "rule30",
          "diffusion", "sandpile"],
    "B": ["forest_fire_random", "epidemic_random", "traffic_random"],
    "C": ["epidemic"],
    "D": ["langton", "traffic", "falling_sand"],
    "E": ["schelling", "ecosystem"],
}
# automatele la care comparam si statisticile (aleatoare sau nelocale)
STATISTICS_AUTOMATA = CATEGORIES["B"] + CATEGORIES["E"]
# cate un automat din fiecare categorie, pentru demo
DEMO = ["life", "forest_fire_random", "epidemic", "langton", "schelling"]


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
    if name in STATISTICS_AUTOMATA:
        report["statistics"] = run_statistics(model_path, data_path, results_dir)
    return report


def category_of(name):
    """categoria automatului (a, b, c, d sau e), ca in cardul toate 0"""
    for category in CATEGORIES:
        if name in CATEGORIES[category]:
            return category
    return "-"


def transition_gap(transitions):
    """cea mai mare diferenta intre probabilitatile retelei si frecventele din simulator"""
    gap = 0.0
    for from_state in transitions:
        simulator = transitions[from_state]["simulator"]
        network = transitions[from_state]["network"]
        for to_state in simulator:
            difference = abs(simulator[to_state] - network[to_state])
            if difference > gap:
                gap = difference
    return gap


def steps_or_probabilities(report):
    """coloana "10 pasi": acuratetea dupa 10 pasi, sau verificarea probabilitatilor"""
    if "rollout" in report:
        return f"{report['rollout'][-1]:.4f}"
    if "learned_probabilities" in report:
        probabilities = report["learned_probabilities"]
        return (f"P(0->1)={probabilities['empty_to_tree']:.4f}; "
                f"P(1->2 fara foc vecin)={probabilities['tree_to_fire']:.4f}")
    if "transitions" in report:
        return f"dif. max. tranzitii {transition_gap(report['transitions']):.4f}"
    return "-"


def statistics_text(report):
    """coloana "statistici": eroarea relativa la pasul 50 (toate 10)"""
    if "statistics" not in report:
        return "-"
    summary = report["statistics"]["statistics"]
    parts = []
    for name in ["segregation", "rabbits", "foxes"]:
        if name in summary:
            parts.append(f"{name} {100 * summary[name]['relative_error']:.0f}%")
    if len(parts) == 0:
        for name in summary:
            parts.append(f"{name} {100 * summary[name]['relative_error']:.0f}%")
    return "; ".join(parts)


def table_row(name, report):
    """un rand din tabel: scorurile pe test plus verificarile in plus"""
    if "mae" in report["network"]["test"]:
        metric = "mae"
    else:
        metric = "balanced_acc"
    baseline = report["baseline_same"]["test"][metric]
    network = report["network"]
    values = [category_of(name), name, f"{baseline:.4f}"]
    for split in ["train", "val", "test", "big"]:
        values.append(f"{network[split][metric]:.4f}")
    values.append(steps_or_probabilities(report))
    if "all_neighborhoods" in report:
        neighborhoods = report["all_neighborhoods"]
        values.append(f"{neighborhoods['correct']}/{neighborhoods['total']}")
    else:
        values.append("-")
    values.append(statistics_text(report))
    return "| " + " | ".join(values) + " |"


def write_table(rows, out):
    """scrie tabelul final; scorul raportat e cel de pe TEST"""
    lines = [
        "# Rezultate Livrabilul 3",
        "",
        "Scorurile discrete sunt balanced_acc (mai mare e mai bine). "
        "La diffusion scorurile si valoarea la pasul 10 sunt MAE (mai mic e mai bine). "
        "Baseline-ul este \"ramane la fel\". Scorul raportat este cel de pe TEST.",
        "",
        "Categorii: A = locale deterministe, B = locale cu probabilitate, C = cu memorie pusa in stari, "
        "D = agenti care se misca putin, E = nelocale. La B si E coloana \"statistici\" "
        "este eroarea relativa dupa 50 de pasi, retea fata de simulator (vezi results/<nume>_stats.json).",
        "",
        "| categorie | automat | baseline (test) | retea train | retea val | retea TEST | "
        "grila mare | 10 pasi / probabilitati | toate vecinatatile | statistici |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |",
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
    parser.add_argument("--demo", action="store_true",
                        help="doar cate un automat din fiecare categorie: " + ", ".join(DEMO))
    parser.add_argument("--output-root", default=".", help="directorul pentru date, modele si rezultate")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                        help="auto = placa video (cuda) daca exista, altfel cpu")
    args = parser.parse_args(argv)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    settings = QUICK if args.quick else FULL
    names = args.only
    if args.demo:
        names = DEMO
    rows = []
    for name in names:
        rows.append((name, run_one(name, settings, args.output_root, args.device)))
        print("gata:", name)
    table_path = write_table(rows, Path(args.output_root) / "results" / "tabel.md")
    print("salvat in", table_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
