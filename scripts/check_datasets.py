"""seturile de date: ce contin si o amprenta, ca sa putem arata exact setul de antrenare.

python scripts/check_datasets.py          scrie data/datasets/MANIFEST.md si results/train_examples/*.png
python scripts/check_datasets.py --check  verifica daca seturile de acum au aceeasi amprenta ca in MANIFEST.md

amprenta (sha256) se calculeaza din x, y si split. aceeasi comanda cu acelasi seed
da exact acelasi set, deci oricine il poate regenera si verifica.
"""

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cellab.ml.dataset import load_dataset

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "datasets"
MANIFEST = DATA_DIR / "MANIFEST.md"
EXAMPLES_DIR = ROOT / "results" / "train_examples"
EXAMPLE_COUNT = 4


def fingerprint(data):
    """amprenta sha256 a perechilor si a impartirii"""
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(data["x"]).tobytes())
    digest.update(np.ascontiguousarray(data["y"]).tobytes())
    for split in data["split"]:
        digest.update(str(split).encode("utf-8"))
    return digest.hexdigest()


def count_split(data, name):
    """cate perechi sunt in train, val sau test"""
    return int(np.sum(data["split"] == name))


def count_simulations(data, name):
    """din cate simulari vin perechile unui set"""
    chosen = data["sim"][data["split"] == name]
    return len(np.unique(chosen))


def manifest_row(path):
    """un rand din tabel pentru un set de date"""
    data = load_dataset(path)
    meta = data["meta"]
    height, width = meta["grid_size"]
    values = [
        path.stem,
        f"{height}x{width}",
        str(meta["simulations"]),
        str(meta["steps"]),
        str(meta["seed"]),
    ]
    for name in ["train", "val", "test"]:
        values.append(f"{count_split(data, name)} ({count_simulations(data, name)} sim.)")
    values.append(fingerprint(data)[:16])
    return "| " + " | ".join(values) + " |"


def write_manifest(paths):
    """scrie data/datasets/MANIFEST.md"""
    lines = [
        "# Seturile de date folosite (Livrabil 3)",
        "",
        "Fisierele .npz nu intra in git (sunt mari), dar se regenereaza identic: "
        "`python scripts/run_l11.py` (sau `python -m cellab.cli dataset automata/examples/<nume>.json`), "
        "cu seed 0. Amprenta de mai jos se verifica cu `python scripts/check_datasets.py --check`.",
        "",
        "Fiecare pereche este (grila la pasul t, grila la pasul t+1). Impartirea e pe simulari: "
        "o simulare intreaga e ori in train, ori in val, ori in test. "
        "Exemple din train, ca imagini: `results/train_examples/<nume>.png`.",
        "",
        "| set | grila | simulari | pasi | seed | train | val | test | amprenta sha256 (inceput) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for path in paths:
        lines.append(manifest_row(path))
    lines.append("")
    MANIFEST.write_text("\n".join(lines), encoding="utf-8")


def saved_fingerprints():
    """amprentele din MANIFEST.md, dupa numele setului"""
    result = {}
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        cells = line.strip("|").split("|")
        if len(cells) == 9 and cells[0].strip() not in ["set", "---"]:
            result[cells[0].strip()] = cells[8].strip()
    return result


def check(paths):
    """compara amprentele de acum cu cele din MANIFEST.md"""
    saved = saved_fingerprints()
    all_good = True
    for path in paths:
        if path.stem not in saved:
            continue
        now = fingerprint(load_dataset(path))[:16]
        if now == saved[path.stem]:
            print("identic:", path.stem)
        else:
            print("DIFERIT:", path.stem)
            all_good = False
    return all_good


def save_examples(path):
    """primele perechi din train, ca imagine: grila la t si grila la t+1"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = load_dataset(path)
    train_positions = np.flatnonzero(data["split"] == "train")[:EXAMPLE_COUNT]
    x = data["x"]
    y = data["y"]
    low = min(x.min(), y.min())
    high = max(x.max(), y.max())
    figure, axes = plt.subplots(2, len(train_positions), figsize=(3 * len(train_positions), 6),
                                squeeze=False)
    for column, position in enumerate(train_positions):
        top = axes[0][column]
        bottom = axes[1][column]
        top.imshow(x[position], cmap="viridis", vmin=low, vmax=high, interpolation="nearest", aspect="auto")
        bottom.imshow(y[position], cmap="viridis", vmin=low, vmax=high, interpolation="nearest", aspect="auto")
        top.set_title(f"perechea {position}, sim. {data['sim'][position]}\nx = grila la t", fontsize=8)
        bottom.set_title("y = grila la t+1 (eticheta)", fontsize=8)
        top.axis("off")
        bottom.axis("off")
    EXAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(EXAMPLES_DIR / (path.stem + ".png"), dpi=90, bbox_inches="tight")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description="manifestul seturilor de date")
    parser.add_argument("--check", action="store_true", help="doar verifica amprentele")
    args = parser.parse_args()
    paths = sorted(DATA_DIR.glob("*.npz"))
    if args.check:
        if check(paths):
            return 0
        return 1
    write_manifest(paths)
    for path in paths:
        save_examples(path)
    print("scris", MANIFEST, "si", len(paths), "imagini in", EXAMPLES_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
