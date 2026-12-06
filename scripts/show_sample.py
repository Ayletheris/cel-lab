"""Afiseaza primele doua perechi dintr-un esantion .npz.

Exemplu: python scripts/show_sample.py data/samples/life_sample.npz
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cellab.cli.render import render_text
from cellab.core.model import State
from cellab.io.load import load_automaton
from cellab.ml.dataset import load_dataset


def main():
    parser = argparse.ArgumentParser(description="afiseaza doua perechi (grila t, grila t+1)")
    parser.add_argument("sample", type=Path, help="fisierul .npz al esantionului")
    args = parser.parse_args()

    data = load_dataset(args.sample)
    source = Path(data["meta"]["source"])
    if not source.is_absolute():
        source = Path(__file__).resolve().parents[1] / source
    automaton = load_automaton(source)

    for index in range(min(2, len(data["x"]))):
        print(f"perechea {index + 1} (simularea {data['sim'][index]}, {data['split'][index]})")
        print("x: grila la t")
        print(render_text(State(data["x"][index], generation=0), automaton))
        print("y: grila la t+1")
        print(render_text(State(data["y"][index], generation=1), automaton))
        print()


if __name__ == "__main__":
    main()
