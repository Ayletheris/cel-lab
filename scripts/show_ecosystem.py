"""graficul cu numarul de iepuri si de vulpi in timp, pentru ecosystem.json"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cellab.core.agents import population
from cellab.core.step import step
from cellab.io.generation import generate_initial_state
from cellab.io.load import load_automaton

STEPS = 200
OUT = Path("results/ecosystem_population.png")


def count_animals(steps):
    """ruleaza automatul si intoarce listele cu iepuri si vulpi la fiecare pas"""
    automaton = load_automaton("automata/examples/ecosystem.json")
    state = generate_initial_state(automaton, automaton.init)
    rng = np.random.default_rng(0)
    rabbits = []
    foxes = []
    for _ in range(steps):
        state = step(automaton, state, rng)
        rabbit_count, fox_count = population(state.grid)
        rabbits.append(rabbit_count)
        foxes.append(fox_count)
    return rabbits, foxes


def main():
    """deseneaza graficul si il salveaza in results"""
    rabbits, foxes = count_animals(STEPS)
    plt.figure(figsize=(7, 4))
    plt.plot(rabbits, label="iepuri")
    plt.plot(foxes, label="vulpi")
    plt.xlabel("pas")
    plt.ylabel("numar de animale")
    plt.legend()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT, dpi=120, bbox_inches="tight")
    plt.close()
    print("salvat in", OUT)


if __name__ == "__main__":
    main()
