"""grile de start speciale pentru setul de date, la modelele agent.

la langton, de exemplu, o grila cu stari complet aleatoare ar avea sute de furnici.
aici facem grile care seamana cu ce apare cand rulezi automatul.
"""

import numpy as np

from cellab.core.agents import BLACK, EMPTY, NORTH, ROCK, SAND, WATER, WEST, WHITE, make_state

MAX_ANTS = 5


def langton_start(height, width, density, rng):
    """fond alb/negru aleator si 1-5 furnici puse la intamplare"""
    colors = np.full((height, width), WHITE, dtype=int)
    black = rng.random((height, width)) < density
    colors[black] = BLACK
    ants = np.zeros((height, width), dtype=int)
    ant_count = rng.integers(1, MAX_ANTS + 1)
    for _ in range(ant_count):
        r = rng.integers(0, height)
        c = rng.integers(0, width)
        ants[r, c] = rng.integers(NORTH, WEST + 1)
    return make_state(colors, ants)


def sand_start(height, width, density, rng):
    """podea de piatra jos, cateva pietre si nisip/apa aleatoare in jumatatea de sus"""
    grid = np.full((height, width), EMPTY, dtype=int)
    grid[height - 1] = ROCK
    for r in range(height - 1):
        for c in range(width):
            chance = rng.random()
            if r < height // 2 and chance < density:
                grid[r, c] = rng.choice([SAND, WATER])
            elif chance < 0.03:
                grid[r, c] = ROCK
    return grid


def ecosystem_start(height, width, density, rng):
    """iarba, iepuri si vulpi in proportii ca in ecosystem.json (density nu conteaza)"""
    states = [0, 1, 5, 9]                 # gol, iarba, iepure plin, vulpe plina
    chances = [0.44, 0.5, 0.05, 0.01]
    return rng.choice(states, size=(height, width), p=chances)


# numele modelului agent -> functia care face grila de start
START_GRIDS = {
    "langton": langton_start,
    "falling_sand": sand_start,
    "ecosystem": ecosystem_start,
}


def agent_model(automaton):
    """numele modelului agent, sau None daca automatul nu e cu agenti"""
    rules = automaton.rules
    if isinstance(rules, dict) and rules.get("type") == "agent":
        return rules["model"]
    return None


def special_start(automaton, height, width, density, rng):
    """grila de start speciala, sau None daca modelul nu are una"""
    model = agent_model(automaton)
    if model not in START_GRIDS:
        return None
    return START_GRIDS[model](height, width, density, rng)
