"""modele cu agenti (langton, traffic, falling sand, schelling, ecosistem).

fiecare model e o functie (grid, params, boundary, rng) -> grila noua.
in json: "rules": [{"type": "agent", "model": "langton", "params": {}}]
agentii, directiile, vitezele si energiile sunt stari, deci grila ramane una singura.
"""

import numpy as np


def identity(grid, params, boundary, rng):
    """model de proba: intoarce grila neschimbata"""
    return grid.copy()


# numele modelului -> functia care face un pas
MODELS = {
    "identity": identity,
}

# modelele care folosesc numere aleatoare (rng)
RANDOM_MODELS = set()


def model_params(rule):
    """parametrii regulii, sau un dict gol daca lipsesc"""
    if "params" in rule:
        return rule["params"]
    return {}


def is_random_agent(rule):
    """true daca modelul foloseste sansa (atunci automatul are probabilitate)"""
    if rule["model"] in RANDOM_MODELS:
        return True
    params = model_params(rule)
    if "p" in params:
        return params["p"] > 0
    return False


def apply_agent(grid, rule, boundary, rng):
    """un pas pentru o regula de tip agent: cheama functia modelului"""
    model_function = MODELS[rule["model"]]
    params = model_params(rule)
    if is_random_agent(rule) and rng is None:
        raise ValueError("modelul " + rule["model"] + " are nevoie de un rng (np.random.default_rng(seed))")
    new_grid = model_function(grid, params, boundary, rng)
    return np.asarray(new_grid)
