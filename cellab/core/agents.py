"""modele cu agenti (langton, traffic, falling sand, schelling, ecosistem).

fiecare model e o functie (grid, params, boundary, rng) -> grila noua.
in json: "rules": [{"type": "agent", "model": "langton", "params": {}}]
agentii, directiile, vitezele si energiile sunt stari, deci grila ramane una singura.
"""

import numpy as np

from cellab.core.neighborhood import make_kernel
from cellab.core.neighbors import count_neighbors


def identity(grid, params, boundary, rng):
    """model de proba: intoarce grila neschimbata"""
    return grid.copy()


# ---------- langton's ant ----------
# starea = culoare * 5 + furnica (ex. 7 = negru cu furnica spre est)
NO_ANT = 0
NORTH = 1
EAST = 2
SOUTH = 3
WEST = 4
WHITE = 0
BLACK = 1
DIRECTIONS_PER_COLOR = 5      # 0 = fara furnica, 1..4 = directia

TURN_RIGHT = {NORTH: EAST, EAST: SOUTH, SOUTH: WEST, WEST: NORTH}
TURN_LEFT = {NORTH: WEST, WEST: SOUTH, SOUTH: EAST, EAST: NORTH}
MOVES = {NORTH: (-1, 0), EAST: (0, 1), SOUTH: (1, 0), WEST: (0, -1)}


def make_state(color, ant):
    """culoarea si furnica intr-un singur numar: culoare * 5 + furnica"""
    return color * DIRECTIONS_PER_COLOR + ant


def cell_color(state):
    """culoarea celulei (WHITE sau BLACK) dintr-o stare"""
    return state // DIRECTIONS_PER_COLOR


def cell_ant(state):
    """furnica din celula (NO_ANT sau o directie) dintr-o stare"""
    return state % DIRECTIONS_PER_COLOR


def langton(grid, params, boundary, rng):
    """un pas pentru toate furnicile: pe alb la dreapta, pe negru la stanga, apoi inainte"""
    height, width = grid.shape
    new_colors = cell_color(grid)                 # merge pe toata grila deodata
    new_ants = np.zeros(grid.shape, dtype=int)
    ant_positions = np.argwhere(cell_ant(grid) != NO_ANT)
    for r, c in ant_positions:                    # de obicei 1-5 furnici
        ant = cell_ant(grid[r, c])
        color = cell_color(grid[r, c])
        if color == WHITE:
            direction = TURN_RIGHT[ant]
            new_colors[r, c] = BLACK
        else:
            direction = TURN_LEFT[ant]
            new_colors[r, c] = WHITE
        row_change, column_change = MOVES[direction]
        new_r = r + row_change
        new_c = c + column_change
        if boundary == "toroidal":
            new_r = new_r % height
            new_c = new_c % width
        elif new_r < 0 or new_r >= height or new_c < 0 or new_c >= width:
            continue                           # furnica iese din grila fixa si dispare
        if new_ants[new_r, new_c] == NO_ANT:   # doua furnici pe aceeasi celula: ramane prima
            new_ants[new_r, new_c] = direction
    return make_state(new_colors, new_ants)


# ---------- traffic (nagel-schreckenberg, un drum circular) ----------
# starea 0 = drum gol, starea v + 1 = masina cu viteza v
EMPTY_ROAD = 0


def car_speed(state):
    """viteza masinii din stare (starea 1 = viteza 0)"""
    return state - 1


def car_state(speed):
    """starea pentru o masina cu viteza data"""
    return speed + 1


def free_cells_ahead(row, position, max_look):
    """cate celule goale sunt in fata masinii (cel mult max_look); drumul e circular"""
    length = len(row)
    free = 0
    while free < max_look:
        next_position = (position + free + 1) % length
        if row[next_position] != EMPTY_ROAD:
            break
        free = free + 1
    return free


def traffic(grid, params, boundary, rng):
    """un pas pentru toate masinile, toate deodata (fata de drumul vechi)"""
    if boundary != "toroidal":
        raise ValueError("traffic cere boundary wrap: drumul e circular")
    max_speed = params.get("vmax", 5)
    brake_chance = params.get("p", 0.0)
    row = grid[0]
    length = len(row)
    new_row = np.zeros(length, dtype=int)
    for position in range(length):
        if row[position] == EMPTY_ROAD:
            continue
        speed = car_speed(row[position])
        speed = min(speed + 1, max_speed)                                 # 1. accelereaza
        speed = min(speed, free_cells_ahead(row, position, max_speed))   # 2. nu loveste masina din fata
        if brake_chance > 0 and rng.random() < brake_chance:              # 3. franare aleatoare
            speed = max(speed - 1, 0)
        new_position = (position + speed) % length                       # 4. se misca
        new_row[new_position] = car_state(speed)
    new_grid = np.zeros(grid.shape, dtype=int)
    new_grid[0] = new_row
    return new_grid


# ---------- falling sand ----------
EMPTY = 0
SAND = 1
ROCK = 2
WATER = 3
SAND_MOVES = [(1, 0), (1, -1), (1, 1)]                    # jos, jos-stanga, jos-dreapta
WATER_MOVES = [(1, 0), (1, -1), (1, 1), (0, -1), (0, 1)]  # + stanga, dreapta


def possible_moves(kind):
    """miscarile pe care le incearca o particula, in ordine"""
    if kind == SAND:
        return SAND_MOVES
    if kind == WATER:
        return WATER_MOVES
    return []


def falling_sand(grid, params, boundary, rng):
    """un pas: fiecare particula se muta cel mult o celula, intr-o celula goala in grila veche"""
    height, width = grid.shape
    new_grid = grid.copy()
    taken = np.zeros(grid.shape, dtype=bool)      # celule ocupate deja in pasul asta
    moved = np.zeros(grid.shape, dtype=bool)      # particule mutate deja
    for phase in range(len(WATER_MOVES)):         # intai toate "jos", apoi toate "jos-stanga" etc.
        for r in range(height):
            for c in range(width):
                kind = grid[r, c]
                moves = possible_moves(kind)
                if moved[r, c] or phase >= len(moves):
                    continue
                row_change, column_change = moves[phase]
                new_r = r + row_change
                new_c = c + column_change
                if new_r < 0 or new_r >= height or new_c < 0 or new_c >= width:
                    continue
                if grid[new_r, new_c] != EMPTY or taken[new_r, new_c]:
                    continue
                taken[new_r, new_c] = True
                moved[r, c] = True
                new_grid[new_r, new_c] = kind
                new_grid[r, c] = EMPTY
    return new_grid


# ---------- schelling (segregare) ----------
# EMPTY = 0 e definit mai sus, la falling sand
GROUP_A = 1
GROUP_B = 2


def is_unhappy(grid, r, c, same_count, other_count, threshold):
    """un agent e nemultumit daca sub threshold din vecinii ocupati sunt din grupul lui"""
    occupied = same_count + other_count
    if grid[r, c] == EMPTY or occupied == 0:
        return False
    return same_count / occupied < threshold


def group_counts(grid, boundary):
    """pentru fiecare celula: cati vecini are din grupul a si cati din grupul b"""
    kernel = make_kernel("moore", 1)
    count_a = count_neighbors(grid, GROUP_A, kernel, boundary)
    count_b = count_neighbors(grid, GROUP_B, kernel, boundary)
    return count_a, count_b


def unhappy_agents(grid, boundary, threshold):
    """lista pozitiilor (r, c) ale agentilor nemultumiti"""
    count_a, count_b = group_counts(grid, boundary)
    height, width = grid.shape
    result = []
    for r in range(height):
        for c in range(width):
            if grid[r, c] == GROUP_A:
                same = count_a[r, c]
                other = count_b[r, c]
            else:
                same = count_b[r, c]
                other = count_a[r, c]
            if is_unhappy(grid, r, c, same, other, threshold):
                result.append((r, c))
    return result


def empty_cells(grid):
    """lista pozitiilor (r, c) ale celulelor goale"""
    height, width = grid.shape
    result = []
    for r in range(height):
        for c in range(width):
            if grid[r, c] == EMPTY:
                result.append((r, c))
    return result


def schelling(grid, params, boundary, rng):
    """agentii nemultumiti se muta pe celule goale alese la intamplare, oriunde in grila"""
    threshold = params.get("threshold", 0.4)
    movers = unhappy_agents(grid, boundary, threshold)
    free = empty_cells(grid)               # doar celulele goale din grila veche
    rng.shuffle(movers)
    rng.shuffle(free)
    new_grid = grid.copy()
    for i in range(min(len(movers), len(free))):
        old_r, old_c = movers[i]
        new_r, new_c = free[i]
        new_grid[new_r, new_c] = grid[old_r, old_c]
        new_grid[old_r, old_c] = EMPTY
    return new_grid


def segregation(grid, boundary):
    """media, pe toti agentii, a fractiei de vecini ocupati din acelasi grup"""
    count_a, count_b = group_counts(grid, boundary)
    fractions = []
    height, width = grid.shape
    for r in range(height):
        for c in range(width):
            if grid[r, c] == EMPTY:
                continue
            occupied = count_a[r, c] + count_b[r, c]
            if occupied == 0:
                continue
            if grid[r, c] == GROUP_A:
                fractions.append(count_a[r, c] / occupied)
            else:
                fractions.append(count_b[r, c] / occupied)
    if len(fractions) == 0:
        return 0.0
    return float(np.mean(fractions))


def unhappy_count(grid, boundary, threshold=0.4):
    """cati agenti sunt nemultumiti; la 0 automatul s-a oprit (q2 pentru schelling)"""
    return len(unhappy_agents(grid, boundary, threshold))


# numele modelului -> functia care face un pas
MODELS = {
    "identity": identity,
    "langton": langton,
    "traffic": traffic,
    "falling_sand": falling_sand,
    "schelling": schelling,
}

# modelele care folosesc numere aleatoare (rng)
RANDOM_MODELS = {"schelling"}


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
