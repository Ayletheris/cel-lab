import ast
import json
import math
from pathlib import Path

from cellab.core.model import Automaton, Experiment
from cellab.core.numeric import COMPARISONS, DIRECTIONS, FUNCTIONS, OPERATORS
from cellab.io.defaults import DEFAULTS
from cellab.io.generation import _prepare_generation
from cellab.io.validate import validate


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _object(value, allowed, required, path):
    _require(isinstance(value, dict), f"{path}: se asteapta un obiect.")
    _require(not value.keys() - allowed, f"{path}: campuri necunoscute.")
    missing = required - value.keys()
    _require(not missing, f"{path}: lipsesc {', '.join(sorted(missing))}.")


def _integer(value, path, minimum=None):
    _require(type(value) is int, f"{path}: se asteapta un intreg.")
    if minimum is not None:
        _require(value >= minimum, f"{path}: valoarea minima este {minimum}.")


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, f"JSON: cheia '{key}' apare de doua ori.")
        result[key] = value
    return result


def _constant(value):
    raise ValueError(f"JSON: valoarea {value} nu este un numar finit.")


def _expression(expression, neighborhood, height):
    _require(isinstance(expression, str) and expression.strip(),
             "rules.expression: se asteapta o expresie numerica.")
    try:
        tree = ast.parse(expression, mode="eval")
    except (SyntaxError, ValueError):
        raise ValueError("rules.expression: sintaxa invalida.") from None
    names = {"celula"}
    for name, (dy, dx) in DIRECTIONS.items():
        if height == 1 and dy or neighborhood["type"] == "von_neumann" and dy and dx:
            continue
        names.add(name)

    def valid(node):
        if isinstance(node, ast.Constant):
            try:
                return type(node.value) in (int, float) and math.isfinite(node.value)
            except OverflowError:
                return False
        if isinstance(node, ast.Name):
            return node.id in names
        if isinstance(node, ast.UnaryOp):
            return isinstance(node.op, ast.USub) and valid(node.operand)
        if isinstance(node, ast.BinOp):
            return type(node.op) in OPERATORS and valid(node.left) and valid(node.right)
        if isinstance(node, ast.Compare):
            return (len(node.ops) == 1 and type(node.ops[0]) in COMPARISONS
                    and valid(node.left) and valid(node.comparators[0]))
        if isinstance(node, ast.Call):
            return (isinstance(node.func, ast.Name) and node.func.id in FUNCTIONS
                    and bool(node.args) and not node.keywords and all(map(valid, node.args)))
        return False

    _require(valid(tree.body), "rules.expression: operatie sau directie nepermisa.")


def _more_than_rule(rule, states, path):
    """regula de tip voter: celula trece in "to" daca are mai multi vecini in a decat in b"""
    pair = rule["more_than"]
    _require(isinstance(pair, list) and len(pair) == 2, f"{path}.more_than: sunt necesare doua stari.")
    for value in pair:
        _integer(value, f"{path}.more_than")
        _require(value in states, f"{path}.more_than: stare nedeclarata.")
    _require("count" not in rule, f"{path}: more_than nu se combina cu count si in.")
    _require("in" not in rule, f"{path}: more_than nu se combina cu count si in.")
    converted = {"state": rule["from"], "condition": {"more_than": pair}, "next_state": rule["to"]}
    if "prob" in rule:
        converted["prob"] = rule["prob"]
    return converted


def _count_states(count, states, path):
    """count e o stare sau o lista de stari (atunci se aduna vecinii din toate)"""
    if isinstance(count, list):
        _require(bool(count), f"{path}.count: lista nevida necesara.")
        for value in count:
            _integer(value, f"{path}.count")
            _require(value in states, f"{path}.count: stare nedeclarata.")
    else:
        _integer(count, f"{path}.count")
        _require(count in states, f"{path}.count: stare nedeclarata.")


def _agent_rule(rules):
    """o singura regula de tip agent: {"type": "agent", "model": "langton", "params": {}}"""
    from cellab.core.agents import MODELS

    _require(len(rules) == 1, "rules: este permisa exact o regula agent.")
    rule = rules[0]
    _object(rule, {"type", "model", "params"}, {"type", "model"}, "rules[0]")
    _require(rule["model"] in MODELS, "rules[0].model: model necunoscut.")
    if "params" in rule:
        _require(isinstance(rule["params"], dict), "rules[0].params: se asteapta un obiect.")
    return rule


def _ml_options(ml):
    """optiunile pentru setul de date ml (ex. sandpile are doar numere intregi mici)"""
    _object(ml, {"numeric_max", "integer_values", "density"}, set(), "ml")
    if "numeric_max" in ml:
        value = ml["numeric_max"]
        _require(type(value) in (int, float) and value > 0, "ml.numeric_max: se asteapta un numar pozitiv.")
    if "integer_values" in ml:
        _require(type(ml["integer_values"]) is bool, "ml.integer_values: se asteapta true sau false.")
    if "density" in ml:
        density = ml["density"]
        _require(isinstance(density, list) and len(density) == 2, "ml.density: se asteapta [minim, maxim].")
        for value in density:
            _require(type(value) in (int, float) and 0 <= value <= 1, "ml.density: valori intre 0 si 1.")
        _require(density[0] <= density[1], "ml.density: minimul trebuie sa fie cel mult maximul.")
    return ml


def _rules(rules, states, neighborhood, height):
    _require(isinstance(rules, list) and bool(rules), "rules: se asteapta o lista nevida.")
    for index, rule in enumerate(rules):
        _require(isinstance(rule, dict), f"rules[{index}]: se asteapta un obiect.")
    kind = rules[0].get("type")
    _require(kind in ("count", "table", "numeric", "agent"), "rules.type: tip necunoscut.")
    _require(all(rule.get("type") == kind for rule in rules),
             "rules: nu se pot combina tipuri diferite.")
    if kind == "agent":
        return _agent_rule(rules)
    if kind != "count":
        _require(len(rules) == 1, "rules: este permisa exact o regula table sau numeric.")
        rule = rules[0]
        field = "table" if kind == "table" else "expression"
        _object(rule, {"type", field}, {"type", field}, "rules[0]")
        _require(neighborhood["radius"] == 1, "neighborhood.radius: trebuie sa fie 1.")
        if kind == "numeric":
            _require(states == ["number"], "states: regulile numerice cer [\"number\"].")
            _expression(rule[field], neighborhood, height)
        else:
            _require(states == [0, 1] and height == 1 and neighborhood["type"] == "moore",
                     "table: sunt necesare states [0, 1], height 1 si vecinatate moore.")
            patterns = {format(i, "03b") for i in range(8)}
            _object(rule[field], patterns, patterns, "rules.table")
            _require(all(type(v) is int and v in (0, 1) for v in rule[field].values()),
                     "rules.table: rezultatele trebuie sa fie 0 sau 1.")
        return rule

    _require(states != ["number"], "states: regulile count cer stari intregi.")
    radius = neighborhood["radius"]
    maximum = (2 * radius if height == 1 else
               (2 * radius + 1) ** 2 - 1 if neighborhood["type"] == "moore" else
               2 * radius * (radius + 1))
    result, seen = [], set()
    for index, rule in enumerate(rules):
        path = f"rules[{index}]"
        _object(rule, {"type", "from", "count", "in", "to", "otherwise", "prob", "more_than"},
                {"type", "from", "to"}, path)
        conditional = {"count", "in", "otherwise"} & rule.keys()
        _require(not conditional or {"count", "in"} <= rule.keys(),
                 f"{path}: count si in trebuie specificate impreuna cu otherwise.")
        if "prob" in rule:
            prob = rule["prob"]
            _require(type(prob) in (int, float) and 0 <= prob <= 1,
                     f"{path}.prob: probabilitatea trebuie sa fie intre 0 si 1.")
        for key in ("from", "to", "otherwise"):
            if key in rule:
                _integer(rule[key], f"{path}.{key}")
                _require(rule[key] in states, f"{path}.{key}: stare nedeclarata.")
        if "count" in rule:
            _count_states(rule["count"], states, path)
        if conditional:
            counts = rule["in"]
            _require(isinstance(counts, list) and bool(counts), f"{path}.in: lista nevida necesara.")
            for count in counts:
                _integer(count, f"{path}.in", 0)
                _require(count <= maximum, f"{path}.in: maxim {maximum} vecini.")
            _require(len(set(counts)) == len(counts), f"{path}.in: valori duplicate.")
        if rule["from"] in seen:
            continue
        if "more_than" in rule:
            result.append(_more_than_rule(rule, states, path))
            continue
        converted = {"state": rule["from"], "next_state": rule["to"]}
        if "prob" in rule:
            converted["prob"] = rule["prob"]
        if conditional:
            converted.update(neighbor_state=rule["count"], counts=rule["in"])
            result.append(converted)
            if "otherwise" in rule:
                result.append({"state": rule["from"], "next_state": rule["otherwise"]})
        else:
            result.append(converted)
        if "otherwise" in rule or not conditional and rule.get("prob", 1) == 1:
            seen.add(rule["from"])
    return result


def load_automaton_from_text(text: str, *, experiment_overrides: dict | None = None) -> Automaton:
    _require(isinstance(text, str), "JSON: se asteapta text.")
    try:
        data = json.loads(text, object_pairs_hook=_pairs, parse_constant=_constant)
    except json.JSONDecodeError as error:
        raise ValueError(f"JSON invalid la linia {error.lineno}, coloana {error.colno}.") from None
    except ValueError as error:
        message = str(error)
        raise ValueError(message if message.startswith("JSON:") else "JSON invalid: numar prea mare.") from None
    _object(data, {"version", "grid", "states", "neighborhood", "rules", "init", "experiment", "name", "ml"}, {"rules"}, "automat")
    name = data.get("name", "automaton")
    _require(isinstance(name, str) and bool(name.strip()), "name trebuie sa fie un text nevid.")
    _integer(data.get("version", DEFAULTS["version"]), "version")
    _require(data.get("version", DEFAULTS["version"]) == 1, "version: este acceptata doar versiunea 1.")
    grid = data.get("grid", {})
    _object(grid, {"width", "height", "boundary"}, set(), "grid")
    width = grid.get("width", DEFAULTS["grid.width"])
    height = grid.get("height", DEFAULTS["grid.height"])
    _integer(width, "grid.width", 1)
    _integer(height, "grid.height", 1)
    boundary = grid.get("boundary", DEFAULTS["grid.boundary"])
    _require(boundary in ("fixed", "wrap"), "grid.boundary: foloseste fixed sau wrap.")
    states = data.get("states", DEFAULTS["states"].copy())
    _require(isinstance(states, list) and bool(states), "states: lista nevida necesara.")
    numeric = states == ["number"]
    if not numeric:
        for value in states:
            _integer(value, "states")
        _require(len(set(states)) == len(states), "states: valori duplicate.")
        _require(boundary != "fixed" or 0 in states, "states: marginea fixed necesita starea 0.")
    neighborhood = {"type": DEFAULTS["neighborhood.type"], "radius": DEFAULTS["neighborhood.radius"]}
    supplied = data.get("neighborhood", {})
    _object(supplied, {"type", "radius"}, set(), "neighborhood")
    neighborhood.update(supplied)
    _require(neighborhood["type"] in ("moore", "von_neumann"), "neighborhood.type: tip necunoscut.")
    _integer(neighborhood["radius"], "neighborhood.radius", 1)
    rules = _rules(data["rules"], states, neighborhood, height)
    init = data["init"] if "init" in data else [[0] * width for _ in range(height)]
    if isinstance(init, dict):
        _prepare_generation([height, width], states, init)
    else:
        _require(isinstance(init, list) and len(init) == height, "init: numar de randuri diferit de grid.height.")
    for y, row in enumerate(init if isinstance(init, list) else []):
        _require(isinstance(row, list) and len(row) == width, f"init[{y}]: lungime diferita de grid.width.")
        for x, value in enumerate(row):
            path = f"init[{y}][{x}]"
            _require(type(value) in (int, float), f"{path}: se asteapta un numar.")
            if numeric:
                try:
                    finite = math.isfinite(value)
                except OverflowError:
                    finite = False
                _require(finite, f"{path}: numarul trebuie sa fie finit.")
            else:
                _integer(value, path)
                _require(value in states, f"{path}: stare nedeclarata.")
    conflicts = [problem for problem in validate(data) if "contrazice" in problem]
    _require(not conflicts, " ".join(conflicts))
    ml = _ml_options(data.get("ml", {}))
    experiment_config = data.get("experiment", {})
    _require(isinstance(experiment_config, dict), "experiment trebuie sa fie un obiect.")
    overrides = {} if experiment_overrides is None else experiment_overrides
    _require(isinstance(overrides, dict), "experiment_overrides trebuie sa fie un obiect.")
    experiment = Experiment.from_sources(experiment_config, **overrides)
    defaults_used = []
    for key in DEFAULTS:
        parent, separator, child = key.partition(".")
        if (separator and child not in data.get(parent, {})) or (not separator and key not in data):
            defaults_used.append(key)
    return Automaton([height, width], "toroidal" if boundary == "wrap" else "fixed",
                     states, neighborhood, rules, init, experiment=experiment, defaults_used=defaults_used, name=name, ml=ml)


def load_automaton(cale: str | Path, *, experiment_overrides: dict | None = None) -> Automaton:
    try:
        text = Path(cale).read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        raise ValueError(f"Fisierul nu exista: {cale}") from None
    except UnicodeError:
        raise ValueError(f"Fisierul nu este text UTF-8: {cale}") from None
    except OSError:
        raise ValueError(f"Fisierul nu poate fi citit: {cale}") from None
    return load_automaton_from_text(text, experiment_overrides=experiment_overrides)
