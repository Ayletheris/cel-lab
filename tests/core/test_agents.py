"""teste pentru regulile de tip agent (cadrul comun)"""

import json

import numpy as np
import pytest

from cellab.core.model import State
from cellab.core.step import rule_kind, step
from cellab.io.load import load_automaton_from_text
from cellab.questions.stability import has_probability


def identity_text(rules):
    """un automat mic cu regula data"""
    data = {
        "name": "Identity",
        "grid": {"width": 4, "height": 3, "boundary": "wrap"},
        "states": [0, 1],
        "rules": rules,
        "init": [[0, 1, 0, 0], [1, 1, 0, 0], [0, 0, 0, 1]],
    }
    return json.dumps(data)


def test_identity_agent_keeps_the_grid():
    automaton = load_automaton_from_text(identity_text([{"type": "agent", "model": "identity"}]))
    assert rule_kind(automaton.rules) == "agent"
    grid = np.array(automaton.init)
    new_state = step(automaton, State(grid))
    assert np.array_equal(new_state.grid, grid)
    assert new_state.generation == 1
    assert has_probability(automaton) is False


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError, match="model necunoscut"):
        load_automaton_from_text(identity_text([{"type": "agent", "model": "nu_exista"}]))


def test_params_must_be_an_object():
    rule = {"type": "agent", "model": "identity", "params": [1]}
    with pytest.raises(ValueError, match="params"):
        load_automaton_from_text(identity_text([rule]))


def test_only_one_agent_rule():
    rule = {"type": "agent", "model": "identity"}
    with pytest.raises(ValueError, match="exact o regula agent"):
        load_automaton_from_text(identity_text([rule, rule]))


def test_identity_runs_saves_and_restores(tmp_path):
    from cellab.core.experiment import Experiment
    from cellab.core.run import run
    from cellab.io.restore import load_state
    from cellab.io.save import save_state

    automaton = load_automaton_from_text(identity_text([{"type": "agent", "model": "identity"}]))
    grid = np.array(automaton.init)
    result = run(automaton, State(grid), Experiment(N=3))
    assert result.final_state.generation == 3
    path = save_state(result.final_state, automaton, tmp_path / "state")
    restored = load_state(path, automaton)
    assert np.array_equal(restored.grid, grid)
