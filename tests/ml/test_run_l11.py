"""Verifică tabelul final, inclusiv MAE și probabilitățile învățate."""

import pytest

pytest.importorskip("torch")
pytest.importorskip("matplotlib")

from scripts.run_l11 import write_table


def report(metric, test_score):
    """Construiește scoruri mici pentru verificarea formatului tabelului."""
    network = {name: {metric: score} for name, score in [
        ("train", 0.1), ("val", 0.2), ("test", test_score), ("big", 0.4),
    ]}
    return {"network": network, "baseline_same": {"test": {metric: 0.9}}}


def test_table_contains_test_rollout_neighborhoods_and_probabilities(tmp_path):
    life = report("balanced_acc", 0.8)
    life["rollout"] = [1.0, 0.7]
    life["all_neighborhoods"] = {"correct": 511, "total": 512}
    random_fire = report("balanced_acc", 0.6)
    random_fire["learned_probabilities"] = {
        "empty_to_tree": 0.05, "tree_to_fire": 0.01,
    }
    diffusion = report("mae", 0.3)
    diffusion["rollout"] = [0.4, 0.5]
    path = write_table([
        ("life", life), ("forest_fire_random", random_fire), ("diffusion", diffusion),
    ], tmp_path / "results" / "tabel.md")
    text = path.read_text(encoding="utf-8")

    assert "retea TEST" in text
    assert "| A | life | 0.9000 | 0.1000 | 0.2000 | 0.8000 | 0.4000 | 0.7000 | 511/512 | - |" in text
    assert "P(0->1)=0.0500; P(1->2 fara foc vecin)=0.0100" in text
    assert "| A | diffusion | 0.9000 | 0.1000 | 0.2000 | 0.3000 | 0.4000 | 0.5000 | - | - |" in text
    assert "MAE" in text


def test_table_shows_statistics_and_transitions(tmp_path):
    schelling = report("balanced_acc", 0.9)
    schelling["transitions"] = {
        "1": {"simulator": {"1": 0.9, "0": 0.1}, "network": {"1": 0.88, "0": 0.12}},
    }
    schelling["statistics"] = {"statistics": {
        "state_1": {"relative_error": 0.5},
        "segregation": {"relative_error": 0.042},
    }}
    path = write_table([("schelling", schelling)], tmp_path / "tabel.md")
    text = path.read_text(encoding="utf-8")
    assert "| E | schelling |" in text
    assert "dif. max. tranzitii 0.0200" in text
    assert "segregation 4%" in text
