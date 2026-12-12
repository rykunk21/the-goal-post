"""Level 3 — Statistical acceptance tests: Score and spread distributions.

Periodic / release validation of simulation output distributions.
"""
import numpy as np
import pytest

from simulation.nfl.engine import NFLEngine
from simulation.nfl.markets import over_under_probability, spread_cover_probability, moneyline_probability
from representation.nfl.model import NFLTransitionModel
from representation.nfl.builder import N_STATES, N_CONTEXTS


def _make_identity_matrix():
    m = np.zeros((N_CONTEXTS, N_STATES, N_STATES), dtype=np.float32)
    for c in range(N_CONTEXTS):
        for s in range(N_STATES):
            m[c, s, s] = 1.0
    return m


def test_simulation_deterministic_with_seed():
    model = NFLTransitionModel("A", "g1", "B")
    model.load_matrix(_make_identity_matrix())
    model.load_timing(30.0)
    engine = NFLEngine()
    out1 = engine.simulate(model, model, n_sims=100, seed=42)
    out2 = engine.simulate(model, model, n_sims=100, seed=42)
    scores1 = [(o.home_score, o.away_score) for o in out1]
    scores2 = [(o.home_score, o.away_score) for o in out2]
    assert scores1 == scores2


def test_dual_model_simulation_balanced_scores():
    """Each team should score using its own model's transitions."""
    # Home model: high TD probability (7 pts for offense)
    home_mat = np.zeros((N_CONTEXTS, N_STATES, N_STATES), dtype=np.float32)
    home_mat[:, 16, 73] = 1.0  # always TD from state 16
    home_model = NFLTransitionModel("A", "g1", "B")
    home_model.load_matrix(home_mat)
    home_model.load_timing(30.0)

    # Away model: high FG probability (3 pts for offense)
    away_mat = np.zeros((N_CONTEXTS, N_STATES, N_STATES), dtype=np.float32)
    away_mat[:, 16, 72] = 1.0  # always FG from state 16
    away_model = NFLTransitionModel("B", "g1", "A")
    away_model.load_matrix(away_mat)
    away_model.load_timing(30.0)

    engine = NFLEngine()
    outcomes = engine.simulate(home_model, away_model, n_sims=500, seed=42)
    home_scores = np.array([o.home_score for o in outcomes])
    away_scores = np.array([o.away_score for o in outcomes])

    assert home_scores.mean() > away_scores.mean(), (
        f"Expected home mean > away mean because TD (7) > FG (3), "
        f"got home={home_scores.mean():.1f}, away={away_scores.mean():.1f}"
    )


def test_market_probabilities_sum_over_under():
    dist = np.array([35, 38, 42, 45, 48])
    probs = over_under_probability(dist, 42.5)
    assert abs(probs["over"] + probs["under"] + probs["push"] - 1.0) < 1e-9


def test_market_probabilities_sum_spread():
    dist = np.array([-7, -3, 0, 3, 7])
    probs = spread_cover_probability(dist, -2.5)
    assert abs(probs["home_covers"] + probs["away_covers"] + probs["push"] - 1.0) < 1e-9


def test_market_probabilities_sum_moneyline():
    dist = np.array([-14, -7, 0, 7, 14])
    probs = moneyline_probability(dist)
    assert abs(probs["home_win"] + probs["away_win"] + probs["tie"] - 1.0) < 1e-9
