"""Level 3 — Statistical acceptance tests: Drive outcome distributions.

Periodic / release validation of drive-end mix against historical data.
"""
import numpy as np

from simulation.nfl.engine import NFLEngine, ABSORBING_FG, ABSORBING_TD, ABSORBING_TO, ABSORBING_PUNT
from representation.nfl.model import NFLTransitionModel
from representation.nfl.builder import N_STATES, N_CONTEXTS


def test_global_fallback_prevents_early_termination():
    """An empty primary row with a populated fallback should continue the game."""
    primary = np.zeros((N_CONTEXTS, N_STATES, N_STATES), dtype=np.float32)
    primary[:, 0, 0] = 1.0  # only state 0 is observed
    primary_model = NFLTransitionModel("A", "g1", "B")
    primary_model.load_matrix(primary)

    # Fallback: from state 16, always score a TD (state 73).
    fallback = np.zeros((N_CONTEXTS, N_STATES, N_STATES), dtype=np.float32)
    fallback[:, 16, 73] = 1.0
    primary_model._fallback_matrix = fallback.astype(np.float32)

    opp_model = NFLTransitionModel("B", "g1", "A")
    opp_model.load_matrix(primary)
    opp_model._fallback_matrix = fallback.astype(np.float32)
    primary_model.load_timing(30.0)
    opp_model.load_timing(30.0)

    engine = NFLEngine()
    outcomes = engine.simulate(primary_model, opp_model, n_sims=100, seed=42)
    home_scores = np.array([o.home_score for o in outcomes])
    away_scores = np.array([o.away_score for o in outcomes])

    assert home_scores.mean() > 0
    assert away_scores.mean() > 0
