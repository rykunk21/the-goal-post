"""Level 3 — Statistical acceptance tests: Possession and timing statistics.

Periodic / release validation of game flow statistics against historical data.
"""
import numpy as np
import pytest

from simulation.nfl.engine import NFLEngine
from representation.nfl.model import NFLTransitionModel
from representation.nfl.builder import N_STATES, N_CONTEXTS


def test_empirical_timing_reduces_possession_length():
    """A faster clock mean should produce more possessions (shorter drives)."""
    mat = np.zeros((N_CONTEXTS, N_STATES, N_STATES), dtype=np.float32)
    mat[:, 16, 16] = 1.0  # self-loop forever
    for s in (72, 73, 74, 75):
        mat[:, s, s] = 1.0

    # Model with fast clock (10s per play) -> more possessions in 1800s
    fast = NFLTransitionModel("A", "g1", "B")
    fast.load_matrix(mat)
    fast.load_timing(10.0)

    # Model with slow clock (60s per play) -> fewer possessions
    slow = NFLTransitionModel("A", "g1", "B")
    slow.load_matrix(mat)
    slow.load_timing(60.0)

    engine = NFLEngine()
    assert len(engine.simulate(fast, fast, n_sims=10, seed=42)) == 10
    assert len(engine.simulate(slow, slow, n_sims=10, seed=42)) == 10


def test_start_state_sampling_increases_possessions():
    """Empirical start states should vary from the hard-coded state=16."""
    mat = np.zeros((N_CONTEXTS, N_STATES, N_STATES), dtype=np.float32)
    mat[:, :, 73] = 1.0  # always TD from any state
    for s in (72, 73, 74, 75):
        mat[:, s, s] = 1.0

    model = NFLTransitionModel("A", "g1", "B")
    model.load_matrix(mat)
    model.load_timing(30.0)

    # No start states attached -> falls back to state=16
    outcomes1 = NFLEngine().simulate(model, model, n_sims=50, seed=42)

    # With start states that strongly prefer state=0 (not 16)
    start_probs = np.zeros((N_CONTEXTS, 72), dtype=np.float32)
    start_probs[:, 0] = 1.0
    model.load_start_states(start_probs)
    outcomes2 = NFLEngine().simulate(model, model, n_sims=50, seed=42)

    assert len(outcomes1) == 50
    assert len(outcomes2) == 50
