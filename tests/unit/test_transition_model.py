"""Level 1 — Unit tests: Transition model and timing.

Fast, isolated validation of NFLTransitionModel and NFLTimingData.
"""
import numpy as np
import pytest

from representation.nfl.model import NFLTransitionModel
from representation.nfl.builder import N_STATES, N_CONTEXTS, build_validity_mask
from representation.nfl.timing import NFLTimingData


def test_model_state_space():
    model = NFLTransitionModel("A", "g1", "B")
    assert model.state_space_size == 76
    assert model.context_count == 9


def test_flatten_roundtrip():
    model = NFLTransitionModel("A", "g1", "B")
    matrix = np.zeros((N_CONTEXTS, N_STATES, N_STATES), dtype=np.float32)
    mask = build_validity_mask()
    for c in range(N_CONTEXTS):
        for s in range(N_STATES):
            if mask[s].any():
                matrix[c, s, mask[s]] = 1.0 / mask[s].sum()
    for s in (72, 73, 74, 75):
        matrix[:, s, :] = 0
        matrix[:, s, s] = 1.0
    model.load_matrix(matrix)
    flat = model.flatten()
    rebuilt = NFLTransitionModel.from_flat(flat, "A", "g1", "B")
    np.testing.assert_allclose(rebuilt.flatten(), flat)


def test_default_point_values():
    model = NFLTransitionModel("A", "g1", "B")
    mask = build_validity_mask()
    n_masked = mask.sum()
    flat = np.zeros(N_CONTEXTS * n_masked, dtype=np.float32)
    for c in range(N_CONTEXTS):
        base = c * n_masked
        flat[base] = 1.0
    rebuilt = NFLTransitionModel.from_flat(flat, "A", "g1", "B")
    own_fg, opp_fg = rebuilt.get_point_values(0, 16, 72)
    own_td, opp_td = rebuilt.get_point_values(0, 16, 73)
    assert own_fg == 3.0
    assert opp_fg == 0.0
    assert own_td == 7.0
    assert opp_td == 0.0


def test_timing_add_and_sample():
    timing = NFLTimingData()
    timing.add(ctx=0, src=16, dst=17, elapsed=25.0)
    timing.add(ctx=0, src=16, dst=17, elapsed=35.0)
    timing.add(ctx=0, src=16, dst=17, elapsed=45.0)

    primary = timing.get(0, 16, 17)
    assert primary is not None
    assert sorted(primary) == [25.0, 35.0, 45.0]

    fallback = timing.get_fallback(0, 16, 17)
    assert fallback is not None
    assert sorted(fallback) == [25.0, 35.0, 45.0]

    rng = np.random.default_rng(42)
    samples = [timing.sample_duration(0, 16, 17, rng) for _ in range(30)]
    assert all(s in (25.0, 35.0, 45.0) for s in samples)

    with pytest.raises(ValueError):
        timing.sample_duration(0, 0, 0, rng)
