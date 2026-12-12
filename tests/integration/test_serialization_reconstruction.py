"""Level 2 — Integration tests: Serialization and reconstruction.

Validate dataset roundtrips and model reconstruction from flat vectors.
"""
import numpy as np
import polars as pl

from representation.nfl.flatten import NFLFlattener
from representation.nfl.dataset import VAEDatasetBuilder
from representation.nfl.context import GameContextFeatures, PairedContextObservation
from representation.nfl.model import NFLTransitionModel
from representation.nfl.builder import N_STATES, N_CONTEXTS, build_validity_mask


def _make_observation(ctx_idx=0):
    ctx = GameContextFeatures(
        game_id="g1", season=2024, week=1, date="2024-01-01",
        home_team="A", away_team="B",
        context_index=ctx_idx, time_bin=0, score_bin=1,
        home_score=7, away_score=3,
    )
    mat = np.eye(N_STATES, dtype=np.float32)
    return PairedContextObservation(
        context=ctx,
        home_matrix=mat,
        away_matrix=mat,
        home_available=True,
        away_available=True,
    )


def test_dataset_parquet_roundtrip(tmp_path):
    builder = VAEDatasetBuilder(NFLFlattener())
    df = builder.build([_make_observation(0)])
    out = tmp_path / "test.parquet"
    builder.write(df, out)
    df2 = pl.read_parquet(out)
    assert len(df2) == 1
    assert df2.columns == df.columns


def test_model_reconstructs_from_flat():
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
