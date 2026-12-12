"""Level 1 — Unit tests: State and context indexing.

Fast, isolated validation of NFL domain indexing arithmetic.
"""
from representation.nfl.extractor import state_index, context_index


def test_state_index():
    # down=1, distance=short (<=6), yardline=red (<=20) => zone=0, bucket=0, offset=1
    assert state_index(1, 2, 10) == 0 * 18 + 0 * 6 + 1
    # down=4, distance=long (>10), yardline=own20 (>80) => zone=3, bucket=2, offset=5
    assert state_index(4, 15, 95) == 3 * 18 + 2 * 6 + 5


def test_context_index():
    assert context_index(200, -7) == 0 * 3 + 0   # time_bin 0 (>120s), losing
    assert context_index(60, 0) == 1 * 3 + 1     # time_bin 1 (30-120s), tied
    assert context_index(10, 3) == 2 * 3 + 2     # time_bin 2 (<=30s), winning
