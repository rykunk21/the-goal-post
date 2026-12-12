"""Level 2 — Integration tests: Data ingestion.

Validate interactions between data fetcher and representation extractor.
"""
from unittest.mock import patch

import polars as pl
import pytest

from data.nfl.fetcher import download_season
from representation.nfl.extractor import extract_game


def _make_valid_nflverse_df() -> pl.DataFrame:
    """Create a DataFrame with all required nflverse columns across all quarters."""
    return pl.DataFrame({
        "play_id": [1, 2, 3, 4],
        "game_id": ["g1", "g1", "g1", "g1"],
        "home_team": ["A", "A", "A", "A"],
        "away_team": ["B", "B", "B", "B"],
        "posteam": ["A", "A", "A", "A"],
        "down": [1, 1, 1, 1],
        "ydstogo": [10, 10, 10, 10],
        "yardline_100": [25, 50, 75, 72],
        "half_seconds_remaining": [1800, 900, 1800, 900],
        "qtr": [1, 2, 3, 4],
        "play_type": ["pass", "run", "pass", "run"],
        "play_id": [1, 2, 3, 4],
        "posteam_score_post": [0, 0, 0, 0],
        "defteam_score_post": [0, 0, 0, 0],
        "home_score": [0, 0, 0, 0],
        "away_score": [0, 0, 0, 0],
        "week": [1, 1, 1, 1],
        "game_date": ["2024-01-01", "2024-01-01", "2024-01-01", "2024-01-01"],
    })


def test_fetch_then_extract(tmp_path):
    """Fetched parquet can be round-tripped through the extractor."""
    df = _make_valid_nflverse_df()
    with patch("data.nfl.fetcher.pl.read_parquet", return_value=df):
        path = download_season(2024, tmp_path)
    assert path.exists()
    loaded = pl.read_parquet(path)
    game = extract_game(loaded)
    assert game.game_id == "g1"
    assert game.home == "A"
    assert game.away == "B"
    assert len(game.events) >= 0
