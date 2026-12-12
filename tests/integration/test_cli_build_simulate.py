"""Level 2 — Integration tests: CLI build → simulate pipeline.

Validate the full CLI workflow from raw sources through simulation output.
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import polars as pl
import pytest

from conftest import subprocess_env


def _make_synthetic_parquet(path: Path):
    """Create a valid nflverse parquet with plays across all 4 quarters."""
    rows = [
        {"play_id": i + 1, "game_id": "test-g1", "home_team": "A", "away_team": "B",
         "posteam": "A", "down": 1, "ydstogo": 10, "yardline_100": 25,
         "half_seconds_remaining": 1800, "qtr": 1,
         "posteam_score_post": 0, "defteam_score_post": 0,
         "home_score": 0, "away_score": 0,
         "game_date": "2024-01-01", "week": 1, "play_type": "pass",
         "extra_point_attempt": 0, "two_point_attempt": 0}
        for i in range(2)
    ] + [
        {"play_id": i + 3, "game_id": "test-g1", "home_team": "A", "away_team": "B",
         "posteam": "A", "down": 1, "ydstogo": 10, "yardline_100": 50,
         "half_seconds_remaining": 900, "qtr": 2,
         "posteam_score_post": 0, "defteam_score_post": 0,
         "home_score": 0, "away_score": 0,
         "game_date": "2024-01-01", "week": 1, "play_type": "run",
         "extra_point_attempt": 0, "two_point_attempt": 0}
        for i in range(2)
    ] + [
        {"play_id": i + 5, "game_id": "test-g1", "home_team": "A", "away_team": "B",
         "posteam": "A", "down": 1, "ydstogo": 10, "yardline_100": 75,
         "half_seconds_remaining": 1800, "qtr": 3,
         "posteam_score_post": 0, "defteam_score_post": 0,
         "home_score": 0, "away_score": 0,
         "game_date": "2024-01-01", "week": 1, "play_type": "pass",
         "extra_point_attempt": 0, "two_point_attempt": 0}
        for i in range(2)
    ] + [
        {"play_id": i + 7, "game_id": "test-g1", "home_team": "A", "away_team": "B",
         "posteam": "A", "down": 1, "ydstogo": 10, "yardline_100": 72,
         "half_seconds_remaining": 900, "qtr": 4,
         "posteam_score_post": 0, "defteam_score_post": 0,
         "home_score": 0, "away_score": 0,
         "game_date": "2024-01-01", "week": 1, "play_type": "run",
         "extra_point_attempt": 0, "two_point_attempt": 0}
        for i in range(2)
    ]
    df = pl.DataFrame(rows)
    df.write_parquet(path)


def test_simulate_cli_runs_after_build():
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "sources"
        out = Path(tmp) / "output"
        src.mkdir()
        out.mkdir()
        _make_synthetic_parquet(src / "test.parquet")

        subprocess.run(
            [sys.executable, "-m", "cli.build", "--sources", str(src), "--output", str(out)],
            capture_output=True,
            text=True,
            check=True,
            env=subprocess_env(),
        )

        sched = Path(tmp) / "schedule.csv"
        sched.write_text("game_id,season,week,home_team,away_team\ntest-g1,2024,1,A,B\n")

        result = subprocess.run(
            [sys.executable, "-m", "cli.simulate",
             "--week", "1", "--season", "2024", "--dataset", str(out),
             "--n-sims", "10"],
            capture_output=True,
            text=True,
            env=subprocess_env(),
        )
        assert result.returncode == 0, f"stderr: {result.stderr}"
        assert "Simulated" in result.stdout


def test_simulate_cli_help():
    result = subprocess.run(
        [sys.executable, "-m", "cli.simulate", "--help"],
        capture_output=True,
        text=True,
        env=subprocess_env(),
    )
    assert result.returncode == 0
    assert "Run GoalPost" in result.stdout
