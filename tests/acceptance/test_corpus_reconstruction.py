"""Level 3 — Statistical acceptance tests: Corpus reconstruction.

Periodic / release validation against historical nflverse data.
Requires nflverse cache at ~/.cache/goalpost/nflverse.
"""
import numpy as np
import pytest
from pathlib import Path

from representation.nfl.extractor import extract_game
from representation.nfl.model import NFLTransitionModel
from representation.nfl.builder import NFLTransitionBuilder
from simulation.nfl.engine import NFLEngine, ABSORBING_FG, ABSORBING_TD, ABSORBING_TO, ABSORBING_PUNT


CACHE_DIR = Path.home() / ".cache" / "goalpost" / "nflverse"


@pytest.fixture
def cached_games():
    import polars as pl
    if not CACHE_DIR.exists():
        pytest.skip("nflverse cache not available")
    files = sorted(CACHE_DIR.glob("*.parquet"))
    games = []
    for f in files:
        df = pl.read_parquet(f)
        for gid, g in df.group_by("game_id"):
            try:
                game = extract_game(g)
                games.append(game)
            except ValueError:
                pass
    if not games:
        pytest.skip("no games extracted from cache")
    return games


def test_reconstruction_dataset_fields_exist(cached_games):
    """Verify the layered dataset contains expected fields after a build."""
    import tempfile
    import polars as pl
    from cli.build import generate_dataset, DatasetRequest

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        result = generate_dataset(
            DatasetRequest(sources_dir=CACHE_DIR, output_dir=tmp_path, season=2024)
        )
        if result.game_count == 0:
            pytest.skip("no games extracted from cache")

        df = pl.read_parquet(result.dataset_path)
        assert "builder_version" in df.columns
        assert "global_timing_mean" in df.columns
        assert "home_prior_available" in df.columns
        assert "away_prior_available" in df.columns
        assert any(c.startswith("start_ctx_") for c in df.columns)
        assert any(c.startswith("home_prior_") for c in df.columns)
        assert any(c.startswith("global_prior_") for c in df.columns)


@pytest.mark.slow
def test_reconstruction_across_corpus(cached_games):
    """Reconstruct all games using their own transition set; compare to modeled-scoring actuals."""
    games = cached_games

    # Compute modeled-scoring actuals per game: 7*TDs + 3*FGs per team
    game_actuals: dict[str, tuple[int, int]] = {}
    for game in games:
        home_tds = home_fgs = away_tds = away_fgs = 0
        for e in game.events:
            if e.home_offense:
                if e.own_points in (6, 7, 8):
                    home_tds += 1
                elif e.own_points == 3:
                    home_fgs += 1
                if e.opponent_points in (6, 7, 8):
                    away_tds += 1
            else:
                if e.own_points in (6, 7, 8):
                    away_tds += 1
                elif e.own_points == 3:
                    away_fgs += 1
                if e.opponent_points in (6, 7, 8):
                    home_tds += 1
        home_actual = 7 * home_tds + 3 * home_fgs
        away_actual = 7 * away_tds + 3 * away_fgs
        game_actuals[game.game_id] = (home_actual, away_actual)

    builder = NFLTransitionBuilder()
    table = builder.build(games)

    engine = NFLEngine()
    n_sims = 50

    total_biases = []
    spread_biases = []
    possessions_list = []
    plays_list = []
    elapsed_sums = []
    breaks_list = []
    drive_end_counts = {ABSORBING_FG: 0, ABSORBING_TD: 0, ABSORBING_TO: 0, ABSORBING_PUNT: 0}

    for game in games:
        home_key = (game.home, game.game_id)
        away_key = (game.away, game.game_id)
        home_mat = table.matrices.get(home_key)
        away_mat = table.matrices.get(away_key)
        if home_mat is None or away_mat is None:
            continue

        home_prior = table.team_priors.get(home_key)
        away_prior = table.team_priors.get(away_key)
        home_prior_mat = home_prior[0] if home_prior is not None else None
        away_prior_mat = away_prior[0] if away_prior is not None else None

        home_model = NFLTransitionModel(game.home, game.game_id, game.away)
        home_model.load_matrix(
            home_mat,
            own_points=table.point_values[home_key][0],
            opp_points=table.point_values[home_key][1],
            fallback_matrix=table.global_matrix,
        )
        home_model.load_prior(home_prior_mat)
        home_model.load_start_states(table.start_state_probs)
        home_model.load_timing(table.global_timing_mean)

        away_model = NFLTransitionModel(game.away, game.game_id, game.home)
        away_model.load_matrix(
            away_mat,
            own_points=table.point_values[away_key][0],
            opp_points=table.point_values[away_key][1],
            fallback_matrix=table.global_matrix,
        )
        away_model.load_prior(away_prior_mat)
        away_model.load_start_states(table.start_state_probs)
        away_model.load_timing(table.global_timing_mean)

        results = engine.simulate_instrumented(home_model, away_model, n_sims=n_sims, seed=42)
        sim_home = np.mean([r["home_score"] for r in results])
        sim_away = np.mean([r["away_score"] for r in results])
        actual_home, actual_away = game_actuals[game.game_id]

        total_biases.append((sim_home + sim_away) - (actual_home + actual_away))
        spread_biases.append((sim_home - sim_away) - (actual_home - actual_away))

        possessions_list.extend([r["possessions"] for r in results])
        plays_list.extend([r["plays"] for r in results])
        elapsed_sums.extend([r["elapsed_sum"] for r in results])
        breaks_list.extend([r["breaks"] for r in results])
        for r in results:
            for dst, cnt in r["drive_ends"].items():
                drive_end_counts[dst] = drive_end_counts.get(dst, 0) + cnt

    total_biases = np.array(total_biases)
    spread_biases = np.array(spread_biases)

    # Acceptance criteria
    assert breaks_list == [0] * len(breaks_list), f"Expected zero breaks, got max {max(breaks_list)}"

    total_mean = float(total_biases.mean())
    total_se = float(total_biases.std(ddof=1) / np.sqrt(len(total_biases)))
    assert abs(total_mean) <= 1.5, f"Total bias {total_mean:.2f} exceeds ±1.5 (se={total_se:.3f})"
    assert total_se <= 0.3, f"Total SE {total_se:.3f} exceeds 0.3"

    spread_mean = float(spread_biases.mean())
    spread_se = float(spread_biases.std(ddof=1) / np.sqrt(len(spread_biases)))
    assert abs(spread_mean) <= 1.5, f"Spread bias {spread_mean:.2f} exceeds ±1.5 (se={spread_se:.3f})"
    assert spread_se <= 0.3, f"Spread SE {spread_se:.3f} exceeds 0.3"

    possessions_mean = float(np.mean(possessions_list))
    assert abs(possessions_mean - 21.0) <= 1.0, f"Possessions {possessions_mean:.2f} not in 21.0 ± 1.0"

    plays_per_poss = float(np.sum(plays_list) / np.sum(possessions_list))
    assert abs(plays_per_poss - 6.87) <= 0.5, f"Plays/possession {plays_per_poss:.2f} not in 6.87 ± 0.5"

    sec_per_play = float(np.sum(elapsed_sums) / np.sum(plays_list))
    assert abs(sec_per_play - 24.88) <= 2.0, f"Sec/play {sec_per_play:.2f} not in 24.88 ± 2.0"

    total_drives = sum(drive_end_counts.values())
    drive_mix = {k: v / total_drives for k, v in drive_end_counts.items()}
    assert drive_mix.get(ABSORBING_TD, 0) > 0.15, f"TD mix {drive_mix.get(ABSORBING_TD, 0):.3f} too low"
    assert drive_mix.get(ABSORBING_FG, 0) > 0.05, f"FG mix {drive_mix.get(ABSORBING_FG, 0):.3f} too low"
    assert drive_mix.get(ABSORBING_TO, 0) > 0.15, f"TO mix {drive_mix.get(ABSORBING_TO, 0):.3f} too low"
    assert drive_mix.get(ABSORBING_PUNT, 0) > 0.25, f"Punt mix {drive_mix.get(ABSORBING_PUNT, 0):.3f} too low"
