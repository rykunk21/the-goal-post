"""Main CLI entry point. No args → full pipeline (fetch → build → simulate → compare)."""
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

from cli.build import generate_dataset, DatasetRequest
from cli.simulate import run_simulation, SimulationRequest, SimulationResult
from cli.compare import run_compare, _format_table
from data.nfl.fetcher import fetch_nflverse
from data.nfl.schedule_espn import discover_current_week
from data.nfl.markets import OddsAPISource, OddsAPIError

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("goalpost")


def _default_cache_dir() -> Path:
    return Path.home() / ".cache" / "goalpost" / "nflverse"


def _default_dataset_dir(season: int) -> Path:
    return Path.home() / ".cache" / "goalpost" / "datasets" / str(season)


def _fetch_historical_data(sources_dir: Path, target_season: int):
    """Fetch nflverse data for the target season and prior seasons for team priors."""
    # Fetch last 2 completed seasons plus target for comprehensive priors
    seasons = sorted({max(2021, target_season - 2), max(2021, target_season - 1), target_season})
    logger.info("Fetching nflverse data for seasons: %s", seasons)

    fetched = []
    for season in seasons:
        season_dir = sources_dir / str(season)
        season_dir.mkdir(parents=True, exist_ok=True)
        try:
            paths = fetch_nflverse([season], season_dir)
            fetched.extend(paths)
            logger.info("  Season %d: fetched %d file(s)", season, len(paths))
        except Exception as exc:
            logger.warning("  Season %d: fetch failed (%s)", season, exc)

    if not fetched:
        raise RuntimeError("No nflverse data could be fetched for any season")

    return fetched


def _run_full_pipeline(refresh: bool = False):
    """Orchestrate fetch → build → simulate → compare."""

    # Step 1: Discover the current NFL week from ESPN schedule
    logger.info("Discovering current NFL week from ESPN...")
    week_info = discover_current_week()
    if week_info is None:
        logger.error("Could not discover upcoming NFL week from ESPN.")
        sys.exit(1)

    season = week_info["season"]
    week = week_info["week"]
    games = week_info["games"]
    logger.info("Found Week %d of %d — %d scheduled games", week, season, len(games))

    if not games:
        logger.error("No scheduled games found for Week %d, %d.", week, season)
        sys.exit(1)

    for g in games:
        logger.info("  %s @ %s — %s %s ET", g["away_team"], g["home_team"], g["gameday"], g["gametime"])

    dataset_dir = _default_dataset_dir(season)

    # Step 2: Ensure dataset exists
    dataset_path = dataset_dir / "vae_dataset.parquet"
    if refresh or not dataset_path.exists():
        logger.info("Building transition dataset...")
        cache_dir = _default_cache_dir()
        cache_dir.mkdir(parents=True, exist_ok=True)

        sources_dir = cache_dir / "auto" / str(season)
        sources_dir.mkdir(parents=True, exist_ok=True)

        try:
            _fetch_historical_data(sources_dir, season)
        except Exception as exc:
            logger.error("Failed to fetch nflverse data: %s", exc)
            sys.exit(1)

        dataset_dir.mkdir(parents=True, exist_ok=True)
        generate_dataset(DatasetRequest(
            sources_dir=sources_dir,
            output_dir=dataset_dir,
            season=season,
        ))
        logger.info("Dataset built: %s", dataset_dir)
    else:
        logger.info("Using cached dataset: %s", dataset_dir)

    # Step 3: Simulate with discovered games
    logger.info("Running simulations...")

    upcoming_games = [
        {"game_id": g["game_id"], "home": g["home_team"], "away": g["away_team"]}
        for g in games
    ]

    sim_result = run_simulation(SimulationRequest(
        dataset_dir=dataset_dir,
        week=week,
        season=season,
        n_sims=10000,
        upcoming_games=upcoming_games,
    ))

    if not sim_result.game_results:
        logger.error("No games simulated for Week %d, %d.", week, season)
        sys.exit(1)

    logger.info("Simulated %d games", len(sim_result.game_results))

    # Step 4: Compare to market odds
    logger.info("Fetching market odds...")
    try:
        snapshot = OddsAPISource().load()
        logger.info(
            "Fetched %d events from Odds API (credits remaining: %s)",
            len(snapshot.events),
            snapshot.credits_remaining,
        )
    except OddsAPIError as exc:
        logger.warning("Could not fetch live odds: %s", exc)
        snapshot = None

    rows = run_compare(sim_result, snapshot)

    # Print output
    _print_slate(sim_result, rows)

    return sim_result, rows


def _print_slate(sim_result: SimulationResult, rows: list):
    """Print the weekly slate with model probabilities and market edges."""
    print(f"\n{'='*80}")
    print(f"WEEK {sim_result.week} SLATE — {sim_result.season} SEASON")
    print(f"{'='*80}")

    for game in sim_result.game_results:
        spread = game["spread"]
        total = game["total"]
        ml = game["moneyline"]
        print(f"\n{game['home_team']} vs {game['away_team']}")
        print(
            f"  Spread:    home_covers={spread['home_covers']:.3f}, "
            f"away_covers={spread['away_covers']:.3f}, push={spread['push']:.3f}"
        )
        print(
            f"  Total:     over={total['over']:.3f}, "
            f"under={total['under']:.3f}, push={total['push']:.3f}"
        )
        print(
            f"  Moneyline: home_win={ml['home_win']:.3f}, "
            f"away_win={ml['away_win']:.3f}, tie={ml['tie']:.3f}"
        )

    print(f"\n{'='*80}")
    print(f"Simulated {len(sim_result.game_results)} games")
    print(f"{'='*80}")

    if rows:
        print("\n")
        print(_format_table(rows))
    else:
        print("\nNo market comparisons available (ODDS_API key may be missing).")


def main():
    refresh = "--refresh" in sys.argv
    if refresh:
        sys.argv.remove("--refresh")

    # If first arg is --build, --simulate, or --compare, delegate
    if len(sys.argv) > 1:
        cmd = sys.argv[1]
        if cmd == "--build":
            sys.argv = [sys.argv[0]] + sys.argv[2:]
            from cli.build import main as build_main
            build_main()
            return
        elif cmd == "--simulate":
            sys.argv = [sys.argv[0]] + sys.argv[2:]
            from cli.simulate import main as simulate_main
            simulate_main()
            return
        elif cmd == "--compare":
            sys.argv = [sys.argv[0]] + sys.argv[2:]
            from cli.compare import main as compare_main
            compare_main()
            return

    # Default: run full pipeline
    try:
        _run_full_pipeline(refresh=refresh)
    except Exception as exc:
        logger.exception("Pipeline failed")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
