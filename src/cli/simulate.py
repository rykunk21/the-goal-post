"""Simulation CLI entry point."""
import argparse
import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Tuple

import numpy as np
import polars as pl

from representation.nfl.model import NFLTransitionModel
from representation.nfl.builder import N_CONTEXTS, N_STATES, N_PHYSICAL_STATES, build_validity_mask
from representation.nfl.timing import load_timing_for_game
from simulation.nfl.weekly import weekly_runner

logger = logging.getLogger("goalpost.simulate")


def _cache_dir() -> Path:
    return Path.home() / ".cache" / "goalpost" / "simulations"


def _make_cache_key(request: SimulationRequest) -> str:
    """Build a deterministic cache key from a SimulationRequest."""
    upcoming = request.upcoming_games or []
    key_data = {
        "dataset_dir": str(request.dataset_dir.resolve()),
        "week": request.week,
        "season": request.season,
        "n_sims": request.n_sims,
        "seed": request.seed,
        "upcoming_games": sorted(
            [{k: g[k] for k in ("game_id", "home", "away")} for g in upcoming],
            key=lambda g: g["game_id"],
        ),
    }
    raw = json.dumps(key_data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def _find_cache(request: SimulationRequest) -> Path | None:
    """Return the path to a valid cache entry, or None if none exists."""
    cache_dir = _cache_dir()
    if not cache_dir.exists():
        return None
    key = _make_cache_key(request)
    cache_path = cache_dir / f"{key}.json"
    if not cache_path.exists():
        return None
    # Validate that the dataset hasn't been modified since caching
    dataset_file = request.dataset_dir / "vae_dataset.parquet"
    if not dataset_file.exists():
        return None
    dataset_mtime = dataset_file.stat().st_mtime
    cache_mtime = cache_path.stat().st_mtime
    if dataset_mtime > cache_mtime:
        return None
    return cache_path


def _load_cache(path: Path) -> SimulationResult:
    """Load a SimulationResult from a JSON cache file."""
    data = json.loads(path.read_text())
    return SimulationResult(
        game_results=data["game_results"],
        week=data["week"],
        season=data["season"],
    )


def _save_cache(request: SimulationRequest, result: SimulationResult) -> None:
    """Persist a SimulationResult to the cache."""
    cache_dir = _cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = _make_cache_key(request)
    cache_path = cache_dir / f"{key}.json"
    payload = {
        "game_results": result.game_results,
        "week": result.week,
        "season": result.season,
    }
    cache_path.write_text(json.dumps(payload, indent=2))


def _flat_len() -> int:
    return N_CONTEXTS * int(build_validity_mask().sum())


@dataclass
class SimulationRequest:
    dataset_dir: Path
    week: int
    season: int
    n_sims: int = 1000
    seed: int = 42
    upcoming_games: List[dict] | None = None


@dataclass
class SimulationResult:
    game_results: List[dict]
    week: int
    season: int


def _extract_team_priors(df: pl.DataFrame) -> Dict[str, dict]:
    """Extract the most recent team prior for every team in the dataset.

    Iterates chronologically so the last-seen prior for each team is retained.
    """
    home_cols = [
        c for c in df.columns
        if c.startswith("home_") and c not in (
            "home_team", "home_score", "home_available",
            "home_prior_available", "home_timing_mean",
        ) and not c.startswith("home_prior_") and not c.startswith("home_start_")
    ]
    away_cols = [
        c for c in df.columns
        if c.startswith("away_") and c not in (
            "away_team", "away_score", "away_available",
            "away_prior_available", "away_timing_mean",
        ) and not c.startswith("away_prior_") and not c.startswith("away_start_")
    ]
    home_prior_cols = [c for c in df.columns if c.startswith("home_prior_") and c != "home_prior_available"]
    away_prior_cols = [c for c in df.columns if c.startswith("away_prior_") and c != "away_prior_available"]
    global_prior_cols = [c for c in df.columns if c.startswith("global_prior_")]

    team_latest_prior: Dict[str, dict] = {}
    latest_game_model: Dict[str, NFLTransitionModel] = {}

    # Sort by season then week to process chronologically
    df_sorted = df.sort(["season", "week"])

    for game_id_tuple, group in df_sorted.group_by("game_id", maintain_order=True):
        game_id = game_id_tuple[0] if isinstance(game_id_tuple, tuple) else game_id_tuple
        rows = sorted(group.to_dicts(), key=lambda r: r["context_index"])
        if len(rows) != 9:
            continue

        home_team = rows[0]["home_team"]
        away_team = rows[0]["away_team"]

        # Build a throwaway model just to get its flattener
        ref = NFLTransitionModel.from_flat(
            np.zeros(_flat_len(), dtype=np.float32), home_team, game_id, away_team
        )

        def _reconstruct_matrix(prior_cols, rows, flattener):
            mats = []
            for r in rows:
                flat = np.array([r[c] for c in prior_cols], dtype=np.float32)
                mats.append(flattener.unflatten(flat))
            return np.stack(mats, axis=0)

        if home_prior_cols:
            hp = _reconstruct_matrix(home_prior_cols, rows, ref._flattener)
            team_latest_prior[home_team] = {"prior": hp, "flattener": ref._flattener}
        if away_prior_cols:
            ap = _reconstruct_matrix(away_prior_cols, rows, ref._flattener)
            team_latest_prior[away_team] = {"prior": ap, "flattener": ref._flattener}

        # Also build a real model for this exact game in case we need it
        home_flat = np.concatenate(
            [np.array([r[c] for c in home_cols], dtype=np.float32) for r in rows]
        )
        away_flat = np.concatenate(
            [np.array([r[c] for c in away_cols], dtype=np.float32) for r in rows]
        )

        hm = NFLTransitionModel.from_flat(home_flat, home_team, game_id, away_team)
        am = NFLTransitionModel.from_flat(away_flat, away_team, game_id, home_team)

        if global_prior_cols:
            gp = _reconstruct_matrix(global_prior_cols, rows, ref._flattener)
            hm.load_matrix(hm._matrix, fallback_matrix=gp)
            am.load_matrix(am._matrix, fallback_matrix=gp)

        start_cols = [c for c in rows[0].keys() if c.startswith("start_ctx_")]
        if start_cols:
            start_probs = np.zeros((N_CONTEXTS, N_PHYSICAL_STATES), dtype=np.float32)
            for r in rows:
                ctx = r["context_index"]
                for c in start_cols:
                    parts = c.split("_")
                    if len(parts) == 5 and parts[1] == "ctx" and parts[3] == "state":
                        s = int(parts[4])
                        val = r[c]
                        if val is not None:
                            start_probs[ctx, s] = float(val)
            hm.load_start_states(start_probs)
            am.load_start_states(start_probs)

        # Load team-specific start states when available
        for prefix, model, team in (
            ("home_start", hm, home_team),
            ("away_start", am, away_team),
        ):
            team_start_cols = [
                c for c in rows[0].keys()
                if c.startswith(f"{prefix}_ctx_")
            ]
            if team_start_cols:
                team_start_probs = np.zeros((N_CONTEXTS, N_PHYSICAL_STATES), dtype=np.float32)
                for r in rows:
                    ctx = r["context_index"]
                    for c in team_start_cols:
                        parts = c.split("_")
                        if len(parts) == 6 and parts[2] == "ctx" and parts[4] == "state":
                            s = int(parts[5])
                            val = r[c]
                            if val is not None:
                                team_start_probs[ctx, s] = float(val)
                model.load_start_states(team_start_probs)
                # Store in team_latest_prior for upcoming games
                if team in team_latest_prior:
                    team_latest_prior[team]["start_state_probs"] = team_start_probs.copy()

        # Load team-specific timing means when available
        hm_timing_mean = rows[0].get("home_timing_mean")
        am_timing_mean = rows[0].get("away_timing_mean")
        if hm_timing_mean is not None:
            hm.load_timing(float(hm_timing_mean))
            if home_team in team_latest_prior:
                team_latest_prior[home_team]["timing_mean"] = float(hm_timing_mean)
        if am_timing_mean is not None:
            am.load_timing(float(am_timing_mean))
            if away_team in team_latest_prior:
                team_latest_prior[away_team]["timing_mean"] = float(am_timing_mean)
        # Fallback to global if team-specific not present
        if hm_timing_mean is None:
            global_timing_mean = rows[0].get("global_timing_mean")
            if global_timing_mean is not None:
                hm.load_timing(float(global_timing_mean))
        if am_timing_mean is None:
            global_timing_mean = rows[0].get("global_timing_mean")
            if global_timing_mean is not None:
                am.load_timing(float(global_timing_mean))

        gid_str = game_id[0] if isinstance(game_id, tuple) else game_id
        timing = load_timing_for_game(gid_str)
        if timing is not None:
            hm._timing = timing
            am._timing = timing

        latest_game_model[(home_team, game_id)] = hm
        latest_game_model[(away_team, game_id)] = am

    return team_latest_prior, latest_game_model


def _load_dataset_as_models(dataset_dir: Path, week: int | None = None, season: int | None = None) -> Tuple[dict, Dict[str, dict], Dict[str, dict]]:
    """Load transition models from dataset.

    Returns:
        models: dict mapping (team, game_id) -> NFLTransitionModel for the requested week/season
        game_info: dict mapping game_id -> {home_team, away_team} for the requested week/season
        team_latest_prior: dict mapping team_id -> {prior_matrix, flattener} from most recent game across ALL data
    """
    parquet_path = dataset_dir / "vae_dataset.parquet"
    if not parquet_path.exists():
        return {}, {}, {}

    full_df = pl.read_parquet(parquet_path)

    # Extract team priors from ALL data (not filtered) so every team is covered
    team_latest_prior, all_models = _extract_team_priors(full_df)

    # Now filter for the specific week/season to get exact game models
    df = full_df
    if week is not None:
        df = df.filter(pl.col("week") == week)
    if season is not None:
        df = df.filter(pl.col("season") == season)

    models = {}
    game_info = {}

    for game_id_tuple, group in df.group_by("game_id"):
        game_id = game_id_tuple[0] if isinstance(game_id_tuple, tuple) else game_id_tuple
        rows = sorted(group.to_dicts(), key=lambda r: r["context_index"])
        if len(rows) != 9:
            continue

        home_team = rows[0]["home_team"]
        away_team = rows[0]["away_team"]

        # Reuse the already-built model from all_models if available
        hm = all_models.get((home_team, game_id))
        am = all_models.get((away_team, game_id))
        if hm is None or am is None:
            continue

        models[(home_team, game_id)] = hm
        models[(away_team, game_id)] = am
        game_info[game_id] = {"home_team": home_team, "away_team": away_team}

    return models, game_info, team_latest_prior


def _build_upcoming_models(upcoming: List[dict], models: dict, team_priors: dict) -> Tuple[List[dict], dict]:
    """Construct model lookup for upcoming games, falling back to team priors."""
    result_games = []
    result_models = dict(models)

    for game in upcoming:
        home = game["home"]
        away = game["away"]
        game_id = game["game_id"]

        home_key = (home, game_id)
        away_key = (away, game_id)

        if home_key in models and away_key in models:
            result_games.append({
                "game_id": game_id,
                "home_team": home,
                "away_team": away,
            })
            continue

        home_prior = team_priors.get(home)
        away_prior = team_priors.get(away)

        if home_prior is None or away_prior is None:
            continue

        z = np.zeros(_flat_len(), dtype=np.float32)
        hm = NFLTransitionModel.from_flat(z, home, game_id, away)
        am = NFLTransitionModel.from_flat(z, away, game_id, home)

        hm.load_prior(home_prior["prior"])
        am.load_prior(away_prior["prior"])

        # Set global fallback matrix and defaults for both models
        if models:
            ref = next(iter(models.values()))
            if hasattr(ref, '_fallback_matrix'):
                hm.load_matrix(hm._matrix, fallback_matrix=ref._fallback_matrix)
                am.load_matrix(am._matrix, fallback_matrix=ref._fallback_matrix)
            if hasattr(ref, '_start_state_probs') and ref._start_state_probs is not None:
                hm.load_start_states(ref._start_state_probs)
                am.load_start_states(ref._start_state_probs)
            if hasattr(ref, '_global_timing_mean') and ref._global_timing_mean is not None:
                hm.load_timing(ref._global_timing_mean)
                am.load_timing(ref._global_timing_mean)

        # Override with team-specific start states and timing when available
        for team, model in ((home, hm), (away, am)):
            if team in team_priors:
                tp = team_priors[team]
                if tp.get("start_state_probs") is not None:
                    model.load_start_states(tp["start_state_probs"])
                if tp.get("timing_mean") is not None:
                    model.load_timing(tp["timing_mean"])

        result_models[(home, game_id)] = hm
        result_models[(away, game_id)] = am
        result_games.append({
            "game_id": game_id,
            "home_team": home,
            "away_team": away,
        })

    return result_games, result_models


def run_simulation(request: SimulationRequest) -> SimulationResult:
    # Try cache first
    cache_path = _find_cache(request)
    if cache_path is not None:
        logger.info("Using cached simulation result: %s", cache_path)
        return _load_cache(cache_path)

    models, game_info, team_priors = _load_dataset_as_models(
        request.dataset_dir, request.week, request.season
    )

    if request.upcoming_games:
        games, models = _build_upcoming_models(request.upcoming_games, models, team_priors)
    else:
        games = [
            {"game_id": gid, "home_team": info["home_team"], "away_team": info["away_team"]}
            for gid, info in game_info.items()
        ]

    if not games:
        return SimulationResult(game_results=[], week=request.week, season=request.season)

    results = weekly_runner(games, models, n_sims=request.n_sims, seed=request.seed)
    result = SimulationResult(
        game_results=results,
        week=request.week,
        season=request.season,
    )
    _save_cache(request, result)
    logger.info("Cached simulation result for future runs")
    return result


def main():
    parser = argparse.ArgumentParser(description="Run GoalPost simulations")
    parser.add_argument("--week", type=int, required=True, help="NFL week number")
    parser.add_argument("--season", type=int, required=True, help="NFL season year")
    parser.add_argument("--dataset", type=Path, required=True, help="Dataset directory")
    parser.add_argument("--n-sims", type=int, default=1000, help="Simulations per game")
    args = parser.parse_args()

    result = run_simulation(SimulationRequest(
        dataset_dir=Path(args.dataset),
        week=args.week,
        season=args.season,
        n_sims=args.n_sims,
    ))
    for r in result.game_results:
        print(f"{r['home_team']} vs {r['away_team']}: spread={r['spread']}, total={r['total']}, ml={r['moneyline']}")
    print(f"Simulated {len(result.game_results)} games")


if __name__ == "__main__":
    main()
