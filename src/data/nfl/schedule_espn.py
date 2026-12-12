"""ESPN scoreboard NFL schedule fetcher with Thursday–Monday week discovery."""
import json
import logging
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import List, Optional

import polars as pl

logger = logging.getLogger("goalpost.schedule")

ESPN_URL = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard"
TEAMS = set("ARI ATL BAL BUF CAR CHI CIN CLE DAL DEN DET GB HOU IND JAX KC LA LAC LV MIA MIN NE NO NYG NYJ PHI PIT SEA SF TB TEN WAS".split())
ALIASES = {"LAR": "LA", "WSH": "WAS"}
POST = {1: "WC", 2: "DIV", 3: "CON", 5: "SB"}


def _reg_weeks(season: int) -> int:
    return 17 if season < 2021 else 18


def _build_url(season: Optional[int] = None, week: Optional[int] = None) -> str:
    if season is None:
        return ESPN_URL
    reg = _reg_weeks(season)
    if week <= reg:
        provider_week = week
        season_type = 2
    else:
        post_week = week - reg
        if post_week < 1 or post_week > 4:
            raise ValueError(f"Invalid NFL week {week} for season {season}")
        provider_week = {1: 1, 2: 2, 3: 3, 4: 5}[post_week]
        season_type = 3
    return ESPN_URL + "?" + urllib.parse.urlencode({
        "dates": season,
        "seasontype": season_type,
        "week": provider_week,
        "limit": 100,
    })


def _normalize_team(abbr: str) -> str:
    return ALIASES.get(abbr, abbr)


def _parse_espn(payload: dict) -> List[dict]:
    events = payload.get("events", [])
    if not isinstance(events, list):
        raise ValueError("ESPN response must contain an events list")

    rows = []
    seen_ids = set()

    for event in events:
        eid = str(event.get("id", ""))
        if not eid or eid in seen_ids:
            continue
        seen_ids.add(eid)

        competitions = event.get("competitions", [])
        if len(competitions) != 1:
            continue
        competitors = competitions[0].get("competitors", [])
        if len(competitors) != 2:
            continue

        by_side = {}
        for comp in competitors:
            side = comp.get("homeAway")
            if side in ("home", "away"):
                by_side[side] = comp

        if len(by_side) != 2:
            continue

        home_abbr = _normalize_team(by_side["home"]["team"]["abbreviation"])
        away_abbr = _normalize_team(by_side["away"]["team"]["abbreviation"])

        if home_abbr not in TEAMS or away_abbr not in TEAMS or home_abbr == away_abbr:
            continue

        season_info = event.get("season", payload.get("season", {}))
        week_info = event.get("week", payload.get("week", {}))
        season = int(season_info.get("year", 0))
        st = int(season_info.get("type", 0))
        week_num = int(week_info.get("number", 0))

        if season == 0 or week_num == 0:
            continue

        if st == 2:
            game_type = "REG"
        elif st == 3 and week_num in POST:
            game_type = POST[week_num]
            week_num = _reg_weeks(season) + ["WC", "DIV", "CON", "SB"].index(game_type) + 1
        elif st == 1:
            game_type = "PRE"
        else:
            continue

        kickoff_str = event.get("date", "")
        try:
            kickoff = datetime.fromisoformat(kickoff_str.replace("Z", "+00:00"))
            if kickoff.tzinfo is None:
                kickoff = kickoff.replace(tzinfo=timezone.utc)
        except (ValueError, TypeError):
            continue

        status = event.get("status", {}).get("type", {})
        name = status.get("name", "")
        scheduled = name == "STATUS_SCHEDULED" and status.get("state") == "pre"

        home_score = None
        away_score = None
        if not scheduled:
            home_score = by_side["home"].get("score")
            away_score = by_side["away"].get("score")

        rows.append({
            "game_id": f"{season}_{week_num:02d}_{away_abbr}_{home_abbr}",
            "season": season,
            "week": week_num,
            "game_type": game_type,
            "gameday": kickoff.strftime("%Y-%m-%d"),
            "gametime": kickoff.strftime("%H:%M"),
            "home_team": home_abbr,
            "away_team": away_abbr,
            "home_score": float(home_score) if home_score is not None else None,
            "away_score": float(away_score) if away_score is not None else None,
            "kickoff_utc": kickoff,
            "source_status": "scheduled" if scheduled else name,
        })

    return rows


def fetch_schedule(season: Optional[int] = None, week: Optional[int] = None) -> pl.DataFrame:
    """Fetch NFL schedule from ESPN and return as a Polars DataFrame."""
    url = _build_url(season, week)
    logger.debug("Fetching ESPN schedule: %s", url)
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as response:
        payload = json.loads(response.read().decode("utf-8"))

    rows = _parse_espn(payload)
    logger.debug("ESPN parsed %d games", len(rows))
    if not rows:
        return pl.DataFrame()

    return pl.DataFrame(rows)


def discover_current_week(as_of: Optional[datetime] = None, lookahead_days: int = 7) -> Optional[dict]:
    """Discover the upcoming NFL week based on games within the lookahead window.

    Returns all scheduled (unplayed) REG games in the week that contains the
    earliest upcoming game within the window.
    """
    if as_of is None:
        as_of = datetime.now(timezone.utc)

    # Fetch current scoreboard (no season/week filter = ESPN's current view)
    df = fetch_schedule()
    if df.is_empty():
        logger.warning("ESPN scoreboard returned no events")
        return None

    logger.debug("ESPN current scoreboard: %d total rows", len(df))

    # Only consider future regular-season games within the lookahead window
    upcoming = df.filter(
        (pl.col("game_type") == "REG")
        & (pl.col("source_status") == "scheduled")
        & (pl.col("kickoff_utc") > as_of)
        & (pl.col("kickoff_utc") <= as_of + pl.duration(days=lookahead_days))
    )

    if upcoming.is_empty():
        logger.warning("No upcoming REG games within %d days of %s", lookahead_days, as_of.isoformat())
        return None

    logger.debug("Upcoming games within window: %d", len(upcoming))

    # Get earliest game in window to identify the target week
    earliest = upcoming.sort("kickoff_utc").row(0, named=True)
    season = earliest["season"]
    week = earliest["week"]
    logger.info("Discovered NFL Week %d, %d (earliest kickoff: %s)", week, season, earliest["kickoff_utc"].isoformat())

    # Fetch the complete week from ESPN
    week_df = fetch_schedule(season=season, week=week)
    if week_df.is_empty():
        logger.warning("ESPN returned no data for Week %d, %d", week, season)
        return None

    # Partition into scheduled vs excluded
    scheduled = week_df.filter(
        (pl.col("game_type") == "REG")
        & (pl.col("source_status") == "scheduled")
    )
    excluded = week_df.filter(
        (pl.col("game_type") != "REG") | (pl.col("source_status") != "scheduled")
    )

    logger.info(
        "Week %d slate: %d scheduled, %d excluded (played/postponed/non-REG)",
        week,
        len(scheduled),
        len(excluded),
    )

    for row in scheduled.sort("kickoff_utc").to_dicts():
        logger.debug("  SCHED: %s @ %s — %s %s", row["away_team"], row["home_team"], row["gameday"], row["gametime"])
    for row in excluded.sort("kickoff_utc").to_dicts():
        logger.debug("  SKIP:  %s @ %s — %s — %s", row["away_team"], row["home_team"], row["gameday"], row["source_status"])

    return {
        "season": season,
        "week": week,
        "games": scheduled.sort("kickoff_utc").to_dicts(),
        "excluded": excluded.sort("kickoff_utc").to_dicts(),
        "as_of": as_of.isoformat(),
    }
