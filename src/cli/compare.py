"""Simulation-to-market comparison CLI."""
import argparse
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np

from cli.simulate import SimulationResult
from data.nfl.markets import OddsAPISource, OddsAPIError
from data.base.markets import MarketSnapshot, MarketEvent, MarketQuote

logger = logging.getLogger("goalpost.compare")

# Normalize ESPN abbreviations and Odds API full names to a common key
_TEAM_ALIASES: dict[str, str] = {
    # ESPN -> canonical
    "ari": "arizona", "atl": "atlanta", "bal": "baltimore", "buf": "buffalo",
    "car": "carolina", "chi": "chicago", "cin": "cincinnati", "cle": "cleveland",
    "dal": "dallas", "den": "denver", "det": "detroit", "gb": "green bay",
    "hou": "houston", "ind": "indianapolis", "jax": "jacksonville", "kc": "kansas city",
    "lv": "las vegas", "la": "los angeles", "lac": "los angeles", "mia": "miami",
    "min": "minnesota", "ne": "new england", "no": "new orleans", "nyg": "new york",
    "nyj": "new york", "phi": "philadelphia", "pit": "pittsburgh", "sea": "seattle",
    "sf": "san francisco", "tb": "tampa bay", "ten": "tennessee", "was": "washington",
    "wsh": "washington", "lar": "los angeles",
    # Odds API common variants -> canonical
    "cardinals": "arizona", "falcons": "atlanta", "ravens": "baltimore", "bills": "buffalo",
    "panthers": "carolina", "bears": "chicago", "bengals": "cincinnati", "browns": "cleveland",
    "cowboys": "dallas", "broncos": "denver", "lions": "detroit", "packers": "green bay",
    "texans": "houston", "colts": "indianapolis", "jaguars": "jacksonville", "chiefs": "kansas city",
    "raiders": "las vegas", "rams": "los angeles", "chargers": "los angeles", "dolphins": "miami",
    "vikings": "minnesota", "patriots": "new england", "saints": "new orleans",
    "giants": "new york", "jets": "new york", "eagles": "philadelphia", "steelers": "pittsburgh",
    "seahawks": "seattle", "49ers": "san francisco", "buccaneers": "tampa bay",
    "titans": "tennessee", "commanders": "washington", "football team": "washington",
    "niners": "san francisco",
}


def _canonical(name: str) -> str:
    """Normalize a team name to a canonical form for matching."""
    lower = name.lower().strip()
    # Direct alias lookup
    if lower in _TEAM_ALIASES:
        return _TEAM_ALIASES[lower]
    # Try extracting from "City Name" or "City Nickname" by checking each word
    for word in lower.split():
        if word in _TEAM_ALIASES:
            return _TEAM_ALIASES[word]
    # Last resort: return the cleaned string
    return lower


@dataclass(frozen=True)
class ComparisonRow:
    game_id: str
    home_team: str
    away_team: str
    market: str
    model_prob: float
    market_line: Optional[float]
    market_odds: Optional[int]
    edge: float


def _implied_probability(american_odds: int) -> float:
    if american_odds >= 0:
        return 100 / (american_odds + 100)
    else:
        return abs(american_odds) / (abs(american_odds) + 100)


def _find_best_quote(quotes: tuple[MarketQuote, ...], ref: str, participant: str) -> Optional[MarketQuote]:
    matching = [
        q for q in quotes
        if q.reference == ref and participant.lower() in q.participant.lower()
    ]
    if not matching:
        return None
    matching_sorted = sorted(
        matching,
        key=lambda q: (q.captured_at or datetime.min.replace(tzinfo=timezone.utc)),
        reverse=True,
    )
    return matching_sorted[0]


def _extract_market_line(event: MarketEvent, ref: str, home_team: str, away_team: str) -> Optional[tuple[float, int]]:
    if ref == "h2h":
        quote = _find_best_quote(event.quotes, "h2h", home_team)
        if quote:
            return (None, quote.odds)
        return None
    if ref == "spreads":
        quote = _find_best_quote(event.quotes, "spreads", home_team)
        if quote and quote.line is not None:
            return (quote.line, quote.odds)
        return None
    if ref == "totals":
        quote = _find_best_quote(event.quotes, "totals", "Over")
        if quote and quote.line is not None:
            return (quote.line, quote.odds)
        return None
    return None


def run_compare(sim_result: SimulationResult, snapshot: MarketSnapshot | None = None) -> list[ComparisonRow]:
    """Compare simulation results against market odds."""
    if snapshot is None:
        try:
            source = OddsAPISource()
            snapshot = source.load()
            logger.info(
                "Fetched %d events from Odds API (credits remaining: %s)",
                len(snapshot.events),
                snapshot.credits_remaining,
            )
        except OddsAPIError as exc:
            logger.warning("Could not fetch live odds: %s", exc)
            return []

    # Build lookup from canonical team pair -> MarketEvent
    market_lookup: dict[tuple[str, str], MarketEvent] = {}
    for event in snapshot.events:
        key = (_canonical(event.home_team), _canonical(event.away_team))
        market_lookup[key] = event

    rows: list[ComparisonRow] = []
    matched = 0
    unmatched = 0

    for game in sim_result.game_results:
        home = game["home_team"]
        away = game["away_team"]
        home_canon = _canonical(home)
        away_canon = _canonical(away)

        matched_event = market_lookup.get((home_canon, away_canon))
        if matched_event is None:
            # Try reversed in case home/away are swapped
            matched_event = market_lookup.get((away_canon, home_canon))

        if matched_event is None:
            logger.debug("No market match for %s (%s) vs %s (%s)", home, home_canon, away, away_canon)
            unmatched += 1
            continue

        matched += 1

        # Spread
        spread = game["spread"]
        model_home_cover = spread["home_covers"]
        spread_market = _extract_market_line(matched_event, "spreads", home, away)
        if spread_market:
            line, odds = spread_market
            market_impl = _implied_probability(odds)
            rows.append(ComparisonRow(
                game_id=game["game_id"],
                home_team=home,
                away_team=away,
                market="spread",
                model_prob=model_home_cover,
                market_line=line,
                market_odds=odds,
                edge=model_home_cover - market_impl,
            ))

        # Total
        total = game["total"]
        model_over = total["over"]
        total_market = _extract_market_line(matched_event, "totals", home, away)
        if total_market:
            line, odds = total_market
            market_impl = _implied_probability(odds)
            rows.append(ComparisonRow(
                game_id=game["game_id"],
                home_team=home,
                away_team=away,
                market="total",
                model_prob=model_over,
                market_line=line,
                market_odds=odds,
                edge=model_over - market_impl,
            ))

        # Moneyline
        ml = game["moneyline"]
        model_home_win = ml["home_win"]
        ml_market = _extract_market_line(matched_event, "h2h", home, away)
        if ml_market:
            _, odds = ml_market
            market_impl = _implied_probability(odds)
            rows.append(ComparisonRow(
                game_id=game["game_id"],
                home_team=home,
                away_team=away,
                market="moneyline",
                model_prob=model_home_win,
                market_line=None,
                market_odds=odds,
                edge=model_home_win - market_impl,
            ))

    logger.info("Market matching: %d matched, %d unmatched", matched, unmatched)
    return rows


def _format_table(rows: list[ComparisonRow]) -> str:
    if not rows:
        return "No market comparisons available."

    lines = []
    lines.append(f"{'='*100}")
    lines.append(f"{'Game':<25} {'Market':<12} {'Model%':<10} {'Line':<10} {'Odds':<10} {'Edge':<10} {'Rating':<10}")
    lines.append(f"{'-'*100}")

    for row in rows:
        game_str = f"{row.home_team} vs {row.away_team}"
        line_str = f"{row.market_line:+.1f}" if row.market_line is not None else "N/A"
        odds_str = str(row.market_odds) if row.market_odds is not None else "N/A"
        edge_pct = row.edge * 100
        rating = "STRONG" if abs(edge_pct) > 5 else "MODERATE" if abs(edge_pct) > 2 else "WEAK"
        direction = "+" if edge_pct > 0 else ""
        lines.append(
            f"{game_str:<25} {row.market:<12} "
            f"{row.model_prob*100:>7.1f}%   {line_str:<10} "
            f"{odds_str:<10} {direction}{edge_pct:>+6.1f}%   {rating:<10}"
        )

    lines.append(f"{'='*100}")
    lines.append(f"Total edges found: {len(rows)}")
    strong = sum(1 for r in rows if abs(r.edge) > 0.05)
    lines.append(f"Strong edges (|>5%|): {strong}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Compare simulations to market odds")
    parser.add_argument("--dataset", type=Path, required=True, help="Dataset directory")
    parser.add_argument("--week", type=int, required=True, help="NFL week number")
    parser.add_argument("--season", type=int, required=True, help="NFL season year")
    parser.add_argument("--n-sims", type=int, default=10000, help="Simulations per game")
    args = parser.parse_args()

    from cli.simulate import run_simulation, SimulationRequest

    sim_result = run_simulation(SimulationRequest(
        dataset_dir=Path(args.dataset),
        week=args.week,
        season=args.season,
        n_sims=args.n_sims,
    ))

    rows = run_compare(sim_result)
    print(_format_table(rows))


if __name__ == "__main__":
    main()
