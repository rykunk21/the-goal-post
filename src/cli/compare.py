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
    edge: Optional[float]  # None when no odds data available


def _implied_probability(american_odds: int) -> float:
    if american_odds >= 0:
        return 100 / (american_odds + 100)
    else:
        return abs(american_odds) / (abs(american_odds) + 100)


def _find_best_quote(quotes: tuple[MarketQuote, ...], ref: str, participant: str) -> Optional[MarketQuote]:
    """Find the most recent quote for a participant, using canonical name matching."""
    target = _canonical(participant)
    matching = [
        q for q in quotes
        if q.reference == ref and _canonical(q.participant) == target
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

        # Spread — always show, even when odds are missing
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
        else:
            rows.append(ComparisonRow(
                game_id=game["game_id"],
                home_team=home,
                away_team=away,
                market="spread",
                model_prob=model_home_cover,
                market_line=None,
                market_odds=None,
                edge=None,
            ))

        # Total — always show, even when odds are missing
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
        else:
            rows.append(ComparisonRow(
                game_id=game["game_id"],
                home_team=home,
                away_team=away,
                market="total",
                model_prob=model_over,
                market_line=None,
                market_odds=None,
                edge=None,
            ))

        # Moneyline — always show, even when odds are missing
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
        else:
            rows.append(ComparisonRow(
                game_id=game["game_id"],
                home_team=home,
                away_team=away,
                market="moneyline",
                model_prob=model_home_win,
                market_line=None,
                market_odds=None,
                edge=None,
            ))

    # Also add rows for games with NO odds data at all
    for game in sim_result.game_results:
        home = game["home_team"]
        away = game["away_team"]
        home_canon = _canonical(home)
        away_canon = _canonical(away)
        matched_event = market_lookup.get((home_canon, away_canon)) or market_lookup.get((away_canon, home_canon))
        if matched_event is not None:
            continue  # already handled above
        # No market data at all — still show model probs
        rows.append(ComparisonRow(
            game_id=game["game_id"],
            home_team=home,
            away_team=away,
            market="spread",
            model_prob=game["spread"]["home_covers"],
            market_line=None,
            market_odds=None,
            edge=None,
        ))
        rows.append(ComparisonRow(
            game_id=game["game_id"],
            home_team=home,
            away_team=away,
            market="total",
            model_prob=game["total"]["over"],
            market_line=None,
            market_odds=None,
            edge=None,
        ))
        rows.append(ComparisonRow(
            game_id=game["game_id"],
            home_team=home,
            away_team=away,
            market="moneyline",
            model_prob=game["moneyline"]["home_win"],
            market_line=None,
            market_odds=None,
            edge=None,
        ))

    logger.info("Market matching: %d matched, %d unmatched", matched, unmatched)
    return rows


def _suggested_bet(row: ComparisonRow) -> str:
    """Return a human-readable suggested bet based on edge direction."""
    # No odds — can't compute edge, but we can still show model lean
    if row.edge is None:
        if row.market == "spread":
            # Without a line, just show which side the model favors
            return f"Lean {row.home_team}" if row.model_prob > 0.5 else f"Lean {row.away_team}"
        if row.market == "total":
            return "Lean OVER" if row.model_prob > 0.5 else "Lean UNDER"
        if row.market == "moneyline":
            return f"Lean {row.home_team}" if row.model_prob > 0.5 else f"Lean {row.away_team}"
        return "N/A"

    if row.market == "spread" and row.market_line is not None:
        if row.edge > 0:
            return f"{row.home_team} {row.market_line:+.1f}"
        else:
            return f"{row.away_team} {-row.market_line:+.1f}"
    if row.market == "total" and row.market_line is not None:
        if row.edge > 0:
            return f"OVER {row.market_line:.1f}"
        else:
            return f"UNDER {row.market_line:.1f}"
    if row.market == "moneyline":
        if row.edge > 0:
            return f"{row.home_team} ML"
        else:
            return f"{row.away_team} ML"
    return "N/A"


def _format_table(rows: list[ComparisonRow]) -> str:
    if not rows:
        return "No market comparisons available."

    # Sort by absolute edge descending; None edges (no odds) go to the bottom
    rows_sorted = sorted(
        rows,
        key=lambda r: (abs(r.edge) if r.edge is not None else -1, r.edge is not None),
        reverse=True,
    )

    lines = []
    lines.append(f"{'='*120}")
    lines.append(
        f"{'Game':<26} {'Market':<10} {'Model%':<8} {'Suggested Bet':<22} "
        f"{'Odds':<8} {'Edge':<10} {'Conf':<8}"
    )
    lines.append(f"{'-'*120}")

    for row in rows_sorted:
        game_str = f"{row.home_team} vs {row.away_team}"
        odds_str = str(row.market_odds) if row.market_odds is not None else "N/A"
        bet = _suggested_bet(row)
        if row.edge is not None:
            edge_pct = row.edge * 100
            conf = (
                "STRONG" if abs(edge_pct) > 5
                else "MODERATE" if abs(edge_pct) > 2
                else "WEAK"
            )
            direction = "+" if edge_pct > 0 else ""
            edge_str = f"{direction}{edge_pct:+.1f}%"
        else:
            edge_str = "N/A"
            conf = "—"
        lines.append(
            f"{game_str:<26} {row.market:<10} "
            f"{row.model_prob*100:>6.1f}%  {bet:<22} "
            f"{odds_str:<8} {edge_str:<10} {conf:<8}"
        )

    lines.append(f"{'='*120}")
    with_odds = sum(1 for r in rows_sorted if r.edge is not None)
    without_odds = sum(1 for r in rows_sorted if r.edge is None)
    strong = sum(1 for r in rows_sorted if r.edge is not None and abs(r.edge) > 0.05)
    moderate = sum(1 for r in rows_sorted if r.edge is not None and 0.02 < abs(r.edge) <= 0.05)
    lines.append(
        f"Total comparisons: {len(rows_sorted)}  |  "
        f"With odds: {with_odds}  |  "
        f"Without odds: {without_odds}  |  "
        f"Strong: {strong}  |  Moderate: {moderate}"
    )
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
