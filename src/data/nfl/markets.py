"""NFL-specific market data implementation using The Odds API."""
import json
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from data.base.markets import (
    MarketDataSource,
    MarketSnapshot,
    MarketEvent,
    MarketQuote,
)

MAIN_MARKETS = ("h2h", "spreads", "totals")
API_BASE = "https://api.the-odds-api.com/v4/sports/americanfootball_nfl/odds"


class OddsAPIError(ValueError):
    """Sanitized Odds API error without credential-bearing URLs."""


def _parse_iso(value) -> Optional[datetime]:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except (ValueError, TypeError):
        return None


def _parse_odds(item: dict) -> int:
    """Extract American odds from an outcome item."""
    for key in ("price", "odds"):
        if key in item and isinstance(item[key], (int, float)):
            return int(item[key])
    raise OddsAPIError(f"No odds found in outcome: {item}")


def _parse_line(item: dict) -> Optional[float]:
    """Extract line/spread/total from an outcome item."""
    for key in ("point", "line", "spread"):
        if key in item:
            val = item[key]
            if isinstance(val, (int, float)):
                return float(val)
            if isinstance(val, str):
                try:
                    return float(val)
                except ValueError:
                    pass
    return None


@dataclass
class OddsAPISource(MarketDataSource):
    """One NFL odds request per load, requiring ODDS_API key."""

    regions: str = "us"
    markets: str = ",".join(MAIN_MARKETS)
    odds_format: str = "american"
    date_format: str = "iso"

    def load(self) -> MarketSnapshot:
        api_key = os.environ.get("ODDS_API")
        if not api_key:
            raise OddsAPIError(
                "ODDS_API environment variable is required. "
                "Get a key at https://the-odds-api.com"
            )

        params = {
            "apiKey": api_key,
            "regions": self.regions,
            "markets": self.markets,
            "oddsFormat": self.odds_format,
            "dateFormat": self.date_format,
        }
        url = f"{API_BASE}?{urlencode(params)}"
        # Redact key from any error message
        redacted_url = re.sub(r"apiKey=[^&]+", "apiKey=[redacted]", url)

        req = Request(url, headers={
            "User-Agent": "goalpost/0.1.0",
            "Accept": "application/json",
        })

        try:
            with urlopen(req, timeout=30) as response:
                data = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:500]
            raise OddsAPIError(
                f"Odds API HTTP {exc.code}: {body}"
            ) from None
        except Exception as exc:
            raise OddsAPIError(f"Odds API request failed: {exc}") from exc

        events = []
        for raw_event in data:
            if not isinstance(raw_event, dict):
                continue

            event_id = raw_event.get("id", "")
            home_team = raw_event.get("home_team", "")
            away_team = raw_event.get("away_team", "")
            commence_time = _parse_iso(raw_event.get("commence_time"))

            quotes: list[MarketQuote] = []
            for bookmaker in raw_event.get("bookmakers", []):
                for market in bookmaker.get("markets", []):
                    ref = market.get("key", "")
                    if ref not in MAIN_MARKETS:
                        continue
                    for outcome in market.get("outcomes", []):
                        quotes.append(
                            MarketQuote(
                                reference=ref,
                                participant=outcome.get("name", ""),
                                line=_parse_line(outcome),
                                odds=_parse_odds(outcome),
                                captured_at=_parse_iso(bookmaker.get("last_update")),
                            )
                        )

            events.append(
                MarketEvent(
                    event_id=event_id,
                    home_team=home_team,
                    away_team=away_team,
                    kickoff=commence_time,
                    quotes=tuple(quotes),
                )
            )

        headers = getattr(response, "headers", {})
        credits_used = headers.get("X-Requests-Used")
        credits_remaining = headers.get("X-Requests-Remaining")

        return MarketSnapshot(
            events=tuple(events),
            source="odds_api",
            credits_used=int(credits_used) if credits_used else None,
            credits_remaining=int(credits_remaining) if credits_remaining else None,
        )
