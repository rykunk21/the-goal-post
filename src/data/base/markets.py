"""Base market data abstractions. Sport-agnostic interfaces for live odds and quotes."""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from typing import Optional


@dataclass(frozen=True)
class MarketQuote:
    reference: str  # e.g., "h2h", "spreads", "totals"
    participant: str  # team name, "Over", "Under"
    line: Optional[float]
    odds: int  # American odds
    captured_at: Optional[datetime] = None


@dataclass(frozen=True)
class MarketEvent:
    event_id: str
    home_team: str
    away_team: str
    kickoff: Optional[datetime]
    quotes: tuple[MarketQuote, ...]


@dataclass(frozen=True)
class MarketSnapshot:
    events: tuple[MarketEvent, ...]
    source: str
    credits_used: Optional[int] = None
    credits_remaining: Optional[int] = None


class MarketDataSource(ABC):
    """Acquire one comparison snapshot. Calling load again is an explicit refresh."""

    @abstractmethod
    def load(self) -> MarketSnapshot:
        """Return events and exact quote timestamps, including missing coverage."""
