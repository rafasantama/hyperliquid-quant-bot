"""Abstract base class and data types for all trading strategies."""
from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum, auto


class Side(Enum):
    BUY = "buy"
    SELL = "sell"


class OrderType(Enum):
    LIMIT = "limit"
    MARKET = "market"


class StrategyState(Enum):
    INITIALIZING = auto()
    RUNNING = auto()
    PAUSED = auto()
    STOPPED = auto()


@dataclass(frozen=True)
class TickData:
    """A single price snapshot from the market data feed."""

    timestamp: float
    coin: str
    mid_price: float
    bid_price: float = 0.0
    ask_price: float = 0.0
    bid_size: float = 0.0
    ask_size: float = 0.0


@dataclass(frozen=True)
class FillEvent:
    """Notification that an order has been filled on-exchange."""

    timestamp: float
    coin: str
    side: Side
    price: float
    size: float
    fee: float
    oid: int
    cloid: str


@dataclass(frozen=True)
class OrderEvent:
    """An order that a strategy wants to place.

    Strategies emit these; the risk manager validates them before execution.
    """

    coin: str
    side: Side
    size: float
    price: float
    order_type: OrderType = OrderType.LIMIT
    tif: str = "Gtc"
    reduce_only: bool = False
    cloid: str = field(default_factory=lambda: "0x" + uuid.uuid4().hex)
    strategy_name: str = ""
    reason: str = ""


class BaseStrategy(ABC):
    """Abstract base for all trading strategies.

    Subclasses must implement on_tick, on_fill, and initialize.
    """

    def __init__(self, name: str) -> None:
        self.name = name
        self.state = StrategyState.INITIALIZING

    @abstractmethod
    async def on_tick(self, tick: TickData) -> list[OrderEvent]:
        """Process a price tick. Return order events to place (may be empty)."""
        ...

    @abstractmethod
    async def on_fill(self, fill: FillEvent) -> list[OrderEvent]:
        """React to an order fill. Return follow-up orders (may be empty)."""
        ...

    @abstractmethod
    async def initialize(self) -> None:
        """One-time setup: load historical data, compute initial indicators."""
        ...

    def pause(self) -> None:
        self.state = StrategyState.PAUSED

    def resume(self) -> None:
        self.state = StrategyState.RUNNING

    def stop(self) -> None:
        self.state = StrategyState.STOPPED

    @property
    def is_active(self) -> bool:
        return self.state == StrategyState.RUNNING
