"""Volatility-Adjusted Dynamic Dollar-Cost Averaging strategy.

Places geometric grid buy orders that scale with volatility and distance from
a long-term moving average.  Pauses during euphoric conditions and distributes
accumulated positions when price is extended above the mean.
"""
from __future__ import annotations

import math
import time
from collections import deque

from core.client import HyperliquidClient, round_price, round_size
from core.config import DCAStrategyConfig, Settings
from core.logger import get_logger
from strategies.base import (
    BaseStrategy,
    FillEvent,
    OrderEvent,
    OrderType,
    Side,
    StrategyState,
    TickData,
)

log = get_logger("dynamic_dca")


class DynamicDCA(BaseStrategy):
    """Volatility-adjusted geometric DCA accumulation strategy."""

    def __init__(
        self,
        settings: Settings,
        client: HyperliquidClient,
        coin: str = "ETH",
    ) -> None:
        super().__init__(name=f"dynamic_dca_{coin}")
        self.coin = coin
        self._client = client
        self._cfg: DCAStrategyConfig = settings.app.strategy.dynamic_dca

        buf_size = max(self._cfg.sma_period, self._cfg.vol_lookback_hours)
        self._price_history: deque[float] = deque(maxlen=buf_size)

        self._last_order_time: float = 0.0
        self._total_bought: float = 0.0
        self._total_cost: float = 0.0
        self._active_orders: dict[str, OrderEvent] = {}
        self._baseline_vol: float | None = None
        self._sz_decimals: int = 4

    # ── Lifecycle ─────────────────────────────────────────────

    async def bootstrap_position(self, fills: list[dict[str, object]]) -> None:
        """Rebuild position state from historical exchange fills.

        Called at startup so the strategy knows about positions accumulated
        in previous sessions.
        """
        total_bought = 0.0
        total_sold = 0.0
        total_cost = 0.0
        for f in fills:
            if f.get("coin") != self.coin:
                continue
            sz = float(f.get("sz", 0))
            px = float(f.get("px", 0))
            if f.get("side") == "B":
                total_bought += sz
                total_cost += sz * px
            else:
                total_sold += sz

        net = max(0.0, total_bought - total_sold)
        if net > 0 and total_bought > 0:
            avg_px = total_cost / total_bought
            self._total_bought = net
            self._total_cost = net * avg_px
            log.info(
                "position_bootstrapped",
                coin=self.coin,
                position=round(net, 6),
                avg_entry=round(avg_px, 2),
                fills_processed=len([f for f in fills if f.get("coin") == self.coin]),
            )

    async def initialize(self) -> None:
        """Bootstrap indicators from historical 1-hour candles."""
        log.info("dca_initializing", coin=self.coin)

        self._sz_decimals = await self._client.get_sz_decimals(self.coin)

        now_ms = int(time.time() * 1000)
        lookback_ms = self._cfg.sma_period * 3_600_000
        start_ms = now_ms - lookback_ms

        try:
            candles = await self._client.get_candles(
                self.coin, "1h", start_ms, now_ms
            )
            for c in candles:
                close = float(c.get("c", c.get("close", 0)))
                if close > 0:
                    self._price_history.append(close)

            if len(self._price_history) >= self._cfg.vol_lookback_hours:
                self._baseline_vol = self._compute_volatility()

            log.info(
                "dca_initialized",
                coin=self.coin,
                candles_loaded=len(self._price_history),
                baseline_vol=self._baseline_vol,
                sma_long=self._compute_sma(self._cfg.sma_period),
            )
            self.state = StrategyState.RUNNING

        except Exception:
            log.exception("dca_initialization_failed", coin=self.coin)
            self.state = StrategyState.STOPPED

    # ── Core hooks ────────────────────────────────────────────

    async def on_tick(self, tick: TickData) -> list[OrderEvent]:
        if not self.is_active or tick.coin != self.coin:
            return []

        self._price_history.append(tick.mid_price)
        price = tick.mid_price

        if len(self._price_history) < self._cfg.sma_period:
            return []

        sma_long = self._compute_sma(self._cfg.sma_period)
        sma_short = self._compute_sma(self._cfg.sma_short_period)
        sigma = self._compute_volatility()

        if sma_long is None or sma_short is None or sigma is None or sigma <= 0:
            return []

        if self._should_pause(price, sma_short, sigma):
            log.debug(
                "dca_paused_euphoria",
                price=price, sma_short=round(sma_short, 2), sigma=round(sigma, 2),
            )
            return []

        if self._should_distribute(price, sma_long, sigma):
            return self._generate_distribution_orders(price, sma_long, sigma)

        interval_sec = self._cfg.interval_hours * 3600
        if time.time() - self._last_order_time < interval_sec:
            return []

        return self._generate_accumulation_orders(price, sma_long, sigma)

    async def on_fill(self, fill: FillEvent) -> list[OrderEvent]:
        if fill.coin != self.coin:
            return []

        self._active_orders.pop(fill.cloid, None)

        if fill.side == Side.BUY:
            self._total_bought += fill.size
            self._total_cost += fill.size * fill.price
            log.info(
                "dca_buy_fill",
                coin=self.coin,
                size=fill.size,
                price=fill.price,
                position=round(self._total_bought, 6),
                avg_entry=round(self.avg_entry_price, 2),
            )
        else:
            self._total_bought = max(0.0, self._total_bought - fill.size)
            log.info(
                "dca_sell_fill",
                coin=self.coin,
                size=fill.size,
                price=fill.price,
                position=round(self._total_bought, 6),
            )

        return []

    # ── Indicator computation ─────────────────────────────────

    def _compute_sma(self, period: int) -> float | None:
        if len(self._price_history) < period:
            return None
        prices = list(self._price_history)[-period:]
        return sum(prices) / len(prices)

    def _compute_volatility(self) -> float | None:
        n = min(self._cfg.vol_lookback_hours, len(self._price_history))
        if n < 20:
            return None
        prices = list(self._price_history)[-n:]
        mean = sum(prices) / n
        variance = sum((p - mean) ** 2 for p in prices) / (n - 1)
        return math.sqrt(variance)

    def _vol_multiplier(self, current_vol: float) -> float:
        if self._baseline_vol is None or self._baseline_vol <= 0:
            return 1.0
        return max(1.0, current_vol / self._baseline_vol)

    # ── Signal conditions ─────────────────────────────────────

    def _should_pause(self, price: float, sma_short: float, sigma: float) -> bool:
        """Pause accumulation when price is euphoric (above short SMA + threshold)."""
        return price > sma_short + self._cfg.pause_sigma_threshold * sigma

    def _should_distribute(self, price: float, sma_long: float, sigma: float) -> bool:
        """Begin profit-taking when price is extended above long SMA."""
        return price > sma_long + 3.0 * sigma and self._total_bought > 0

    # ── Order generation ──────────────────────────────────────

    def _generate_accumulation_orders(
        self, price: float, sma_long: float, sigma: float
    ) -> list[OrderEvent]:
        orders: list[OrderEvent] = []

        min_sigma = price * self._cfg.min_spread_pct
        effective_sigma = max(sigma, min_sigma)

        vol_mult = self._vol_multiplier(effective_sigma)

        for level in self._cfg.sigma_levels:
            grid_price = sma_long - level * effective_sigma
            if grid_price <= 0 or grid_price > price:
                continue

            distance = (sma_long - grid_price) / effective_sigma if effective_sigma > 0 else 0
            size_usd = self._cfg.base_size_usd * math.log1p(distance) * vol_mult
            size_coins = size_usd / grid_price if grid_price > 0 else 0

            if size_coins <= 0:
                continue

            rounded_px = round_price(grid_price, is_buy=True)
            rounded_sz = round_size(size_coins, self._sz_decimals)
            if rounded_sz <= 0 or rounded_px <= 0:
                continue

            notional = rounded_sz * rounded_px
            if notional < 10.0:
                rounded_sz = round_size(10.5 / rounded_px, self._sz_decimals)
                if rounded_sz <= 0:
                    continue

            order = OrderEvent(
                coin=self.coin,
                side=Side.BUY,
                size=rounded_sz,
                price=rounded_px,
                order_type=OrderType.LIMIT,
                strategy_name=self.name,
                reason=f"dca_grid_{level}sigma",
            )
            orders.append(order)
            self._active_orders[order.cloid] = order

        if orders:
            self._last_order_time = time.time()
            log.info(
                "dca_accumulation_orders",
                coin=self.coin,
                count=len(orders),
                price=round(price, 2),
                sma_200=round(sma_long, 2),
                raw_sigma=round(sigma, 2),
                effective_sigma=round(effective_sigma, 2),
                sigma_floored=effective_sigma > sigma,
            )

        return orders

    def _generate_distribution_orders(
        self, price: float, sma_long: float, sigma: float
    ) -> list[OrderEvent]:
        sell_pct = 0.10
        sell_size = round_size(self._total_bought * sell_pct, self._sz_decimals)
        if sell_size <= 0:
            return []

        order = OrderEvent(
            coin=self.coin,
            side=Side.SELL,
            size=sell_size,
            price=round_price(price * 0.999, is_buy=False),
            order_type=OrderType.LIMIT,
            strategy_name=self.name,
            reason="dca_distribution",
        )
        self._active_orders[order.cloid] = order
        log.info(
            "dca_distribution_order",
            coin=self.coin,
            sell_size=sell_size,
            price=round(price, 2),
            sma_200=round(sma_long, 2),
        )
        return [order]

    # ── Public state ──────────────────────────────────────────

    @property
    def avg_entry_price(self) -> float:
        if self._total_bought <= 0:
            return 0.0
        return self._total_cost / self._total_bought

    @property
    def position_size(self) -> float:
        return self._total_bought

    @property
    def cost_basis(self) -> float:
        return self._total_cost

    @property
    def current_sma(self) -> float | None:
        return self._compute_sma(self._cfg.sma_period)

    @property
    def current_sigma(self) -> float | None:
        return self._compute_volatility()

    @property
    def effective_sigma(self) -> float | None:
        sigma = self.current_sigma
        if sigma is None:
            return None
        last_price = self._price_history[-1] if self._price_history else 0.0
        if last_price <= 0:
            return sigma
        return max(sigma, last_price * self._cfg.min_spread_pct)

    @property
    def is_sigma_floored(self) -> bool:
        raw = self.current_sigma
        eff = self.effective_sigma
        if raw is None or eff is None:
            return False
        return eff > raw

    @property
    def current_mode(self) -> str:
        """Return the strategy's current operating mode as a human-readable string."""
        if not self._price_history:
            return "initializing"

        price = self._price_history[-1]
        sma_long = self._compute_sma(self._cfg.sma_period)
        sma_short = self._compute_sma(self._cfg.sma_short_period)
        sigma = self._compute_volatility()

        if sma_long is None or sma_short is None or sigma is None or sigma <= 0:
            return "warming up"

        if self._should_pause(price, sma_short, sigma):
            return "paused (euphoria)"
        if self._should_distribute(price, sma_long, sigma):
            return "distributing"
        return "accumulating"

    @property
    def next_order_eta_sec(self) -> float:
        """Seconds until the next order cycle, or 0 if due now."""
        interval_sec = self._cfg.interval_hours * 3600
        elapsed = time.time() - self._last_order_time
        remaining = interval_sec - elapsed
        return max(0.0, remaining)

    @property
    def grid_levels(self) -> list[float]:
        """Compute the current grid price levels without placing orders."""
        sma = self.current_sma
        eff_sigma = self.effective_sigma
        if sma is None or eff_sigma is None or eff_sigma <= 0:
            return []
        return [round(sma - level * eff_sigma, 2) for level in self._cfg.sigma_levels]

    @property
    def config_snapshot(self) -> dict[str, object]:
        """Key configuration parameters for display."""
        return {
            "sigma_levels": self._cfg.sigma_levels,
            "interval_hours": self._cfg.interval_hours,
            "base_size_usd": self._cfg.base_size_usd,
            "min_spread_pct": self._cfg.min_spread_pct,
            "sma_period": self._cfg.sma_period,
            "vol_lookback": self._cfg.vol_lookback_hours,
        }
