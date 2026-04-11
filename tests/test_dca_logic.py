"""Tests for the Dynamic DCA strategy signal logic."""
from __future__ import annotations

import math
import time
from collections import deque
from unittest.mock import AsyncMock, MagicMock

import pytest

from strategies.base import OrderEvent, Side, TickData
from strategies.dynamic_dca import DynamicDCA


def _make_dca(
    sma_period: int = 200,
    sma_short: int = 50,
    vol_lookback: int = 168,
    base_size_usd: float = 10.0,
    sigma_levels: list[float] | None = None,
    interval_hours: int = 0,
    min_spread_pct: float = 0.005,
) -> DynamicDCA:
    """Create a DynamicDCA instance with mocked dependencies."""
    settings = MagicMock()
    settings.app.strategy.dynamic_dca.enabled = True
    settings.app.strategy.dynamic_dca.base_size_usd = base_size_usd
    settings.app.strategy.dynamic_dca.interval_hours = interval_hours
    settings.app.strategy.dynamic_dca.sma_period = sma_period
    settings.app.strategy.dynamic_dca.sma_short_period = sma_short
    settings.app.strategy.dynamic_dca.sigma_levels = sigma_levels or [1.0, 2.0, 3.0]
    settings.app.strategy.dynamic_dca.pause_sigma_threshold = 2.0
    settings.app.strategy.dynamic_dca.vol_lookback_hours = vol_lookback
    settings.app.strategy.dynamic_dca.min_spread_pct = min_spread_pct

    client = MagicMock()
    client.get_candles = AsyncMock(return_value=[])

    dca = DynamicDCA(settings, client, coin="ETH")
    return dca


def _fill_prices(dca: DynamicDCA, prices: list[float]) -> None:
    """Directly populate the price history buffer."""
    dca._price_history = deque(prices, maxlen=len(prices) + 100)


class TestSMAComputation:
    def test_basic_sma(self) -> None:
        dca = _make_dca(sma_period=5)
        _fill_prices(dca, [100, 200, 300, 400, 500])
        assert dca._compute_sma(5) == 300.0

    def test_sma_insufficient_data(self) -> None:
        dca = _make_dca(sma_period=10)
        _fill_prices(dca, [100, 200])
        assert dca._compute_sma(10) is None

    def test_sma_uses_tail(self) -> None:
        dca = _make_dca(sma_period=3)
        _fill_prices(dca, [100, 200, 300, 400, 500])
        assert dca._compute_sma(3) == 400.0


class TestVolatilityComputation:
    def test_constant_prices_zero_vol(self) -> None:
        dca = _make_dca(vol_lookback=50)
        _fill_prices(dca, [100.0] * 50)
        assert dca._compute_volatility() == 0.0

    def test_known_volatility(self) -> None:
        prices = [100.0, 110.0, 90.0, 105.0, 95.0] * 10
        dca = _make_dca(vol_lookback=50)
        _fill_prices(dca, prices)
        vol = dca._compute_volatility()
        assert vol is not None
        assert vol > 0

    def test_insufficient_data(self) -> None:
        dca = _make_dca(vol_lookback=100)
        _fill_prices(dca, [100.0] * 10)
        assert dca._compute_volatility() is None


class TestPauseCondition:
    def test_pause_when_euphoric(self) -> None:
        dca = _make_dca()
        assert dca._should_pause(price=2200, sma_short=2000, sigma=50) is True

    def test_no_pause_below_threshold(self) -> None:
        dca = _make_dca()
        assert dca._should_pause(price=2050, sma_short=2000, sigma=50) is False

    def test_boundary_exactly_at_threshold(self) -> None:
        dca = _make_dca()
        assert dca._should_pause(price=2100, sma_short=2000, sigma=50) is False


class TestDistributionCondition:
    def test_distribute_when_extended(self) -> None:
        dca = _make_dca()
        dca._total_bought = 1.0
        assert dca._should_distribute(price=2200, sma_long=2000, sigma=50) is True

    def test_no_distribute_without_position(self) -> None:
        dca = _make_dca()
        dca._total_bought = 0.0
        assert dca._should_distribute(price=2200, sma_long=2000, sigma=50) is False

    def test_no_distribute_below_threshold(self) -> None:
        dca = _make_dca()
        dca._total_bought = 1.0
        assert dca._should_distribute(price=2100, sma_long=2000, sigma=50) is False


class TestAccumulationOrders:
    def test_generates_orders_below_sma(self) -> None:
        dca = _make_dca(sigma_levels=[1.0, 2.0], base_size_usd=10.0, interval_hours=0)
        dca._last_order_time = 0.0
        orders = dca._generate_accumulation_orders(
            price=2000.0, sma_long=2000.0, sigma=100.0,
        )
        assert len(orders) == 2
        assert all(o.side == Side.BUY for o in orders)
        assert all(o.coin == "ETH" for o in orders)
        assert orders[0].price == 1900.0
        assert orders[1].price == 1800.0

    def test_skips_levels_above_price(self) -> None:
        dca = _make_dca(sigma_levels=[1.0, 2.0, 3.0], interval_hours=0)
        dca._last_order_time = 0.0
        orders = dca._generate_accumulation_orders(
            price=1850.0, sma_long=2000.0, sigma=100.0,
        )
        grid_prices = [o.price for o in orders]
        assert all(p <= 1850.0 for p in grid_prices)

    def test_size_scaling_increases_with_distance(self) -> None:
        dca = _make_dca(sigma_levels=[1.0, 2.0], base_size_usd=10.0, interval_hours=0)
        dca._last_order_time = 0.0
        orders = dca._generate_accumulation_orders(
            price=1700.0, sma_long=2000.0, sigma=100.0,
        )
        if len(orders) == 2:
            assert orders[1].size >= orders[0].size


class TestDistributionOrders:
    def test_sells_fraction_of_position(self) -> None:
        dca = _make_dca()
        dca._total_bought = 1.0
        orders = dca._generate_distribution_orders(
            price=2200.0, sma_long=2000.0, sigma=50.0,
        )
        assert len(orders) == 1
        assert orders[0].side == Side.SELL
        assert orders[0].size == 0.1

    def test_no_distribution_empty_position(self) -> None:
        dca = _make_dca()
        dca._total_bought = 0.0
        orders = dca._generate_distribution_orders(
            price=2200.0, sma_long=2000.0, sigma=50.0,
        )
        assert len(orders) == 0


class TestPositionTracking:
    def test_avg_entry_price(self) -> None:
        dca = _make_dca()
        dca._total_bought = 2.0
        dca._total_cost = 3800.0
        assert dca.avg_entry_price == 1900.0

    def test_avg_entry_empty(self) -> None:
        dca = _make_dca()
        assert dca.avg_entry_price == 0.0


class TestSigmaFloor:
    """Verify the minimum-spread floor prevents grid collapse in low volatility."""

    def test_floor_activates_when_sigma_is_tiny(self) -> None:
        dca = _make_dca(
            sigma_levels=[0.5, 1.0, 2.0],
            interval_hours=0,
            min_spread_pct=0.005,
        )
        dca._last_order_time = 0.0
        orders = dca._generate_accumulation_orders(
            price=2000.0, sma_long=2000.0, sigma=1.0,
        )
        assert len(orders) > 0
        for o in orders:
            distance_pct = (2000.0 - o.price) / 2000.0
            assert distance_pct >= 0.002, (
                f"Order at {o.price} is only {distance_pct:.4%} below market"
            )

    def test_floor_does_not_interfere_with_high_vol(self) -> None:
        dca = _make_dca(
            sigma_levels=[1.0, 2.0],
            interval_hours=0,
            min_spread_pct=0.005,
        )
        dca._last_order_time = 0.0
        orders = dca._generate_accumulation_orders(
            price=2000.0, sma_long=2000.0, sigma=100.0,
        )
        assert len(orders) == 2
        assert orders[0].price == 1900.0
        assert orders[1].price == 1800.0

    def test_effective_sigma_replaces_raw(self) -> None:
        dca = _make_dca(
            sigma_levels=[1.0],
            interval_hours=0,
            min_spread_pct=0.01,
        )
        dca._last_order_time = 0.0
        orders = dca._generate_accumulation_orders(
            price=2000.0, sma_long=2000.0, sigma=0.5,
        )
        assert len(orders) == 1
        expected = 2000.0 - 1.0 * (2000.0 * 0.01)
        assert orders[0].price <= expected


class TestBootstrapPosition:
    """Verify strategy rebuilds position from historical fills."""

    @pytest.mark.asyncio
    async def test_bootstrap_from_buys(self) -> None:
        dca = _make_dca()
        fills = [
            {"coin": "ETH", "side": "B", "sz": "0.5", "px": "1800.0"},
            {"coin": "ETH", "side": "B", "sz": "0.3", "px": "1900.0"},
            {"coin": "BTC", "side": "B", "sz": "0.01", "px": "40000"},
        ]
        await dca.bootstrap_position(fills)
        assert abs(dca._total_bought - 0.8) < 1e-9
        assert dca.avg_entry_price > 0

    @pytest.mark.asyncio
    async def test_bootstrap_net_of_sells(self) -> None:
        dca = _make_dca()
        fills = [
            {"coin": "ETH", "side": "B", "sz": "1.0", "px": "2000.0"},
            {"coin": "ETH", "side": "S", "sz": "0.3", "px": "2100.0"},
        ]
        await dca.bootstrap_position(fills)
        assert abs(dca._total_bought - 0.7) < 1e-9

    @pytest.mark.asyncio
    async def test_bootstrap_empty_fills(self) -> None:
        dca = _make_dca()
        await dca.bootstrap_position([])
        assert dca._total_bought == 0.0
        assert dca.avg_entry_price == 0.0


class TestStrategyProperties:
    """Verify the new read-only properties on DynamicDCA."""

    def test_current_sma_returns_value(self) -> None:
        dca = _make_dca(sma_period=5)
        _fill_prices(dca, [100, 200, 300, 400, 500])
        assert dca.current_sma == 300.0

    def test_current_sma_returns_none_insufficient(self) -> None:
        dca = _make_dca(sma_period=200)
        _fill_prices(dca, [100.0] * 10)
        assert dca.current_sma is None

    def test_current_sigma(self) -> None:
        prices = [100.0, 110.0, 90.0, 105.0, 95.0] * 10
        dca = _make_dca(vol_lookback=50)
        _fill_prices(dca, prices)
        assert dca.current_sigma is not None
        assert dca.current_sigma > 0

    def test_effective_sigma_floor(self) -> None:
        dca = _make_dca(vol_lookback=50, min_spread_pct=0.01)
        _fill_prices(dca, [2000.0] * 50)
        assert dca.current_sigma == 0.0
        assert dca.effective_sigma == 2000.0 * 0.01
        assert dca.is_sigma_floored is True

    def test_effective_sigma_no_floor(self) -> None:
        prices = [100.0, 110.0, 90.0, 105.0, 95.0] * 10
        dca = _make_dca(vol_lookback=50, min_spread_pct=0.0001)
        _fill_prices(dca, prices)
        assert dca.is_sigma_floored is False

    def test_current_mode_accumulating(self) -> None:
        dca = _make_dca(sma_period=5, sma_short=3, vol_lookback=50)
        _fill_prices(dca, [100.0, 110.0, 90.0, 105.0, 95.0] * 10)
        assert dca.current_mode in ("accumulating", "distributing", "paused (euphoria)")

    def test_current_mode_warming_up(self) -> None:
        dca = _make_dca(sma_period=200)
        _fill_prices(dca, [100.0] * 5)
        assert dca.current_mode == "warming up"

    def test_grid_levels(self) -> None:
        dca = _make_dca(sma_period=5, vol_lookback=50, sigma_levels=[1.0, 2.0])
        _fill_prices(dca, [100.0, 110.0, 90.0, 105.0, 95.0] * 10)
        levels = dca.grid_levels
        assert len(levels) == 2
        sma = dca.current_sma
        assert sma is not None
        assert all(g < sma for g in levels)

    def test_next_order_eta(self) -> None:
        dca = _make_dca(interval_hours=1)
        dca._last_order_time = time.time()
        assert dca.next_order_eta_sec > 0
        assert dca.next_order_eta_sec <= 3600

    def test_config_snapshot(self) -> None:
        dca = _make_dca(sigma_levels=[0.5, 1.0])
        snap = dca.config_snapshot
        assert snap["sigma_levels"] == [0.5, 1.0]
        assert "interval_hours" in snap
        assert "base_size_usd" in snap

    def test_cost_basis(self) -> None:
        dca = _make_dca()
        dca._total_cost = 500.0
        assert dca.cost_basis == 500.0


class TestFillKey:
    """Verify the fill dedup key function."""

    def test_fill_key_format(self) -> None:
        from main import _fill_key

        fill = {"oid": 12345, "time": 1700000000000, "px": "1800.5", "sz": "0.01"}
        key = _fill_key(fill)
        assert key == "12345:1700000000000:1800.5:0.01"

    def test_different_fills_different_keys(self) -> None:
        from main import _fill_key

        f1 = {"oid": 1, "time": 100, "px": "10", "sz": "1"}
        f2 = {"oid": 2, "time": 100, "px": "10", "sz": "1"}
        assert _fill_key(f1) != _fill_key(f2)
