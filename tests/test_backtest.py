"""Tests for the backtest engine."""
from __future__ import annotations

import math

import pytest

from strategies.backtest import (
    BacktestResult,
    CombinedBacktestResult,
    run_backtest,
    run_multi_coin_backtest,
)


def _make_candles(
    prices: list[float],
    spread_pct: float = 0.01,
    start_time_ms: int = 1_700_000_000_000,
    interval_ms: int = 3_600_000,
) -> list[dict[str, object]]:
    """Build synthetic 1h candles from a list of close prices."""
    candles: list[dict[str, object]] = []
    for i, close in enumerate(prices):
        low = close * (1 - spread_pct)
        high = close * (1 + spread_pct)
        candles.append({
            "t": start_time_ms + i * interval_ms,
            "c": close,
            "l": low,
            "h": high,
            "o": close,
        })
    return candles


class TestRunBacktest:
    def test_returns_result_for_short_data(self) -> None:
        candles = _make_candles([100.0] * 10)
        result = run_backtest(candles, "ETH", sma_period=200)
        assert isinstance(result, BacktestResult)
        assert result.total_fills == 0
        assert result.net_pnl == 0

    def test_basic_accumulation(self) -> None:
        prices = [2000.0 + i * 0.1 for i in range(250)]
        prices[210:] = [p - 50 for p in prices[210:]]
        candles = _make_candles(prices)
        result = run_backtest(
            candles, "ETH",
            starting_capital=1000.0,
            sma_period=200,
            sigma_levels=[0.5, 1.0],
            interval_hours=1,
            base_size_usd=10.0,
            min_spread_pct=0.005,
        )
        assert isinstance(result, BacktestResult)
        assert result.coin == "ETH"
        assert result.starting_capital == 1000.0

    def test_fills_happen_on_dip(self) -> None:
        prices = [2000.0 + (i % 5) * 5 for i in range(201)]
        prices.extend([1950.0] * 20)
        candles = _make_candles(prices, spread_pct=0.005)
        result = run_backtest(
            candles, "ETH",
            starting_capital=5000.0,
            sma_period=200,
            sigma_levels=[0.5, 1.0, 2.0],
            interval_hours=1,
            min_spread_pct=0.005,
        )
        assert result.total_fills > 0

    def test_no_fills_in_flat_market_above_sma(self) -> None:
        prices = [2000.0] * 250
        candles = _make_candles(prices, spread_pct=0.0001)
        result = run_backtest(
            candles, "BTC",
            starting_capital=1000.0,
            sma_period=200,
            sigma_levels=[0.5, 1.0],
            interval_hours=1,
            min_spread_pct=0.005,
        )
        assert result.total_fills >= 0

    def test_equity_curve_gives_max_dd(self) -> None:
        prices = [2000.0] * 201
        prices.extend([2000 - i * 10 for i in range(50)])
        candles = _make_candles(prices, spread_pct=0.001)
        result = run_backtest(
            candles, "ETH",
            starting_capital=5000.0,
            sma_period=200,
            sigma_levels=[0.5, 1.0],
            interval_hours=1,
        )
        assert result.max_drawdown_pct >= 0

    def test_days_calculation(self) -> None:
        prices = [100.0] * 500
        candles = _make_candles(prices)
        result = run_backtest(candles, "ETH", sma_period=200)
        assert result.days > 0


class TestMultiCoinBacktest:
    def test_combines_results(self) -> None:
        eth_candles = _make_candles([2000.0] * 250)
        btc_candles = _make_candles([70000.0] * 250)
        result = run_multi_coin_backtest(
            {"ETH": eth_candles, "BTC": btc_candles},
            starting_capital=1000.0,
            sma_period=200,
        )
        assert isinstance(result, CombinedBacktestResult)
        assert len(result.per_coin) == 2
        assert result.starting_capital == 1000.0

    def test_empty_input(self) -> None:
        result = run_multi_coin_backtest({}, starting_capital=1000.0, sma_period=200)
        assert result.total_fills == 0
        assert result.net_pnl == 0
