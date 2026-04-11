"""Lightweight backtester for the Dynamic DCA strategy.

Simulates the grid-based accumulation/distribution logic on historical 1h
candle data.  Pure function -- no side effects, no API calls during
simulation -- so it is fully testable and can run inside a Telegram
command handler.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import polars as pl

from core.client import round_price, round_size


@dataclass
class BacktestResult:
    """Aggregated output of a backtest run for one coin."""

    coin: str
    days: float
    starting_capital: float
    ending_equity: float
    net_pnl: float
    return_pct: float
    total_fills: int
    avg_discount_pct: float
    max_drawdown_pct: float
    sharpe_ratio: float
    bh_return_pct: float
    alpha_pct: float
    fills: list[dict[str, float]] = field(default_factory=list)


@dataclass
class CombinedBacktestResult:
    """Multi-coin aggregate."""

    days: float
    starting_capital: float
    ending_equity: float
    net_pnl: float
    return_pct: float
    total_fills: int
    max_drawdown_pct: float
    sharpe_ratio: float
    bh_return_pct: float
    alpha_pct: float
    per_coin: list[BacktestResult] = field(default_factory=list)


def run_backtest(
    candles: list[dict[str, object]],
    coin: str,
    *,
    starting_capital: float = 1000.0,
    sma_period: int = 200,
    vol_lookback: int = 168,
    sigma_levels: list[float] | None = None,
    interval_hours: int = 1,
    base_size_usd: float = 10.0,
    min_spread_pct: float = 0.005,
    pause_sigma_threshold: float = 2.0,
    maker_fee: float = 0.0004,
    sz_decimals: int = 4,
) -> BacktestResult:
    """Run a DCA backtest on 1h candle data for a single coin.

    Each candle dict must have keys: c (close), l (low), h (high), t (time ms).
    """
    if sigma_levels is None:
        sigma_levels = [0.5, 1.0, 2.0]

    closes = [float(c.get("c", c.get("close", 0))) for c in candles]
    lows = [float(c.get("l", c.get("low", 0))) for c in candles]
    times = [float(c.get("t", c.get("time", 0))) for c in candles]

    if len(closes) < sma_period + 1:
        return BacktestResult(
            coin=coin, days=0, starting_capital=starting_capital,
            ending_equity=starting_capital, net_pnl=0, return_pct=0,
            total_fills=0, avg_discount_pct=0, max_drawdown_pct=0,
            sharpe_ratio=0, bh_return_pct=0, alpha_pct=0,
        )

    cash = starting_capital
    position = 0.0
    total_cost = 0.0
    fills: list[dict[str, float]] = []
    equity_curve: list[float] = []
    last_order_bar = -interval_hours
    resting_orders: list[tuple[float, float]] = []

    bh_shares = 0.0
    bh_invested = 0.0

    for i in range(len(closes)):
        price = closes[i]
        low = lows[i]

        filled_orders: list[tuple[float, float]] = []
        still_resting: list[tuple[float, float]] = []
        for (opx, osz) in resting_orders:
            if low <= opx:
                fee = opx * osz * maker_fee
                cost = opx * osz + fee
                if cost <= cash:
                    cash -= cost
                    position += osz
                    total_cost += opx * osz
                    discount = (price - opx) / price * 100 if price > 0 else 0
                    fills.append({
                        "bar": float(i), "price": opx, "size": osz,
                        "discount_pct": discount,
                    })
                    filled_orders.append((opx, osz))
                else:
                    still_resting.append((opx, osz))
            else:
                still_resting.append((opx, osz))
        resting_orders = still_resting

        equity = cash + position * price
        equity_curve.append(equity)

        if i < sma_period:
            continue

        window = closes[max(0, i - sma_period + 1):i + 1]
        sma = sum(window) / len(window)

        vol_window = closes[max(0, i - vol_lookback + 1):i + 1]
        if len(vol_window) >= 20:
            mean_v = sum(vol_window) / len(vol_window)
            variance = sum((p - mean_v) ** 2 for p in vol_window) / (len(vol_window) - 1)
            sigma = math.sqrt(variance)
        else:
            sigma = 0.0

        if sigma <= 0:
            continue

        sma_short_window = closes[max(0, i - 49):i + 1]
        sma_short = sum(sma_short_window) / len(sma_short_window) if sma_short_window else sma

        if price > sma_short + pause_sigma_threshold * sigma:
            resting_orders = []
            continue

        if price > sma + 3.0 * sigma and position > 0:
            sell_size = round_size(position * 0.10, sz_decimals)
            if sell_size > 0:
                sell_px = round_price(price * 0.999, is_buy=False)
                fee = sell_px * sell_size * maker_fee
                cash += sell_px * sell_size - fee
                position -= sell_size
                fills.append({
                    "bar": float(i), "price": sell_px, "size": -sell_size,
                    "discount_pct": 0.0,
                })
            continue

        if i - last_order_bar < interval_hours:
            continue

        min_sigma = price * min_spread_pct
        eff_sigma = max(sigma, min_sigma)

        resting_orders = []
        for level in sigma_levels:
            grid_px = sma - level * eff_sigma
            if grid_px <= 0 or grid_px > price:
                continue

            distance = (sma - grid_px) / eff_sigma if eff_sigma > 0 else 0
            size_usd = base_size_usd * math.log1p(distance)
            size_coins = size_usd / grid_px
            rounded_px = round_price(grid_px, is_buy=True)
            rounded_sz = round_size(size_coins, sz_decimals)
            if rounded_sz <= 0 or rounded_px <= 0:
                continue
            notional = rounded_sz * rounded_px
            if notional < 10.0:
                rounded_sz = round_size(10.5 / rounded_px, sz_decimals)
                if rounded_sz <= 0:
                    continue
            resting_orders.append((rounded_px, rounded_sz))

        if resting_orders:
            last_order_bar = i
            bh_spend = sum(px * sz for px, sz in resting_orders)
            if bh_spend <= cash + bh_spend:
                bh_shares += bh_spend / price if price > 0 else 0
                bh_invested += bh_spend

    final_price = closes[-1] if closes else 0
    ending_equity = cash + position * final_price
    net_pnl = ending_equity - starting_capital
    return_pct = (net_pnl / starting_capital * 100) if starting_capital > 0 else 0

    buy_fills = [f for f in fills if f["size"] > 0]
    avg_discount = (
        sum(f["discount_pct"] for f in buy_fills) / len(buy_fills)
        if buy_fills else 0.0
    )

    bh_value = bh_shares * final_price
    bh_pnl = bh_value - bh_invested
    bh_return = (bh_pnl / bh_invested * 100) if bh_invested > 0 else 0

    eq_series = pl.Series("equity", equity_curve)
    max_dd = 0.0
    if eq_series.len() >= 2:
        running_max = eq_series.cum_max()
        drawdowns = (running_max - eq_series) / running_max
        dd_max = drawdowns.max()
        max_dd = float(dd_max) * 100 if dd_max is not None else 0.0

    sharpe = 0.0
    if eq_series.len() >= 2:
        returns = eq_series.pct_change().drop_nulls()
        r_mean = returns.mean()
        r_std = returns.std()
        if r_std is not None and r_std > 0 and r_mean is not None:
            sharpe = float(r_mean / r_std * math.sqrt(8760))

    days = 0.0
    if times:
        days = (times[-1] - times[0]) / 86_400_000

    return BacktestResult(
        coin=coin,
        days=round(days, 1),
        starting_capital=starting_capital,
        ending_equity=round(ending_equity, 2),
        net_pnl=round(net_pnl, 2),
        return_pct=round(return_pct, 2),
        total_fills=len(fills),
        avg_discount_pct=round(avg_discount, 2),
        max_drawdown_pct=round(max_dd, 2),
        sharpe_ratio=round(sharpe, 2),
        bh_return_pct=round(bh_return, 2),
        alpha_pct=round(return_pct - bh_return, 2),
        fills=fills,
    )


def run_multi_coin_backtest(
    candles_by_coin: dict[str, list[dict[str, object]]],
    **kwargs: object,
) -> CombinedBacktestResult:
    """Run backtest for multiple coins and aggregate results."""
    starting_capital = float(kwargs.pop("starting_capital", 1000.0))  # type: ignore[arg-type]
    per_coin_capital = starting_capital / max(len(candles_by_coin), 1)

    results: list[BacktestResult] = []
    for coin, candles in candles_by_coin.items():
        r = run_backtest(candles, coin, starting_capital=per_coin_capital, **kwargs)  # type: ignore[arg-type]
        results.append(r)

    total_ending = sum(r.ending_equity for r in results)
    total_pnl = sum(r.net_pnl for r in results)
    total_fills = sum(r.total_fills for r in results)
    ret_pct = (total_pnl / starting_capital * 100) if starting_capital > 0 else 0

    bh_total = sum(r.bh_return_pct * (per_coin_capital / starting_capital) for r in results)

    max_dd = max((r.max_drawdown_pct for r in results), default=0)
    sharpe_avg = (
        sum(r.sharpe_ratio for r in results) / len(results)
        if results else 0
    )
    days = max((r.days for r in results), default=0)

    return CombinedBacktestResult(
        days=days,
        starting_capital=starting_capital,
        ending_equity=round(total_ending, 2),
        net_pnl=round(total_pnl, 2),
        return_pct=round(ret_pct, 2),
        total_fills=total_fills,
        max_drawdown_pct=round(max_dd, 2),
        sharpe_ratio=round(sharpe_avg, 2),
        bh_return_pct=round(bh_total, 2),
        alpha_pct=round(ret_pct - bh_total, 2),
        per_coin=results,
    )
