"""Performance metrics computation using Polars."""
from __future__ import annotations

import math
from dataclasses import dataclass

import polars as pl

from core.logger import get_logger

log = get_logger("metrics")

ANNUALIZE_DAILY = math.sqrt(365)
ANNUALIZE_HOURLY = math.sqrt(8760)


@dataclass
class PerformanceMetrics:
    """Summary of strategy performance over a measured period."""

    total_pnl: float
    total_return_pct: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown_pct: float
    win_rate: float
    profit_factor: float
    total_trades: int
    avg_trade_pnl: float
    period_days: float


# ── Scalar metric helpers ─────────────────────────────────────


def compute_sharpe(
    returns: pl.Series,
    risk_free_rate: float = 0.0,
    annualize: float = ANNUALIZE_DAILY,
) -> float:
    """Annualized Sharpe ratio from a series of periodic returns."""
    if returns.len() < 2:
        return 0.0
    excess = returns - risk_free_rate
    mean = excess.mean()
    std = excess.std()
    if std is None or std == 0 or mean is None:
        return 0.0
    return float(mean / std * annualize)


def compute_sortino(
    returns: pl.Series,
    risk_free_rate: float = 0.0,
    annualize: float = ANNUALIZE_DAILY,
) -> float:
    """Annualized Sortino ratio (penalizes downside deviation only)."""
    if returns.len() < 2:
        return 0.0
    excess = returns - risk_free_rate
    mean = excess.mean()
    downside = returns.filter(returns < 0)
    if downside.len() == 0 or mean is None:
        return float("inf") if (mean is not None and mean > 0) else 0.0
    ds_std = downside.std()
    if ds_std is None or ds_std == 0:
        return float("inf") if mean > 0 else 0.0
    return float(mean / ds_std * annualize)


def compute_max_drawdown(equity_curve: pl.Series) -> float:
    """Maximum drawdown as a fraction (0.05 means 5%)."""
    if equity_curve.len() < 2:
        return 0.0
    running_max = equity_curve.cum_max()
    drawdowns = (running_max - equity_curve) / running_max
    max_dd = drawdowns.max()
    return float(max_dd) if max_dd is not None else 0.0


# ── Aggregate report ──────────────────────────────────────────


def compute_metrics(
    trades_df: pl.DataFrame,
    initial_equity: float,
) -> PerformanceMetrics:
    """Compute comprehensive performance metrics from a trades DataFrame.

    Expected columns: timestamp (float epoch), pnl (float).
    """
    if trades_df.is_empty() or "pnl" not in trades_df.columns:
        return PerformanceMetrics(
            total_pnl=0, total_return_pct=0, sharpe_ratio=0,
            sortino_ratio=0, max_drawdown_pct=0, win_rate=0,
            profit_factor=0, total_trades=0, avg_trade_pnl=0,
            period_days=0,
        )

    pnl = trades_df["pnl"]
    total_pnl = float(pnl.sum())
    n_trades = trades_df.height
    total_return_pct = (total_pnl / initial_equity * 100) if initial_equity > 0 else 0

    winners = trades_df.filter(pl.col("pnl") > 0)
    losers = trades_df.filter(pl.col("pnl") < 0)
    gross_profit = float(winners["pnl"].sum()) if not winners.is_empty() else 0.0
    gross_loss = abs(float(losers["pnl"].sum())) if not losers.is_empty() else 0.0
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else float("inf")
    win_rate = (winners.height / n_trades * 100) if n_trades > 0 else 0.0
    avg_pnl = total_pnl / n_trades if n_trades > 0 else 0.0

    cum_pnl = pnl.cum_sum()
    equity_curve = cum_pnl + initial_equity
    equity_with_start = pl.concat([
        pl.Series("pnl", [initial_equity]),
        equity_curve,
    ])
    returns = equity_with_start.pct_change().drop_nulls()

    sharpe = compute_sharpe(returns)
    sortino = compute_sortino(returns)
    max_dd = compute_max_drawdown(equity_with_start)

    period_days = 0.0
    if "timestamp" in trades_df.columns and trades_df.height >= 2:
        ts = trades_df["timestamp"]
        span = float(ts.max() - ts.min())  # type: ignore[operator]
        period_days = span / 86400.0

    return PerformanceMetrics(
        total_pnl=round(total_pnl, 4),
        total_return_pct=round(total_return_pct, 2),
        sharpe_ratio=round(sharpe, 4),
        sortino_ratio=round(sortino, 4),
        max_drawdown_pct=round(max_dd * 100, 2),
        win_rate=round(win_rate, 2),
        profit_factor=round(profit_factor, 4) if profit_factor != float("inf") else 9999.0,
        total_trades=n_trades,
        avg_trade_pnl=round(avg_pnl, 4),
        period_days=round(period_days, 1),
    )


def print_metrics_report(m: PerformanceMetrics) -> None:
    """Print a human-readable performance summary to stdout."""
    print("\n" + "=" * 50)
    print("  PERFORMANCE REPORT")
    print("=" * 50)
    print(f"  Period           : {m.period_days} days")
    print(f"  Total Trades     : {m.total_trades}")
    print(f"  Total PnL        : ${m.total_pnl:+.4f}")
    print(f"  Return           : {m.total_return_pct:+.2f}%")
    print(f"  Sharpe Ratio     : {m.sharpe_ratio:.4f}")
    print(f"  Sortino Ratio    : {m.sortino_ratio:.4f}")
    print(f"  Max Drawdown     : {m.max_drawdown_pct:.2f}%")
    print(f"  Win Rate         : {m.win_rate:.2f}%")
    print(f"  Profit Factor    : {m.profit_factor:.4f}")
    print(f"  Avg Trade PnL    : ${m.avg_trade_pnl:+.4f}")
    print("=" * 50 + "\n")
