"""Hyperliquid Trading Bot -- Entry Point.

Commands:
    test     Milestone 1: Place & cancel a test order on testnet
    collect  Milestone 2: Start real-time WebSocket data collection
    run      Milestone 3+: Run DCA strategy with risk management
    metrics  Milestone 6: Compute and display performance metrics
"""
from __future__ import annotations

import argparse
import asyncio
import time
from pathlib import Path
from typing import Any

from core.client import HyperliquidClient
from core.config import Settings
from core.logger import get_logger, setup_logging


# ── Commands ──────────────────────────────────────────────────


async def cmd_test(settings: Settings) -> None:
    """Milestone 1: Verify API connectivity by placing and cancelling an order."""
    log = get_logger("test")
    client = HyperliquidClient(settings)

    log.info("querying_account_state")
    equity = await client.get_account_equity()
    log.info("account_state", equity=equity)

    mids = await client.get_all_mids()
    eth_mid = float(mids.get("ETH", "0"))
    if eth_mid <= 0:
        log.error("cannot_get_eth_price", mids=mids)
        return
    log.info("current_eth_mid", price=eth_mid)

    test_price = round(eth_mid * 0.80, 1)
    log.info(
        "placing_test_order",
        coin="ETH", side="buy", size=0.01, price=test_price,
    )

    result = await client.place_limit_order("ETH", True, 0.01, test_price)

    if result.success and result.oid is not None:
        log.info("order_placed", oid=result.oid, cloid=result.cloid, status=result.status)

        open_orders = await client.get_open_orders()
        log.info("open_orders_count", count=len(open_orders))

        log.info("waiting_3s_before_cancel")
        await asyncio.sleep(3)

        cancelled = await client.cancel_order("ETH", result.oid)
        log.info("order_cancelled", success=cancelled)

        remaining = await client.get_open_orders()
        log.info("remaining_orders", count=len(remaining))
    else:
        log.error("order_failed", status=result.status, raw=result.raw)

    log.info("connectivity_test_complete")


async def cmd_collect(settings: Settings) -> None:
    """Milestone 2: Continuous WebSocket data collection to Parquet."""
    log = get_logger("collect")
    from data.collector import DataCollector
    from data.store import ParquetStore

    store = ParquetStore(Path("data/parquet"))
    collector = DataCollector(settings, store)

    collect_task = asyncio.create_task(collector.run())
    log.info("data_collection_started", assets=settings.app.general.tracked_assets)

    try:
        await collect_task
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        collector.stop()
        log.info("data_collection_stopped")


async def cmd_run(settings: Settings) -> None:
    """Milestone 3+: Run the DCA strategy with full risk management."""
    log = get_logger("bot")
    from core.telegram import TelegramNotifier
    from data.store import ParquetStore
    from risk.manager import RiskManager, RiskVerdict
    from strategies.base import FillEvent, Side, TickData
    from strategies.dynamic_dca import DynamicDCA

    client = HyperliquidClient(settings)
    risk_mgr = RiskManager(settings, client)
    store = ParquetStore(Path("data/parquet"))
    tg = TelegramNotifier(settings)

    strategies: list[DynamicDCA] = []
    for coin in settings.app.general.tracked_assets:
        if settings.app.strategy.dynamic_dca.enabled:
            strategies.append(DynamicDCA(settings, client, coin))

    cancelled = await client.cancel_all_orders()
    if cancelled:
        log.info("startup_cleanup", cancelled=cancelled)

    await risk_mgr.start()
    for strat in strategies:
        await strat.initialize()

    tg.set_context(client, store, strategies)

    strat_names = [s.name for s in strategies]
    log.info(
        "bot_started",
        environment=settings.env.environment,
        strategies=strat_names,
    )

    await tg.notify_startup(
        equity=risk_mgr.current_equity,
        strategies=strat_names,
        environment=settings.env.environment,
    )
    await tg.start_all_loops()

    seen_fill_keys: set[str] = set()
    try:
        initial_fills = await client.get_user_fills()
        for f in initial_fills:
            seen_fill_keys.add(_fill_key(f))
        log.info("fill_tracker_seeded", existing=len(seen_fill_keys))

        for strat in strategies:
            await strat.bootstrap_position(initial_fills)
    except Exception:
        log.exception("fill_seed_error")

    tick_interval = 10.0
    total_fills = 0

    try:
        while True:
            try:
                mids = await client.get_all_mids()

                for coin in settings.app.general.tracked_assets:
                    mid_str = mids.get(coin, "0")
                    mid = float(mid_str)
                    if mid <= 0:
                        continue

                    l2 = await client.get_l2_snapshot(coin)
                    levels = l2.get("levels", [[], []])
                    bids = levels[0] if levels else []
                    asks = levels[1] if len(levels) > 1 else []

                    tick = TickData(
                        timestamp=time.time(),
                        coin=coin,
                        mid_price=mid,
                        bid_price=float(bids[0]["px"]) if bids else mid,
                        ask_price=float(asks[0]["px"]) if asks else mid,
                        bid_size=float(bids[0]["sz"]) if bids else 0.0,
                        ask_size=float(asks[0]["sz"]) if asks else 0.0,
                    )

                    for strat in strategies:
                        if not strat.is_active:
                            continue
                        orders = await strat.on_tick(tick)

                        if orders:
                            await client.cancel_orders_for_coin(coin)

                        placed_orders: list[dict[str, object]] = []
                        for order in orders:
                            check = await risk_mgr.check_order(order)
                            if check.verdict == RiskVerdict.REJECTED:
                                log.warning(
                                    "order_rejected",
                                    reason=check.reason,
                                    cloid=order.cloid,
                                    strategy=strat.name,
                                )
                                if check.reason in ("max_drawdown_exceeded", "trading_halted"):
                                    await tg.notify_risk_event(
                                        check.reason,
                                        {"coin": order.coin, "equity": risk_mgr.current_equity},
                                    )
                                continue

                            approved = check.order
                            result = await client.place_limit_order(
                                approved.coin,
                                approved.side == Side.BUY,
                                approved.size,
                                approved.price,
                                tif=approved.tif,
                                cloid=approved.cloid,
                            )
                            log.info(
                                "order_submitted",
                                success=result.success,
                                oid=result.oid,
                                cloid=result.cloid,
                                strategy=strat.name,
                            )
                            if result.success:
                                placed_orders.append({
                                    "side": "buy" if approved.side == Side.BUY else "sell",
                                    "size": approved.size,
                                    "price": approved.price,
                                })

                        if placed_orders:
                            await tg.notify_orders_placed(
                                coin=coin, count=len(placed_orders),
                                price=mid, orders_summary=placed_orders,
                            )

                total_fills = await _poll_fills(
                    client, strategies, store, tg, mids,
                    seen_fill_keys, total_fills, log,
                )

                open_orders = await client.get_open_orders()
                tg.update_state(
                    equity=risk_mgr.current_equity,
                    peak_equity=risk_mgr._peak_equity,
                    open_orders=open_orders,
                    positions=dict(risk_mgr._positions),
                    total_fills=total_fills,
                )

            except Exception:
                log.exception("tick_loop_error")
                await tg.notify_error("Tick loop error -- check logs")

            await asyncio.sleep(tick_interval)

    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        log.info("shutting_down")
        store.flush_all()
        await tg.notify_shutdown("manual")
        await tg.stop_all_loops()
        for strat in strategies:
            strat.stop()
        await risk_mgr.stop()
        log.info("bot_stopped")


def _fill_key(f: dict[str, Any]) -> str:
    """Unique key for deduplicating exchange fills."""
    return f"{f.get('oid')}:{f.get('time')}:{f.get('px')}:{f.get('sz')}"


async def _poll_fills(
    client: HyperliquidClient,
    strategies: list[Any],
    store: Any,
    tg: Any,
    mids: dict[str, str],
    seen: set[str],
    total_fills: int,
    log: Any,
) -> int:
    """Poll exchange for new fills, dispatch to strategies, persist & notify."""
    from strategies.base import FillEvent, Side

    try:
        recent = await client.get_user_fills()
        for f in recent:
            key = _fill_key(f)
            if key in seen:
                continue
            seen.add(key)

            coin = f.get("coin", "")
            side_raw = f.get("side", "")
            side_str = "buy" if side_raw == "B" else "sell"
            fill_px = float(f.get("px", 0))
            fill_sz = float(f.get("sz", 0))

            fill_event = FillEvent(
                timestamp=float(f.get("time", 0)) / 1000,
                coin=coin,
                side=Side.BUY if side_raw == "B" else Side.SELL,
                price=fill_px,
                size=fill_sz,
                fee=float(f.get("fee", 0)),
                oid=int(f.get("oid", 0)),
                cloid=f.get("cloid", ""),
            )

            matched = None
            for strat in strategies:
                if strat.coin == coin:
                    await strat.on_fill(fill_event)
                    matched = strat
                    break

            total_fills += 1
            mid = float(mids.get(coin, "0"))
            _record_fill(
                store, coin, side_str, fill_sz, fill_px, mid,
                matched.name if matched else "unknown",
                matched.avg_entry_price if matched else 0.0,
                matched.position_size if matched else 0.0,
            )
            await tg.notify_fill(
                coin=coin, side=side_str, size=fill_sz, price=fill_px,
                position=matched.position_size if matched else 0.0,
                avg_entry=matched.avg_entry_price if matched else None,
            )
            log.info(
                "fill_detected", coin=coin, side=side_str,
                size=fill_sz, price=fill_px,
            )
    except Exception:
        log.exception("fill_polling_error")
    return total_fills


def _record_fill(
    store: Any,
    coin: str,
    side: str,
    size: float,
    price: float,
    mid_price: float,
    strategy_name: str,
    avg_entry: float,
    position_after: float,
) -> None:
    """Persist a fill record to Parquet for long-term performance tracking."""
    pnl = 0.0
    if side == "sell" and avg_entry > 0:
        pnl = (price - avg_entry) * size
    store.append("fills", {
        "timestamp": time.time(),
        "coin": coin,
        "side": side,
        "size": size,
        "price": price,
        "mid_price": mid_price,
        "notional": size * price,
        "pnl": pnl,
        "strategy": strategy_name,
        "avg_entry": avg_entry,
        "position_after": position_after,
    })


async def cmd_metrics(settings: Settings) -> None:
    """Milestone 6: Compute performance metrics from stored trade data."""
    log = get_logger("metrics_cmd")
    from data.metrics import compute_metrics, print_metrics_report
    from data.store import ParquetStore

    store = ParquetStore(Path("data/parquet"))
    trades_df = store.read("fills")

    if trades_df.is_empty():
        log.info("no_trade_data_found")
        print("No trade data found in data/parquet/fills/. Run the bot first.")
        return

    client = HyperliquidClient(settings)
    state = await client.get_user_state()
    equity = float(state.get("marginSummary", {}).get("accountValue", "1000"))

    m = compute_metrics(trades_df, equity)
    print_metrics_report(m)
    log.info("metrics_computed", **m.__dict__)


# ── Entry point ───────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Hyperliquid Trading Bot",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "command",
        choices=["test", "collect", "run", "metrics"],
        help="Command to execute",
    )
    parser.add_argument(
        "--config", type=Path, default=None,
        help="Path to settings.toml (default: config/settings.toml)",
    )
    args = parser.parse_args()

    settings = Settings(args.config)
    log_path = setup_logging(
        settings.app.general.log_level,
        log_dir=Path(settings.app.general.log_runs_dir),
        write_run_file=True,
    )
    log = get_logger("main")
    log.info(
        "starting",
        command=args.command,
        environment=settings.env.environment,
        run_log_file=str(log_path) if log_path else None,
    )

    commands = {
        "test": cmd_test,
        "collect": cmd_collect,
        "run": cmd_run,
        "metrics": cmd_metrics,
    }

    try:
        asyncio.run(commands[args.command](settings))
    except KeyboardInterrupt:
        log.info("interrupted_by_user")


if __name__ == "__main__":
    main()
