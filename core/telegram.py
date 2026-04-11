"""Telegram notification service with interactive commands and performance reports."""
from __future__ import annotations

import asyncio
import time
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

import requests as _requests

from core.config import Settings
from core.logger import get_logger

if TYPE_CHECKING:
    from core.client import HyperliquidClient
    from data.store import ParquetStore
    from strategies.dynamic_dca import DynamicDCA

log = get_logger("telegram")

_BASE_API = "https://api.telegram.org/bot{token}"


class TelegramNotifier:
    """Async Telegram bot with alerts, commands, and scheduled reports."""

    def __init__(self, settings: Settings) -> None:
        self._cfg = settings.telegram
        self._settings = settings
        self._base_url = _BASE_API.format(token=self._cfg.bot_token)
        self._chat_id = self._cfg.chat_id
        self._enabled = (
            self._cfg.enabled
            and bool(self._cfg.bot_token)
            and bool(self._cfg.chat_id)
        )
        self._bot_start_time = time.time()
        self._start_equity: float = 0.0
        self._last_update_id = 0
        self._last_fill_time: float = 0.0
        self._error_count_hour: int = 0
        self._error_hour_start: float = time.time()

        self._equity: float = 0.0
        self._peak_equity: float = 0.0
        self._open_orders_cache: list[dict[str, Any]] = []
        self._total_fills: int = 0
        self._positions: dict[str, float] = {}
        self._environment: str = settings.env.environment
        self._strategies: list[str] = []

        self._client: HyperliquidClient | None = None
        self._store: ParquetStore | None = None
        self._strats: list[DynamicDCA] = []

        self._status_task: asyncio.Task[None] | None = None
        self._cmd_task: asyncio.Task[None] | None = None
        self._daily_task: asyncio.Task[None] | None = None

    @property
    def enabled(self) -> bool:
        return self._enabled

    def set_context(
        self,
        client: HyperliquidClient,
        store: ParquetStore,
        strategies: list[DynamicDCA],
    ) -> None:
        """Inject runtime dependencies for live data queries."""
        self._client = client
        self._store = store
        self._strats = strategies

    # ── Core send / receive ────────────────────────────────────

    async def send(self, text: str, parse_mode: str = "HTML") -> bool:
        if not self._enabled:
            return False
        try:
            payload = {
                "chat_id": self._chat_id,
                "text": text,
                "parse_mode": parse_mode,
                "disable_web_page_preview": True,
            }
            resp = await asyncio.to_thread(
                _requests.post,
                f"{self._base_url}/sendMessage",
                json=payload,
                timeout=10,
            )
            if resp.status_code != 200:
                log.warning("telegram_send_failed", status=resp.status_code)
                return False
            return True
        except Exception:
            log.exception("telegram_send_error")
            return False

    async def _get_updates(self) -> list[dict[str, Any]]:
        try:
            params: dict[str, Any] = {
                "offset": self._last_update_id + 1,
                "timeout": 0,
                "allowed_updates": ["message"],
            }
            resp = await asyncio.to_thread(
                _requests.get,
                f"{self._base_url}/getUpdates",
                params=params,
                timeout=10,
            )
            if resp.status_code != 200:
                return []
            data = resp.json()
            return data.get("result", [])
        except Exception:
            log.exception("telegram_get_updates_error")
            return []

    # ── Event notifications ────────────────────────────────────

    async def notify_startup(
        self, equity: float, strategies: list[str], environment: str,
    ) -> None:
        self._equity = equity
        self._peak_equity = equity
        self._start_equity = equity
        self._environment = environment
        self._strategies = strategies
        self._bot_start_time = time.time()

        env_tag = "\U0001f9ea TESTNET" if environment == "testnet" else "\U0001f534 MAINNET"
        msg = (
            f"<b>{env_tag} -- Bot Started</b>\n\n"
            f"\U0001f4b0 Equity: <code>${equity:,.2f}</code>\n"
            f"\U0001f4ca Strategies: <code>{', '.join(strategies)}</code>\n"
            f"\U0001f552 Time: <code>{_utc_now()}</code>\n\n"
            f"/status /positions /orders /strategy /report /backtest /help"
        )
        await self.send(msg)

    async def notify_orders_placed(
        self, coin: str, count: int, price: float,
        orders_summary: list[dict[str, Any]],
    ) -> None:
        lines = [f"\U0001f4dd <b>Orders Placed: {coin}</b>\n"]
        lines.append(f"Market: <code>${price:,.2f}</code>\n")
        for o in orders_summary:
            dist_pct = abs(o["price"] - price) / price * 100
            lines.append(
                f"  \u2022 {o['side'].upper()} {o['size']} @ "
                f"<code>${o['price']:,.2f}</code> "
                f"({dist_pct:.1f}% away)"
            )
        await self.send("\n".join(lines))

    async def notify_fill(
        self, coin: str, side: str, size: float, price: float,
        position: float, avg_entry: float | None = None,
    ) -> None:
        self._last_fill_time = time.time()
        emoji = "\U0001f7e2" if side.lower() == "buy" else "\U0001f534"
        msg = (
            f"{emoji} <b>FILL: {side.upper()} {coin}</b>\n\n"
            f"Size: <code>{size}</code>\n"
            f"Price: <code>${price:,.2f}</code>\n"
            f"Value: <code>${size * price:,.2f}</code>\n"
            f"Position: <code>{position}</code>"
        )
        if avg_entry and avg_entry > 0:
            msg += f"\nAvg Entry: <code>${avg_entry:,.2f}</code>"
        await self.send(msg)

    async def notify_risk_event(self, event: str, details: dict[str, Any]) -> None:
        detail_lines = "\n".join(
            f"  {k}: <code>{v}</code>" for k, v in details.items()
        )
        msg = (
            f"\u26a0\ufe0f <b>RISK ALERT</b>\n\n"
            f"Event: <code>{event}</code>\n{detail_lines}"
        )
        await self.send(msg)

    async def notify_shutdown(self, reason: str = "manual") -> None:
        uptime = _format_duration(time.time() - self._bot_start_time)
        msg = (
            f"\U0001f6d1 <b>Bot Stopped</b>\n\n"
            f"Reason: <code>{reason}</code>\n"
            f"Uptime: <code>{uptime}</code>\n"
            f"Equity: <code>${self._equity:,.2f}</code>\n"
            f"Total fills: <code>{self._total_fills}</code>"
        )
        await self.send(msg)

    async def notify_error(self, error: str) -> None:
        now = time.time()
        if now - self._error_hour_start > 3600:
            self._error_count_hour = 0
            self._error_hour_start = now
        self._error_count_hour += 1
        msg = f"\u274c <b>Error</b>\n\n<code>{_escape_html(error[:500])}</code>"
        await self.send(msg)

    # ── State update from main loop ────────────────────────────

    def update_state(
        self,
        equity: float = 0.0,
        peak_equity: float = 0.0,
        open_orders: list[dict[str, Any]] | None = None,
        positions: dict[str, float] | None = None,
        total_fills: int = 0,
    ) -> None:
        if equity > 0:
            self._equity = equity
        if peak_equity > 0:
            self._peak_equity = peak_equity
        self._total_fills = total_fills
        if open_orders is not None:
            self._open_orders_cache = open_orders
        if positions is not None:
            self._positions = positions

    # ── Background tasks ───────────────────────────────────────

    async def start_all_loops(self) -> None:
        if not self._enabled:
            return
        await self._drain_old_updates()
        interval = self._cfg.status_interval_minutes
        if interval > 0:
            self._status_task = asyncio.create_task(
                self._periodic_loop(interval * 60, self._send_status_report)
            )
        self._cmd_task = asyncio.create_task(self._command_loop())
        self._daily_task = asyncio.create_task(self._daily_digest_loop())

    async def _drain_old_updates(self) -> None:
        """Skip all pending messages so we only process commands sent after startup."""
        try:
            resp = await asyncio.to_thread(
                _requests.get,
                f"{self._base_url}/getUpdates",
                params={"offset": -1, "timeout": 0},
                timeout=10,
            )
            if resp.status_code == 200:
                results = resp.json().get("result", [])
                if results:
                    self._last_update_id = results[-1]["update_id"]
                    log.info("drained_old_updates", skipped=len(results))
        except Exception:
            log.exception("drain_updates_error")

    async def stop_all_loops(self) -> None:
        for task in (self._status_task, self._cmd_task, self._daily_task):
            if task:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

    async def _periodic_loop(
        self, interval_sec: float, func: Any,
    ) -> None:
        while True:
            await asyncio.sleep(interval_sec)
            try:
                await func()
            except Exception:
                log.exception("periodic_loop_error")

    # ── Command listener ───────────────────────────────────────

    async def _command_loop(self) -> None:
        """Poll Telegram for incoming commands every 5 seconds."""
        processed: set[int] = set()
        while True:
            try:
                updates = await self._get_updates()
                for update in updates:
                    uid = update.get("update_id", 0)
                    self._last_update_id = max(self._last_update_id, uid)
                    if uid in processed:
                        continue
                    processed.add(uid)
                    if len(processed) > 500:
                        processed = set(sorted(processed)[-250:])

                    msg = update.get("message", {})
                    chat_id = str(msg.get("chat", {}).get("id", ""))
                    if chat_id != self._chat_id:
                        continue
                    text = msg.get("text", "").strip()
                    await self._handle_command(text)
            except Exception:
                log.exception("command_loop_error")
            await asyncio.sleep(5)

    async def _handle_command(self, text: str) -> None:
        parts = text.lower().split()
        cmd = parts[0] if parts else ""
        args = parts[1:]
        handlers: dict[str, Any] = {
            "/status": self._cmd_status,
            "/positions": self._cmd_positions,
            "/orders": self._cmd_orders,
            "/report": self._cmd_report,
            "/strategy": self._cmd_strategy,
            "/backtest": self._cmd_backtest,
            "/help": self._cmd_help,
            "/start": self._cmd_help,
        }
        handler = handlers.get(cmd)
        if handler:
            log.info("telegram_command", command=cmd)
            if cmd == "/backtest":
                await handler(args)
            else:
                await handler()

    # ── /help ──────────────────────────────────────────────────

    async def _cmd_help(self) -> None:
        msg = (
            "\U0001f916 <b>Bot Commands</b>\n\n"
            "/status     \u2014 Health heartbeat\n"
            "/positions  \u2014 What you're holding\n"
            "/orders     \u2014 Open order grid\n"
            "/strategy   \u2014 Live strategy intel\n"
            "/report     \u2014 Performance analytics\n"
            "/backtest   \u2014 Historical simulation\n"
            "/help       \u2014 This message"
        )
        await self.send(msg)

    # ── /status -- Quick health heartbeat ──────────────────────

    async def _cmd_status(self) -> None:
        uptime = _format_duration(time.time() - self._bot_start_time)
        drawdown = _calc_drawdown(self._peak_equity, self._equity)
        equity_change = self._equity - self._start_equity
        equity_change_pct = (
            (equity_change / self._start_equity * 100)
            if self._start_equity > 0 else 0
        )
        sign = "+" if equity_change >= 0 else ""

        halted = False
        running_count = sum(1 for s in self._strats if s.is_active)
        if running_count == 0 and self._strats:
            halted = True
        state_str = "\U0001f6d1 HALTED" if halted else "\U0001f7e2 RUNNING"

        last_fill_ago = ""
        if self._last_fill_time > 0:
            ago = time.time() - self._last_fill_time
            last_fill_ago = _format_duration(ago) + " ago"
        else:
            last_fill_ago = "none yet"

        now = time.time()
        if now - self._error_hour_start > 3600:
            self._error_count_hour = 0
            self._error_hour_start = now
        err_str = (
            f"\u26a0\ufe0f {self._error_count_hour}"
            if self._error_count_hour > 0
            else "\u2705 clean"
        )

        lines = [
            f"\U0001f3e5 <b>Bot Status</b>\n",
            f"State: <b>{state_str}</b>",
            f"Uptime: <code>{uptime}</code>",
            f"Env: <code>{self._environment}</code>\n",
            f"\U0001f4b0 Equity: <code>${self._equity:,.2f}</code>"
            f"  ({sign}${equity_change:,.2f} / {sign}{equity_change_pct:.2f}%)",
            f"\U0001f4c9 Drawdown: <code>{drawdown:.2f}%</code>",
            f"\U0001f4cb Orders: <code>{len(self._open_orders_cache)}</code>",
            f"\u2705 Fills: <code>{self._total_fills}</code>"
            f"  (last: {last_fill_ago})",
            f"Errors/hr: {err_str}",
        ]

        mids: dict[str, str] = {}
        if self._client:
            try:
                mids = await self._client.get_all_mids()
            except Exception:
                pass

        if mids:
            lines.append("")
            for coin in sorted(mids.keys()):
                if coin in ("USDC", "USDT"):
                    continue
                tracked = [s.coin for s in self._strats]
                if coin not in tracked:
                    continue
                mid = float(mids[coin])
                lines.append(f"  {coin}: <code>${mid:,.2f}</code>")

        await self.send("\n".join(lines))

    # ── /positions -- Detailed holdings ────────────────────────

    async def _cmd_positions(self) -> None:
        if not self._strats:
            await self.send("\U0001f4cb <b>No strategies active</b>")
            return

        mids: dict[str, str] = {}
        if self._client:
            try:
                mids = await self._client.get_all_mids()
            except Exception:
                pass

        lines = ["\U0001f4bc <b>Positions</b>\n"]
        total_cost = 0.0
        total_value = 0.0

        for strat in self._strats:
            pos = strat.position_size
            avg = strat.avg_entry_price
            cost = strat.cost_basis
            mid = float(mids.get(strat.coin, "0"))
            value = pos * mid if mid > 0 else 0.0
            pnl = value - cost
            pnl_pct = (pnl / cost * 100) if cost > 0 else 0.0
            total_cost += cost
            total_value += value

            if pos > 0:
                sign = "+" if pnl >= 0 else ""
                lines.append(f"<b>{strat.coin}</b>")
                lines.append(
                    f"  Size: <code>{pos:.6f}</code>"
                    f"  Avg: <code>${avg:,.2f}</code>"
                )
                lines.append(
                    f"  Market: <code>${mid:,.2f}</code>"
                    f"  Value: <code>${value:,.2f}</code>"
                )
                lines.append(
                    f"  Cost: <code>${cost:,.2f}</code>"
                    f"  uPnL: <code>{sign}${pnl:,.2f}</code>"
                    f" (<code>{sign}{pnl_pct:.1f}%</code>)"
                )
                if self._equity > 0:
                    weight = value / self._equity * 100
                    lines.append(f"  Weight: <code>{weight:.1f}%</code> of portfolio")
                lines.append("")
            else:
                lines.append(f"<b>{strat.coin}</b>: no position\n")

        if total_cost > 0:
            net_pnl = total_value - total_cost
            net_sign = "+" if net_pnl >= 0 else ""
            net_pct = net_pnl / total_cost * 100
            lines.append(
                f"<b>Total</b>: invested <code>${total_cost:,.2f}</code>"
                f" | value <code>${total_value:,.2f}</code>"
                f" | uPnL <code>{net_sign}${net_pnl:,.2f}</code>"
                f" (<code>{net_sign}{net_pct:.1f}%</code>)"
            )

        await self.send("\n".join(lines))

    # ── /orders -- Open order grid (unchanged) ─────────────────

    async def _cmd_orders(self) -> None:
        orders = self._open_orders_cache
        if not orders:
            await self.send("\U0001f4cb <b>No open orders</b>")
            return

        mids: dict[str, str] = {}
        if self._client:
            try:
                mids = await self._client.get_all_mids()
            except Exception:
                pass

        by_coin: dict[str, list[dict[str, Any]]] = {}
        for o in orders:
            coin = o.get("coin", "?")
            by_coin.setdefault(coin, []).append(o)

        lines = ["\U0001f4cb <b>Open Orders</b>\n"]
        for coin, coin_orders in sorted(by_coin.items()):
            mid = float(mids.get(coin, "0"))
            lines.append(f"\n<b>{coin}</b>" + (f"  (mid: ${mid:,.2f})" if mid else ""))
            for o in sorted(coin_orders, key=lambda x: float(x.get("limitPx", 0)), reverse=True):
                px = float(o.get("limitPx", 0))
                sz = o.get("sz", "?")
                side = o.get("side", "?")
                dist = abs(px - mid) / mid * 100 if mid > 0 else 0
                emoji = "\U0001f7e2" if side == "B" else "\U0001f534"
                lines.append(
                    f"  {emoji} {'BUY' if side == 'B' else 'SELL'} "
                    f"{sz} @ <code>${px:,.2f}</code> "
                    f"({dist:.1f}% away)"
                )

        await self.send("\n".join(lines))

    # ── /strategy -- Live strategy intel ───────────────────────

    async def _cmd_strategy(self) -> None:
        if not self._strats:
            await self.send("\U0001f916 <b>No strategies loaded</b>")
            return

        mids: dict[str, str] = {}
        if self._client:
            try:
                mids = await self._client.get_all_mids()
            except Exception:
                pass

        cfg = self._strats[0].config_snapshot
        lines = [
            "\U0001f9e0 <b>Strategy Intel</b>\n",
            f"<b>Config:</b>",
            f"  Sigma levels: <code>{cfg['sigma_levels']}</code>",
            f"  Interval: <code>{cfg['interval_hours']}h</code>",
            f"  Base size: <code>${cfg['base_size_usd']}</code>",
            f"  Min spread: <code>{float(str(cfg['min_spread_pct'])) * 100:.1f}%</code>",
            f"  SMA period: <code>{cfg['sma_period']}h</code>",
            f"  Vol lookback: <code>{cfg['vol_lookback']}h</code>\n",
        ]

        for strat in self._strats:
            mid = float(mids.get(strat.coin, "0"))
            sma = strat.current_sma
            raw_sig = strat.current_sigma
            eff_sig = strat.effective_sigma
            mode = strat.current_mode
            eta = strat.next_order_eta_sec
            grid = strat.grid_levels
            floored = strat.is_sigma_floored

            mode_emoji = {
                "accumulating": "\U0001f4e5",
                "distributing": "\U0001f4e4",
                "paused (euphoria)": "\u23f8",
                "warming up": "\u23f3",
                "initializing": "\u23f3",
            }.get(mode, "\u2753")

            lines.append(f"<b>{strat.coin}</b>  {mode_emoji} {mode.upper()}")

            if mid > 0 and sma is not None:
                dist_sma = (mid - sma) / sma * 100
                dist_sign = "+" if dist_sma >= 0 else ""
                lines.append(
                    f"  Price: <code>${mid:,.2f}</code>"
                    f"  SMA: <code>${sma:,.2f}</code>"
                    f"  ({dist_sign}{dist_sma:.1f}%)"
                )

            if raw_sig is not None and eff_sig is not None:
                lines.append(
                    f"  Sigma: <code>${raw_sig:,.2f}</code>"
                    + (f" \u2192 <code>${eff_sig:,.2f}</code> (floored)" if floored else "")
                )

            if grid:
                grid_str = " | ".join(f"${g:,.2f}" for g in grid)
                lines.append(f"  Grid: <code>{grid_str}</code>")

            eta_str = _format_duration(eta) if eta > 0 else "due now"
            lines.append(f"  Next cycle: <code>{eta_str}</code>")
            lines.append("")

        await self.send("\n".join(lines))

    # ── /report -- Deep performance analytics ──────────────────

    async def _cmd_report(self) -> None:
        from data.metrics import (
            PerformanceMetrics,
            compute_benchmark_buyhold,
            compute_metrics,
        )

        uptime = _format_duration(time.time() - self._bot_start_time)

        mids: dict[str, str] = {}
        if self._client:
            try:
                mids = await self._client.get_all_mids()
            except Exception:
                pass
        current_mids_float = {k: float(v) for k, v in mids.items()}

        m: PerformanceMetrics | None = None
        bm: dict[str, float] = {}
        fill_stats: dict[str, float] = {}
        fills_df = None
        if self._store:
            try:
                fills_df = self._store.read("fills")
                if fills_df is not None and not fills_df.is_empty() and "pnl" in fills_df.columns:
                    m = compute_metrics(fills_df, self._peak_equity)
                    bm = compute_benchmark_buyhold(fills_df, current_mids_float)
                    if "price" in fills_df.columns and "mid_price" in fills_df.columns:
                        buys = fills_df.filter(
                            (fills_df["side"] == "buy") & (fills_df["mid_price"] > 0)
                        )
                        if not buys.is_empty():
                            discounts = (
                                (buys["mid_price"] - buys["price"]) / buys["mid_price"] * 100
                            )
                            fill_stats["avg_discount_pct"] = round(float(discounts.mean()), 2)  # type: ignore[arg-type]
                            fill_stats["avg_fill_usd"] = round(
                                float((buys["price"] * buys["size"]).mean()), 2  # type: ignore[arg-type]
                            )
            except Exception:
                log.exception("report_metrics_error")

        lines = [
            f"\U0001f4c8 <b>Performance Report</b>\n",
            f"Uptime: <code>{uptime}</code>"
            f"  |  Env: <code>{self._environment}</code>\n",
        ]

        if m and m.total_trades > 0:
            lines.extend([
                f"<b>Trade Metrics ({m.period_days}d):</b>",
                f"  Trades: <code>{m.total_trades}</code>"
                f"  |  Win rate: <code>{m.win_rate:.1f}%</code>",
                f"  Net PnL: <code>${m.total_pnl:+,.2f}</code>"
                f"  |  Return: <code>{m.total_return_pct:+.2f}%</code>",
                f"  Sharpe: <code>{m.sharpe_ratio:.2f}</code>"
                f"  |  Sortino: <code>{m.sortino_ratio:.2f}</code>",
                f"  Max DD: <code>{m.max_drawdown_pct:.2f}%</code>"
                f"  |  PF: <code>{m.profit_factor:.2f}</code>",
                f"  Avg PnL/trade: <code>${m.avg_trade_pnl:+,.4f}</code>\n",
            ])
        else:
            lines.append(
                "<i>No closed trades yet -- only accumulation fills so far.</i>\n"
            )

        if fill_stats:
            lines.append("<b>Fill Quality:</b>")
            if "avg_discount_pct" in fill_stats:
                lines.append(
                    f"  Avg discount: <code>{fill_stats['avg_discount_pct']:.2f}%</code>"
                    f"  below market at fill"
                )
            if "avg_fill_usd" in fill_stats:
                lines.append(
                    f"  Avg fill size: <code>${fill_stats['avg_fill_usd']:,.2f}</code>"
                )
            lines.append("")

        if bm and bm.get("invested", 0) > 0:
            alpha = bm["alpha_pct"]
            verdict_emoji = "\U0001f3c6" if alpha >= 0 else "\U0001f614"
            verb = "outperformed" if alpha >= 0 else "underperformed"
            lines.extend([
                "<b>Benchmark (vs Buy &amp; Hold):</b>",
                f"  Invested: <code>${bm['invested']:,.2f}</code>",
                f"  DCA value: <code>${bm['dca_value']:,.2f}</code>"
                f"  ({bm['dca_return_pct']:+.2f}%)",
                f"  B&amp;H value: <code>${bm['bh_value']:,.2f}</code>"
                f"  ({bm['bh_return_pct']:+.2f}%)",
                f"  {verdict_emoji} DCA {verb} B&amp;H by"
                f" <code>{alpha:+.2f}%</code>",
            ])
        elif self._total_fills == 0:
            lines.append(
                "<i>No fills yet -- grid orders are resting below market.</i>"
            )

        await self.send("\n".join(lines))

    # ── /backtest -- Historical simulation ─────────────────────

    async def _cmd_backtest(self, args: list[str] | None = None) -> None:
        if not self._client:
            await self.send("\u26a0\ufe0f Client not available")
            return

        days = 90
        if args:
            try:
                days = max(7, min(365, int(args[0])))
            except (ValueError, IndexError):
                pass

        await self.send(
            f"\u23f3 Running {days}-day backtest... this may take a moment."
        )

        try:
            from strategies.backtest import run_multi_coin_backtest

            now_ms = int(time.time() * 1000)
            start_ms = now_ms - days * 86_400_000

            candles_by_coin: dict[str, list[dict[str, object]]] = {}
            for coin in [s.coin for s in self._strats]:
                raw = await self._client.get_candles(coin, "1h", start_ms, now_ms)
                candles_by_coin[coin] = raw

            cfg = self._settings.app.strategy.dynamic_dca
            fees = self._settings.app.fees

            result = run_multi_coin_backtest(
                candles_by_coin,
                starting_capital=self._start_equity or 1000.0,
                sma_period=cfg.sma_period,
                vol_lookback=cfg.vol_lookback_hours,
                sigma_levels=cfg.sigma_levels,
                interval_hours=cfg.interval_hours,
                base_size_usd=cfg.base_size_usd,
                min_spread_pct=cfg.min_spread_pct,
                pause_sigma_threshold=cfg.pause_sigma_threshold,
                maker_fee=fees.spot_maker,
            )

            alpha_emoji = "\U0001f3c6" if result.alpha_pct >= 0 else "\U0001f614"
            verb = "outperformed" if result.alpha_pct >= 0 else "underperformed"
            sign = "+" if result.net_pnl >= 0 else ""

            lines = [
                f"\U0001f4ca <b>Backtest: {result.days}d</b>\n",
                f"Capital: <code>${result.starting_capital:,.2f}</code>"
                f"  \u2192  <code>${result.ending_equity:,.2f}</code>",
                f"Net PnL: <code>{sign}${result.net_pnl:,.2f}</code>"
                f"  ({sign}{result.return_pct:.2f}%)",
                f"Fills: <code>{result.total_fills}</code>"
                f"  |  Max DD: <code>{result.max_drawdown_pct:.2f}%</code>"
                f"  |  Sharpe: <code>{result.sharpe_ratio:.2f}</code>\n",
                f"{alpha_emoji} DCA {verb} B&amp;H by"
                f" <code>{result.alpha_pct:+.2f}%</code>"
                f"  (B&amp;H: {result.bh_return_pct:+.2f}%)\n",
            ]

            for r in result.per_coin:
                coin_sign = "+" if r.net_pnl >= 0 else ""
                lines.append(
                    f"  <b>{r.coin}</b>:"
                    f" <code>{coin_sign}${r.net_pnl:,.2f}</code>"
                    f" ({coin_sign}{r.return_pct:.2f}%)"
                    f"  fills: {r.total_fills}"
                    f"  avg discount: {r.avg_discount_pct:.1f}%"
                )

            await self.send("\n".join(lines))

        except Exception:
            log.exception("backtest_error")
            await self.send("\u274c Backtest failed -- check logs.")

    # ── Periodic status ────────────────────────────────────────

    async def _send_status_report(self) -> None:
        await self._cmd_status()

    # ── Daily digest ───────────────────────────────────────────

    async def _daily_digest_loop(self) -> None:
        """Send a detailed report at midnight UTC each day."""
        while True:
            now = datetime.now(timezone.utc)
            tomorrow = now.replace(
                hour=0, minute=0, second=0, microsecond=0
            )
            if tomorrow <= now:
                tomorrow = tomorrow.replace(day=now.day + 1)
            wait_sec = (tomorrow - now).total_seconds()
            await asyncio.sleep(wait_sec)
            try:
                await self.send("\U0001f305 <b>Daily Digest</b>")
                await self._cmd_report()
            except Exception:
                log.exception("daily_digest_error")


# ── Helpers ────────────────────────────────────────────────────


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _format_duration(seconds: float) -> str:
    d, remainder = divmod(int(seconds), 86400)
    h, remainder = divmod(remainder, 3600)
    m, s = divmod(remainder, 60)
    if d > 0:
        return f"{d}d {h}h {m}m"
    if h > 0:
        return f"{h}h {m}m"
    return f"{m}m {s}s"


def _escape_html(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _calc_drawdown(peak: float, current: float) -> float:
    if peak <= 0:
        return 0.0
    return (peak - current) / peak * 100
