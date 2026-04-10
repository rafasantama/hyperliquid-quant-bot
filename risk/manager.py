"""Risk management: position limits, drawdown breaker, dead man's switch.

The RiskManager intercepts every OrderEvent before execution. It has
non-overridable authority to reject or reduce orders.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from enum import Enum, auto
from typing import Any

from core.client import HyperliquidClient
from core.config import Settings
from core.logger import get_logger
from strategies.base import OrderEvent

log = get_logger("risk")


class RiskVerdict(Enum):
    APPROVED = auto()
    REDUCED = auto()
    REJECTED = auto()


@dataclass
class RiskCheckResult:
    """Outcome of a risk check on an OrderEvent."""

    verdict: RiskVerdict
    order: OrderEvent
    reason: str = ""
    original_size: float = 0.0


class RiskManager:
    """Non-overridable safety layer for all order execution.

    Responsibilities:
    - Enforce per-asset and portfolio-level position limits
    - Trip a drawdown circuit breaker when equity drops too far from peak
    - Maintain a dead man's switch via Hyperliquid's scheduleCancel
    """

    def __init__(self, settings: Settings, client: HyperliquidClient) -> None:
        self._settings = settings
        self._client = client
        self._cfg = settings.app.risk

        self._peak_equity: float = 0.0
        self._current_equity: float = 0.0
        self._positions: dict[str, float] = {}
        self._halted: bool = False
        self._kill_switch_task: asyncio.Task[None] | None = None
        self._running: bool = False

    # ── Lifecycle ─────────────────────────────────────────────

    async def start(self) -> None:
        """Start background tasks (kill switch heartbeat, state refresh)."""
        self._running = True
        await self._refresh_account_state()
        self._kill_switch_task = asyncio.create_task(self._kill_switch_loop())
        log.info(
            "risk_manager_started",
            equity=self._current_equity,
            max_drawdown_pct=self._cfg.max_drawdown_pct * 100,
            max_position_pct=self._cfg.max_position_pct * 100,
        )

    async def stop(self) -> None:
        """Cancel background tasks and cancel all open orders."""
        self._running = False
        if self._kill_switch_task:
            self._kill_switch_task.cancel()
            try:
                await self._kill_switch_task
            except asyncio.CancelledError:
                pass
        await self._client.cancel_all_orders()
        log.info("risk_manager_stopped")

    # ── Order validation ──────────────────────────────────────

    async def check_order(self, order: OrderEvent) -> RiskCheckResult:
        """Validate an order against all risk constraints."""
        if self._halted:
            return RiskCheckResult(
                verdict=RiskVerdict.REJECTED,
                order=order,
                reason="trading_halted",
            )

        await self._refresh_account_state()

        if self._check_drawdown_breach():
            await self._trigger_halt("max_drawdown_exceeded")
            return RiskCheckResult(
                verdict=RiskVerdict.REJECTED,
                order=order,
                reason="max_drawdown_exceeded",
            )

        position_result = self._check_position_limit(order)
        if position_result is not None:
            return position_result

        return RiskCheckResult(verdict=RiskVerdict.APPROVED, order=order)

    # ── Internal checks ───────────────────────────────────────

    async def _refresh_account_state(self) -> None:
        try:
            self._current_equity = await self._client.get_account_equity()

            if self._current_equity > self._peak_equity:
                self._peak_equity = self._current_equity

            state = await self._client.get_user_state()
            self._positions.clear()
            for pos in state.get("assetPositions", []):
                position: dict[str, Any] = pos.get("position", {})
                coin = position.get("coin", "")
                szi = float(position.get("szi", 0))
                if coin and szi != 0:
                    self._positions[coin] = szi

            spot_state = await self._client.get_spot_state()
            for bal in spot_state.get("balances", []):
                coin = bal.get("coin", "")
                total = float(bal.get("total", 0))
                if coin and coin != "USDC" and total > 0:
                    self._positions[coin] = self._positions.get(coin, 0.0) + total

        except Exception:
            log.exception("refresh_account_state_failed")

    def _check_drawdown_breach(self) -> bool:
        if self._peak_equity <= 0:
            return False
        drawdown = (self._peak_equity - self._current_equity) / self._peak_equity
        if drawdown >= self._cfg.max_drawdown_pct:
            log.critical(
                "drawdown_breach_detected",
                equity=self._current_equity,
                peak=self._peak_equity,
                drawdown_pct=round(drawdown * 100, 2),
                limit_pct=round(self._cfg.max_drawdown_pct * 100, 2),
            )
            return True
        return False

    def _check_position_limit(self, order: OrderEvent) -> RiskCheckResult | None:
        if self._current_equity <= 0:
            return RiskCheckResult(
                verdict=RiskVerdict.REJECTED,
                order=order,
                reason="zero_equity",
            )

        current_notional = abs(self._positions.get(order.coin, 0.0)) * order.price
        order_notional = order.size * order.price
        max_notional = self._current_equity * self._cfg.max_position_pct
        projected = current_notional + order_notional

        if projected <= max_notional:
            return None

        allowed_notional = max(0.0, max_notional - current_notional)
        if allowed_notional <= 0:
            log.warning(
                "order_rejected_position_limit",
                coin=order.coin,
                requested_notional=round(order_notional, 2),
                current_notional=round(current_notional, 2),
                limit_notional=round(max_notional, 2),
                cloid=order.cloid,
            )
            return RiskCheckResult(
                verdict=RiskVerdict.REJECTED,
                order=order,
                reason="position_limit_exceeded",
            )

        reduced_size = round(allowed_notional / order.price, 6)
        log.warning(
            "order_size_reduced",
            coin=order.coin,
            original_size=order.size,
            reduced_size=reduced_size,
            cloid=order.cloid,
        )
        reduced_order = OrderEvent(
            coin=order.coin,
            side=order.side,
            size=reduced_size,
            price=order.price,
            order_type=order.order_type,
            tif=order.tif,
            reduce_only=order.reduce_only,
            cloid=order.cloid,
            strategy_name=order.strategy_name,
            reason=order.reason,
        )
        return RiskCheckResult(
            verdict=RiskVerdict.REDUCED,
            order=reduced_order,
            reason="position_limit_reduced",
            original_size=order.size,
        )

    # ── Halt / kill switch ────────────────────────────────────

    async def _trigger_halt(self, reason: str) -> None:
        self._halted = True
        log.critical("trading_halted", reason=reason)
        cancelled = await self._client.cancel_all_orders()
        log.critical("halt_all_orders_cancelled", count=cancelled)

    async def _kill_switch_loop(self) -> None:
        """Continuously push the dead man's switch deadline forward.

        If the bot crashes and stops refreshing, the Hyperliquid L1 will
        automatically cancel all open orders at the scheduled time.
        """
        heartbeat_sec = self._cfg.kill_switch_heartbeat_sec
        deadline_sec = self._cfg.kill_switch_deadline_sec

        while self._running:
            try:
                deadline_ms = int((time.time() + deadline_sec) * 1000)
                await self._client.schedule_cancel(deadline_ms)
            except Exception:
                log.exception("kill_switch_heartbeat_failed")
            await asyncio.sleep(heartbeat_sec)

    # ── Public state ──────────────────────────────────────────

    @property
    def is_halted(self) -> bool:
        return self._halted

    @property
    def current_equity(self) -> float:
        return self._current_equity

    @property
    def current_drawdown_pct(self) -> float:
        if self._peak_equity <= 0:
            return 0.0
        return (self._peak_equity - self._current_equity) / self._peak_equity
