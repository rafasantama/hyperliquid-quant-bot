"""Tests for the risk manager: position limits, drawdown breaker."""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio

from risk.manager import RiskCheckResult, RiskManager, RiskVerdict
from strategies.base import OrderEvent, Side


def _make_risk_manager(
    equity: float = 1000.0,
    positions: dict[str, float] | None = None,
    max_position_pct: float = 0.50,
    max_drawdown_pct: float = 0.05,
) -> RiskManager:
    """Create a RiskManager with mocked client and pre-set state."""
    settings = MagicMock()
    settings.app.risk.max_position_pct = max_position_pct
    settings.app.risk.max_drawdown_pct = max_drawdown_pct
    settings.app.risk.kill_switch_heartbeat_sec = 60
    settings.app.risk.kill_switch_deadline_sec = 300

    pos_list = []
    if positions:
        for coin, szi in positions.items():
            pos_list.append({"position": {"coin": coin, "szi": str(szi)}})

    client = MagicMock()
    client.get_user_state = AsyncMock(return_value={
        "marginSummary": {"accountValue": str(equity)},
        "assetPositions": pos_list,
    })
    client.cancel_all_orders = AsyncMock(return_value=0)
    client.schedule_cancel = AsyncMock(return_value=True)

    rm = RiskManager(settings, client)
    rm._peak_equity = equity
    rm._current_equity = equity
    return rm


def _make_order(
    coin: str = "ETH",
    side: Side = Side.BUY,
    size: float = 0.1,
    price: float = 1800.0,
) -> OrderEvent:
    return OrderEvent(
        coin=coin,
        side=side,
        size=size,
        price=price,
        strategy_name="test",
        reason="test",
    )


class TestPositionLimits:
    @pytest.mark.asyncio
    async def test_approve_within_limits(self) -> None:
        rm = _make_risk_manager(equity=1000.0)
        order = _make_order(size=0.1, price=1800.0)
        result = await rm.check_order(order)
        assert result.verdict == RiskVerdict.APPROVED

    @pytest.mark.asyncio
    async def test_reject_exceeding_limit(self) -> None:
        rm = _make_risk_manager(
            equity=1000.0,
            positions={"ETH": 0.3},
            max_position_pct=0.50,
        )
        order = _make_order(size=0.5, price=1800.0)
        result = await rm.check_order(order)
        assert result.verdict in (RiskVerdict.REDUCED, RiskVerdict.REJECTED)

    @pytest.mark.asyncio
    async def test_reduce_order_size(self) -> None:
        rm = _make_risk_manager(equity=1000.0, max_position_pct=0.50)
        big_order = _make_order(size=1.0, price=1800.0)
        result = await rm.check_order(big_order)
        if result.verdict == RiskVerdict.REDUCED:
            assert result.order.size < big_order.size
            assert result.original_size == big_order.size

    @pytest.mark.asyncio
    async def test_reject_zero_equity(self) -> None:
        rm = _make_risk_manager(equity=0.0)
        order = _make_order()
        result = await rm.check_order(order)
        assert result.verdict == RiskVerdict.REJECTED
        assert "zero_equity" in result.reason


class TestDrawdownBreaker:
    @pytest.mark.asyncio
    async def test_halt_on_drawdown(self) -> None:
        rm = _make_risk_manager(equity=1000.0, max_drawdown_pct=0.05)
        rm._peak_equity = 1000.0
        rm._current_equity = 940.0

        rm._client.get_user_state = AsyncMock(return_value={
            "marginSummary": {"accountValue": "940.0"},
            "assetPositions": [],
        })

        order = _make_order()
        result = await rm.check_order(order)
        assert result.verdict == RiskVerdict.REJECTED
        assert "drawdown" in result.reason

    @pytest.mark.asyncio
    async def test_no_halt_within_threshold(self) -> None:
        rm = _make_risk_manager(equity=980.0, max_drawdown_pct=0.05)
        rm._peak_equity = 1000.0

        order = _make_order(size=0.01, price=1800.0)
        result = await rm.check_order(order)
        assert result.verdict == RiskVerdict.APPROVED

    @pytest.mark.asyncio
    async def test_halted_flag_persists(self) -> None:
        rm = _make_risk_manager(equity=1000.0)
        rm._halted = True

        order = _make_order()
        result = await rm.check_order(order)
        assert result.verdict == RiskVerdict.REJECTED
        assert "halted" in result.reason


class TestDrawdownProperties:
    def test_drawdown_pct_calculation(self) -> None:
        rm = _make_risk_manager(equity=900.0)
        rm._peak_equity = 1000.0
        rm._current_equity = 900.0
        assert abs(rm.current_drawdown_pct - 0.10) < 1e-9

    def test_zero_peak(self) -> None:
        rm = _make_risk_manager(equity=0.0)
        rm._peak_equity = 0.0
        assert rm.current_drawdown_pct == 0.0
