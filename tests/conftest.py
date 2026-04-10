"""Shared test fixtures for the Hyperliquid trading bot test suite."""
from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from core.config import (
    AppConfig,
    DCAStrategyConfig,
    EnvSettings,
    FeeConfig,
    GeneralConfig,
    RiskConfig,
    Settings,
    StrategyConfig,
)


@pytest.fixture
def mock_env() -> EnvSettings:
    """Fake environment settings (never touches a real .env file)."""
    with patch.object(EnvSettings, "__init__", lambda self, **kw: None):
        env = EnvSettings.__new__(EnvSettings)
    env.secret_key = MagicMock()
    env.secret_key.get_secret_value.return_value = "0x" + "ab" * 32
    env.account_address = "0x" + "cd" * 20
    env.environment = "testnet"
    return env


@pytest.fixture
def mock_app_config() -> AppConfig:
    """Default application config for tests."""
    return AppConfig(
        general=GeneralConfig(log_level="DEBUG", tracked_assets=["ETH"]),
        strategy=StrategyConfig(
            dynamic_dca=DCAStrategyConfig(
                enabled=True,
                base_size_usd=10.0,
                interval_hours=4,
                sma_period=200,
                sma_short_period=50,
                sigma_levels=[1.0, 2.0, 3.0],
                pause_sigma_threshold=2.0,
                vol_lookback_hours=168,
                min_spread_pct=0.005,
            )
        ),
        risk=RiskConfig(
            max_position_pct=0.50,
            max_drawdown_pct=0.05,
            kill_switch_heartbeat_sec=60,
            kill_switch_deadline_sec=300,
        ),
        fees=FeeConfig(),
    )


@pytest.fixture
def mock_settings(mock_env: EnvSettings, mock_app_config: AppConfig) -> Settings:
    """Fully mocked Settings that doesn't read any files."""
    settings = MagicMock(spec=Settings)
    settings.env = mock_env
    settings.app = mock_app_config
    settings.api_url = "https://api.hyperliquid-testnet.xyz"
    settings.ws_url = "wss://api.hyperliquid-testnet.xyz/ws"
    settings.is_testnet = True
    return settings


@pytest.fixture
def mock_client(mock_settings: Settings) -> MagicMock:
    """Mocked HyperliquidClient with async method stubs."""
    client = MagicMock()
    client.address = mock_settings.env.account_address
    client.settings = mock_settings

    client.get_user_state = AsyncMock(return_value={
        "marginSummary": {"accountValue": "1000.00"},
        "assetPositions": [],
    })
    client.get_all_mids = AsyncMock(return_value={"ETH": "1800.00", "BTC": "43000.00"})
    client.get_l2_snapshot = AsyncMock(return_value={
        "coin": "ETH",
        "levels": [
            [{"px": "1799.50", "sz": "10.0", "n": 5}],
            [{"px": "1800.50", "sz": "8.0", "n": 3}],
        ],
    })
    client.get_open_orders = AsyncMock(return_value=[])
    client.get_user_fills = AsyncMock(return_value=[])
    client.get_candles = AsyncMock(return_value=[])
    client.get_funding_history = AsyncMock(return_value=[])

    client.place_limit_order = AsyncMock(return_value=MagicMock(
        success=True, oid=12345, cloid="abc123", status="resting", raw={},
    ))
    client.place_market_order = AsyncMock(return_value=MagicMock(
        success=True, oid=12346, cloid="def456", status="filled", raw={},
    ))
    client.cancel_order = AsyncMock(return_value=True)
    client.cancel_by_cloid = AsyncMock(return_value=True)
    client.cancel_all_orders = AsyncMock(return_value=0)
    client.cancel_orders_for_coin = AsyncMock(return_value=0)
    client.schedule_cancel = AsyncMock(return_value=True)

    return client


def make_order_response(
    oid: int = 12345,
    status_type: str = "resting",
) -> dict[str, Any]:
    """Build a realistic SDK order response dict for testing."""
    return {
        "status": "ok",
        "response": {
            "type": "order",
            "data": {
                "statuses": [{status_type: {"oid": oid}}]
            },
        },
    }


def make_error_response(error_msg: str = "Insufficient margin") -> dict[str, Any]:
    """Build a realistic SDK error response dict."""
    return {
        "status": "ok",
        "response": {
            "type": "order",
            "data": {
                "statuses": [{"error": error_msg}]
            },
        },
    }
