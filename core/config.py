"""Configuration management via Pydantic Settings (.env) and TOML."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib  # type: ignore[no-redef]

TESTNET_API_URL = "https://api.hyperliquid-testnet.xyz"
MAINNET_API_URL = "https://api.hyperliquid.xyz"
TESTNET_WS_URL = "wss://api.hyperliquid-testnet.xyz/ws"
MAINNET_WS_URL = "wss://api.hyperliquid.xyz/ws"


class EnvSettings(BaseSettings):
    """Secrets and environment loaded from .env file."""

    model_config = SettingsConfigDict(
        env_prefix="HL_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    secret_key: SecretStr
    account_address: str
    environment: Literal["testnet", "mainnet"] = "testnet"

    @field_validator("account_address")
    @classmethod
    def validate_address(cls, v: str) -> str:
        if not v.startswith("0x") or len(v) != 42:
            raise ValueError("Invalid Ethereum address: must be 0x-prefixed, 42 chars")
        return v.lower()


class TelegramSettings(BaseSettings):
    """Telegram notification settings loaded from .env."""

    model_config = SettingsConfigDict(
        env_prefix="TELEGRAM_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    enabled: bool = False
    bot_token: str = ""
    chat_id: str = ""
    status_interval_minutes: int = 60


class FeeConfig(BaseModel):
    """Hyperliquid Tier 0 base fee rates (as decimals, e.g. 0.00040 = 0.040%)."""

    spot_maker: float = 0.00040
    spot_taker: float = 0.00070
    perp_maker: float = 0.00015
    perp_taker: float = 0.00045


class RiskConfig(BaseModel):
    """Risk management parameters."""

    max_position_pct: float = 0.50
    max_drawdown_pct: float = 0.05
    kill_switch_heartbeat_sec: int = 60
    kill_switch_deadline_sec: int = 300


class DCAStrategyConfig(BaseModel):
    """Dynamic DCA strategy parameters."""

    enabled: bool = True
    base_size_usd: float = 10.0
    interval_hours: int = 4
    sma_period: int = 200
    sma_short_period: int = 50
    sigma_levels: list[float] = [1.0, 2.0, 3.0]
    pause_sigma_threshold: float = 2.0
    vol_lookback_hours: int = 168
    min_spread_pct: float = 0.005


class StrategyConfig(BaseModel):
    """Container for all strategy configurations."""

    dynamic_dca: DCAStrategyConfig = DCAStrategyConfig()


class GeneralConfig(BaseModel):
    """General application settings from TOML."""

    log_level: str = "INFO"
    log_runs_dir: str = "logs/runs"
    tracked_assets: list[str] = ["ETH", "BTC"]


class AppConfig(BaseModel):
    """Full application configuration loaded from TOML file."""

    general: GeneralConfig = GeneralConfig()
    strategy: StrategyConfig = StrategyConfig()
    risk: RiskConfig = RiskConfig()
    fees: FeeConfig = FeeConfig()


def load_toml_config(path: Path | None = None) -> AppConfig:
    """Load and validate TOML configuration file."""
    if path is None:
        path = Path("config/settings.toml")
    if not path.exists():
        return AppConfig()
    with open(path, "rb") as f:
        raw: dict[str, Any] = tomllib.load(f)
    return AppConfig.model_validate(raw)


class Settings:
    """Combined settings from .env secrets and TOML application config."""

    def __init__(self, config_path: Path | None = None) -> None:
        self.env = EnvSettings()
        self.telegram = TelegramSettings()
        self.app = load_toml_config(config_path)

    @property
    def api_url(self) -> str:
        return TESTNET_API_URL if self.is_testnet else MAINNET_API_URL

    @property
    def ws_url(self) -> str:
        return TESTNET_WS_URL if self.is_testnet else MAINNET_WS_URL

    @property
    def is_testnet(self) -> bool:
        return self.env.environment == "testnet"
