"""Thin async wrapper over the official Hyperliquid Python SDK."""
from __future__ import annotations

import asyncio
import math
import uuid
from dataclasses import dataclass, field
from typing import Any

import eth_account
import requests as _requests
from eth_account.signers.local import LocalAccount
from hyperliquid.exchange import Exchange
from hyperliquid.info import Info
from hyperliquid.utils.types import Cloid

from core.config import Settings
from core.logger import get_logger

log = get_logger("client")

MAX_SIG_FIGS = 5


def round_price(price: float, is_buy: bool = True) -> float:
    """Round price to Hyperliquid's max 5 significant figures.

    Buy orders round down (floor) to avoid overpaying;
    sell orders round up (ceil) to avoid selling too cheap.
    """
    if price <= 0:
        return 0.0
    int_digits = math.floor(math.log10(price)) + 1
    decimals = max(0, MAX_SIG_FIGS - int_digits)
    factor = 10 ** decimals
    if is_buy:
        return math.floor(price * factor) / factor
    return math.ceil(price * factor) / factor


def round_size(size: float, sz_decimals: int) -> float:
    """Round size down to the asset's allowed decimal places."""
    if size <= 0:
        return 0.0
    factor = 10 ** sz_decimals
    return math.floor(size * factor) / factor


def generate_cloid() -> str:
    """Generate a unique client order ID (0x-prefixed hex, 32 hex chars)."""
    return "0x" + uuid.uuid4().hex


def _to_sdk_cloid(cloid_str: str) -> Cloid:
    """Convert our string cloid to the SDK's Cloid type."""
    if not cloid_str.startswith("0x"):
        cloid_str = "0x" + cloid_str
    return Cloid.from_str(cloid_str)


def _fetch_sanitized_spot_meta(base_url: str, retries: int = 5) -> dict[str, Any]:
    """Fetch spot metadata and filter out entries with out-of-range token indices.

    The SDK crashes if the testnet spot universe references token indices that
    don't exist in the tokens list.  We pre-fetch, sanitize, and inject.
    Retries on transient DNS / connection errors.
    """
    import time as _time

    for attempt in range(retries):
        try:
            resp = _requests.post(
                f"{base_url}/info", json={"type": "spotMeta"}, timeout=15
            )
            resp.raise_for_status()
            spot_meta: dict[str, Any] = resp.json()

            tokens = spot_meta.get("tokens", [])
            num_tokens = len(tokens)
            clean_universe = [
                entry for entry in spot_meta.get("universe", [])
                if all(idx < num_tokens for idx in entry.get("tokens", []))
            ]
            spot_meta["universe"] = clean_universe
            return spot_meta
        except _requests.ConnectionError:
            if attempt < retries - 1:
                wait = 2 ** attempt
                log.warning("dns_retry", attempt=attempt + 1, wait_sec=wait)
                _time.sleep(wait)
            else:
                raise
    raise RuntimeError("unreachable")


@dataclass(frozen=True)
class OrderResult:
    """Parsed result of an order placement attempt."""

    success: bool
    oid: int | None = None
    cloid: str | None = None
    status: str = ""
    raw: dict[str, Any] = field(default_factory=dict)


class HyperliquidClient:
    """Async-safe client wrapping the Hyperliquid SDK for REST and Info APIs."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._wallet: LocalAccount = eth_account.Account.from_key(
            settings.env.secret_key.get_secret_value()
        )
        spot_meta = _fetch_sanitized_spot_meta(settings.api_url)
        self._info = Info(settings.api_url, skip_ws=True, spot_meta=spot_meta)
        self._exchange = Exchange(
            self._wallet,
            settings.api_url,
            account_address=settings.env.account_address,
            spot_meta=spot_meta,
        )
        log.info(
            "client_initialized",
            environment=settings.env.environment,
            address=settings.env.account_address,
        )

    _sz_decimals_cache: dict[str, int] = {}

    @property
    def info(self) -> Info:
        return self._info

    @property
    def exchange(self) -> Exchange:
        return self._exchange

    @property
    def address(self) -> str:
        return self._settings.env.account_address

    @property
    def settings(self) -> Settings:
        return self._settings

    # ── Info (read-only) methods ─────────────────────────────

    async def get_user_state(self) -> dict[str, Any]:
        return await asyncio.to_thread(self._info.user_state, self.address)

    async def get_spot_state(self) -> dict[str, Any]:
        return await asyncio.to_thread(self._info.spot_user_state, self.address)

    async def get_account_equity(self) -> float:
        """Get total account equity, handling unified accounts.

        Unified accounts keep USDC in spot but use it as perp collateral.
        Once perp orders exist, perp accountValue may report only margin/PnL
        while actual equity stays in spot USDC.  We take the max of both.
        """
        state = await self.get_user_state()
        perp_equity = float(state.get("marginSummary", {}).get("accountValue", 0))

        spot_state = await self.get_spot_state()
        spot_usdc = 0.0
        for bal in spot_state.get("balances", []):
            if bal.get("coin") == "USDC":
                spot_usdc = float(bal.get("total", 0))
                break

        return max(perp_equity, spot_usdc)

    async def get_all_mids(self) -> dict[str, str]:
        return await asyncio.to_thread(self._info.all_mids)

    async def get_l2_snapshot(self, coin: str) -> dict[str, Any]:
        return await asyncio.to_thread(self._info.l2_snapshot, coin)

    async def get_open_orders(self) -> list[dict[str, Any]]:
        return await asyncio.to_thread(self._info.open_orders, self.address)

    async def get_user_fills(self) -> list[dict[str, Any]]:
        return await asyncio.to_thread(self._info.user_fills, self.address)

    async def get_funding_history(
        self, coin: str, start_time: int, end_time: int | None = None
    ) -> list[dict[str, Any]]:
        if end_time is not None:
            return await asyncio.to_thread(
                self._info.funding_history, coin, start_time, end_time
            )
        return await asyncio.to_thread(
            self._info.funding_history, coin, start_time
        )

    async def get_candles(
        self, coin: str, interval: str, start_time: int, end_time: int
    ) -> list[dict[str, Any]]:
        return await asyncio.to_thread(
            self._info.candles_snapshot, coin, interval, start_time, end_time
        )

    async def get_sz_decimals(self, coin: str) -> int:
        """Get the size decimal precision for an asset, cached after first call."""
        if coin in self._sz_decimals_cache:
            return self._sz_decimals_cache[coin]
        meta = await asyncio.to_thread(self._info.meta)
        for asset in meta.get("universe", []):
            self._sz_decimals_cache[asset["name"]] = asset.get("szDecimals", 0)
        return self._sz_decimals_cache.get(coin, 0)

    # ── Exchange (write) methods ─────────────────────────────

    async def place_limit_order(
        self,
        coin: str,
        is_buy: bool,
        size: float,
        price: float,
        *,
        tif: str = "Gtc",
        reduce_only: bool = False,
        cloid: str | None = None,
    ) -> OrderResult:
        if cloid is None:
            cloid = generate_cloid()

        log.info(
            "placing_limit_order",
            coin=coin,
            side="buy" if is_buy else "sell",
            size=size,
            price=price,
            tif=tif,
            cloid=cloid,
        )
        order_type: dict[str, Any] = {"limit": {"tif": tif}}
        sdk_cloid = _to_sdk_cloid(cloid)
        raw = await asyncio.to_thread(
            self._exchange.order,
            coin,
            is_buy,
            size,
            price,
            order_type,
            reduce_only,
            sdk_cloid,
        )
        return self._parse_order_result(raw, cloid)

    async def place_market_order(
        self,
        coin: str,
        is_buy: bool,
        size: float,
        *,
        slippage: float = 0.05,
        cloid: str | None = None,
    ) -> OrderResult:
        if cloid is None:
            cloid = generate_cloid()

        log.info(
            "placing_market_order",
            coin=coin,
            side="buy" if is_buy else "sell",
            size=size,
            cloid=cloid,
        )
        sdk_cloid = _to_sdk_cloid(cloid)
        raw = await asyncio.to_thread(
            self._exchange.market_open,
            coin,
            is_buy,
            size,
            None,
            slippage,
            sdk_cloid,
        )
        return self._parse_order_result(raw, cloid)

    async def cancel_order(self, coin: str, oid: int) -> bool:
        log.info("cancelling_order", coin=coin, oid=oid)
        result: dict[str, Any] = await asyncio.to_thread(
            self._exchange.cancel, coin, oid
        )
        success = result.get("status") == "ok"
        log.info("cancel_result", coin=coin, oid=oid, success=success)
        return success

    async def cancel_by_cloid(self, coin: str, cloid: str) -> bool:
        log.info("cancelling_by_cloid", coin=coin, cloid=cloid)
        sdk_cloid = _to_sdk_cloid(cloid)
        result: dict[str, Any] = await asyncio.to_thread(
            self._exchange.cancel_by_cloid, coin, sdk_cloid
        )
        success = result.get("status") == "ok"
        log.info("cancel_by_cloid_result", coin=coin, cloid=cloid, success=success)
        return success

    async def cancel_all_orders(self) -> int:
        """Cancel every open order. Returns count of successfully cancelled."""
        orders = await self.get_open_orders()
        if not orders:
            return 0
        cancelled = 0
        for order in orders:
            coin = order.get("coin", "")
            oid = order.get("oid")
            if coin and oid is not None:
                try:
                    if await self.cancel_order(coin, oid):
                        cancelled += 1
                except Exception:
                    log.exception("cancel_single_failed", coin=coin, oid=oid)
        log.info("cancelled_all_orders", cancelled=cancelled, total=len(orders))
        return cancelled

    async def cancel_orders_for_coin(self, target_coin: str) -> int:
        """Cancel all open orders for a specific coin. Returns count cancelled."""
        orders = await self.get_open_orders()
        cancelled = 0
        for order in orders:
            coin = order.get("coin", "")
            oid = order.get("oid")
            if coin == target_coin and oid is not None:
                try:
                    if await self.cancel_order(coin, oid):
                        cancelled += 1
                except Exception:
                    log.exception("cancel_coin_failed", coin=coin, oid=oid)
        if cancelled:
            log.info("cancelled_coin_orders", coin=target_coin, count=cancelled)
        return cancelled

    async def schedule_cancel(self, deadline_ms: int) -> bool:
        """Dead man's switch -- cancel all orders at deadline if not refreshed."""
        log.debug("schedule_cancel", deadline_ms=deadline_ms)
        try:
            result: dict[str, Any] = await asyncio.to_thread(
                self._exchange.schedule_cancel, deadline_ms
            )
            success = result.get("status") == "ok"
            log.debug("schedule_cancel_result", success=success)
            return success
        except AttributeError:
            log.warning("schedule_cancel_not_in_sdk")
            return False
        except Exception:
            log.exception("schedule_cancel_error")
            return False

    # ── Internal helpers ─────────────────────────────────────

    @staticmethod
    def _parse_order_result(
        raw: dict[str, Any], cloid: str | None = None
    ) -> OrderResult:
        status = raw.get("status", "unknown")
        if status != "ok":
            log.error("order_failed", status=status, raw=raw)
            return OrderResult(
                success=False, cloid=cloid, status=str(status), raw=raw
            )

        statuses: list[dict[str, Any]] = (
            raw.get("response", {}).get("data", {}).get("statuses", [])
        )
        if not statuses:
            return OrderResult(
                success=False, cloid=cloid, status="no_statuses", raw=raw
            )

        first = statuses[0]
        if "resting" in first:
            oid = first["resting"]["oid"]
            log.info("order_resting", oid=oid, cloid=cloid)
            return OrderResult(
                success=True, oid=oid, cloid=cloid, status="resting", raw=raw
            )
        if "filled" in first:
            oid = first["filled"]["oid"]
            log.info("order_filled", oid=oid, cloid=cloid)
            return OrderResult(
                success=True, oid=oid, cloid=cloid, status="filled", raw=raw
            )

        error = first.get("error", str(first))
        log.error("order_error", error=error, cloid=cloid)
        return OrderResult(
            success=False, cloid=cloid, status=str(error), raw=raw
        )
