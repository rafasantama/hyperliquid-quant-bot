"""Real-time market data collection via the SDK WebSocket bridge."""
from __future__ import annotations

import asyncio
import queue
import time
from typing import Any

from hyperliquid.info import Info

from core.client import _fetch_sanitized_spot_meta
from core.config import Settings
from core.logger import get_logger
from data.store import ParquetStore

log = get_logger("collector")


class DataCollector:
    """Subscribes to Hyperliquid WS feeds and persists ticks to Parquet storage.

    The SDK manages WebSocket connections in its own background thread.
    We bridge data via a thread-safe queue into the async event loop.
    """

    def __init__(self, settings: Settings, store: ParquetStore) -> None:
        self._settings = settings
        self._store = store
        self._queue: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=50_000)
        self._info: Info | None = None
        self._running = False

    # ── SDK callbacks (called from SDK's WS thread) ──────────

    def _on_all_mids(self, msg: Any) -> None:
        try:
            self._queue.put_nowait(("all_mids", msg))
        except queue.Full:
            log.warning("queue_full", channel="all_mids")

    def _on_l2_book(self, msg: Any) -> None:
        try:
            self._queue.put_nowait(("l2_book", msg))
        except queue.Full:
            log.warning("queue_full", channel="l2_book")

    def _on_trades(self, msg: Any) -> None:
        try:
            self._queue.put_nowait(("trades", msg))
        except queue.Full:
            log.warning("queue_full", channel="trades")

    # ── Lifecycle ─────────────────────────────────────────────

    def _start_subscriptions(self) -> None:
        """Start SDK WebSocket and subscribe to channels (blocks in SDK thread)."""
        spot_meta = _fetch_sanitized_spot_meta(self._settings.api_url)
        self._info = Info(self._settings.api_url, skip_ws=False, spot_meta=spot_meta)
        self._info.subscribe({"type": "allMids"}, self._on_all_mids)

        for coin in self._settings.app.general.tracked_assets:
            self._info.subscribe(
                {"type": "l2Book", "coin": coin}, self._on_l2_book
            )
            self._info.subscribe(
                {"type": "trades", "coin": coin}, self._on_trades
            )

        log.info(
            "subscriptions_started",
            assets=self._settings.app.general.tracked_assets,
        )

    async def run(self) -> None:
        """Main collection loop: bridge SDK WS -> queue -> Parquet store."""
        self._running = True
        log.info("collector_starting")

        await asyncio.to_thread(self._start_subscriptions)
        log.info("collector_ws_connected")

        flush_interval = 30.0
        last_flush = time.monotonic()

        while self._running:
            try:
                channel, msg = await asyncio.to_thread(
                    self._queue.get, True, 1.0
                )
                self._process_message(channel, msg)
            except Exception:
                pass

            now = time.monotonic()
            if now - last_flush >= flush_interval:
                self._store.flush_all()
                last_flush = now
                sizes = self._store.buffer_sizes
                if sizes:
                    log.debug("buffer_status", **sizes)

    def stop(self) -> None:
        """Signal the collection loop to stop and flush remaining data."""
        self._running = False
        self._store.flush_all()
        log.info("collector_stopped")

    # ── Message processing ───────────────────────────────────

    def _process_message(self, channel: str, msg: Any) -> None:
        ts = time.time()

        if channel == "all_mids":
            mids = msg.get("mids", {}) if isinstance(msg, dict) else {}
            for coin, price_str in mids.items():
                self._store.append("mids", {
                    "timestamp": ts,
                    "coin": str(coin),
                    "mid_price": float(price_str),
                })

        elif channel == "l2_book":
            if not isinstance(msg, dict):
                return
            coin = msg.get("coin", "")
            levels = msg.get("levels", [[], []])
            bids = levels[0] if len(levels) > 0 else []
            asks = levels[1] if len(levels) > 1 else []

            for i, bid in enumerate(bids[:5]):
                self._store.append("l2_book", {
                    "timestamp": ts,
                    "coin": coin,
                    "side": "bid",
                    "level": i,
                    "price": float(bid.get("px", 0)),
                    "size": float(bid.get("sz", 0)),
                    "num_orders": int(bid.get("n", 0)),
                })
            for i, ask in enumerate(asks[:5]):
                self._store.append("l2_book", {
                    "timestamp": ts,
                    "coin": coin,
                    "side": "ask",
                    "level": i,
                    "price": float(ask.get("px", 0)),
                    "size": float(ask.get("sz", 0)),
                    "num_orders": int(ask.get("n", 0)),
                })

        elif channel == "trades":
            trade_list = msg if isinstance(msg, list) else [msg]
            for trade in trade_list:
                if not isinstance(trade, dict):
                    continue
                self._store.append("trades", {
                    "timestamp": ts,
                    "coin": trade.get("coin", ""),
                    "side": trade.get("side", ""),
                    "price": float(trade.get("px", 0)),
                    "size": float(trade.get("sz", 0)),
                    "trade_time": trade.get("time", 0),
                })
