"""Tests for performance metrics and benchmark computation."""
from __future__ import annotations

import polars as pl
import pytest

from data.metrics import compute_benchmark_buyhold, compute_metrics


class TestComputeBenchmarkBuyhold:
    def test_basic_benchmark(self) -> None:
        fills = pl.DataFrame({
            "coin": ["ETH", "ETH"],
            "side": ["buy", "buy"],
            "price": [2000.0, 1900.0],
            "size": [0.5, 0.5],
            "mid_price": [2010.0, 1910.0],
        })
        mids = {"ETH": 2100.0}
        bm = compute_benchmark_buyhold(fills, mids)
        assert bm["invested"] > 0
        assert bm["dca_value"] > 0
        assert bm["bh_value"] > 0
        assert "alpha_pct" in bm

    def test_empty_fills(self) -> None:
        fills = pl.DataFrame({"coin": [], "side": [], "price": [], "size": []})
        bm = compute_benchmark_buyhold(fills, {})
        assert bm["invested"] == 0

    def test_no_buys(self) -> None:
        fills = pl.DataFrame({
            "coin": ["ETH"],
            "side": ["sell"],
            "price": [2000.0],
            "size": [0.5],
        })
        bm = compute_benchmark_buyhold(fills, {"ETH": 2100.0})
        assert bm["invested"] == 0

    def test_multi_coin(self) -> None:
        fills = pl.DataFrame({
            "coin": ["ETH", "BTC"],
            "side": ["buy", "buy"],
            "price": [2000.0, 70000.0],
            "size": [0.5, 0.01],
            "mid_price": [2010.0, 70100.0],
        })
        mids = {"ETH": 2200.0, "BTC": 72000.0}
        bm = compute_benchmark_buyhold(fills, mids)
        assert bm["invested"] > 0
        assert bm["dca_value"] > bm["invested"]
