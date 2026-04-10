"""Tests for core.client -- order parsing, cloid generation."""
from __future__ import annotations

import pytest

from core.client import HyperliquidClient, OrderResult, generate_cloid
from tests.conftest import make_error_response, make_order_response


class TestGenerateCloid:
    def test_length_and_format(self) -> None:
        cloid = generate_cloid()
        assert len(cloid) == 34
        assert cloid.startswith("0x")
        int(cloid[2:], 16)  # hex part must be valid

    def test_uniqueness(self) -> None:
        cloids = {generate_cloid() for _ in range(1000)}
        assert len(cloids) == 1000


class TestParseOrderResult:
    def test_resting_order(self) -> None:
        raw = make_order_response(oid=99999, status_type="resting")
        result = HyperliquidClient._parse_order_result(raw, cloid="test123")

        assert result.success is True
        assert result.oid == 99999
        assert result.cloid == "test123"
        assert result.status == "resting"

    def test_filled_order(self) -> None:
        raw = make_order_response(oid=88888, status_type="filled")
        result = HyperliquidClient._parse_order_result(raw, cloid="fill456")

        assert result.success is True
        assert result.oid == 88888
        assert result.status == "filled"

    def test_error_response(self) -> None:
        raw = make_error_response("Insufficient margin")
        result = HyperliquidClient._parse_order_result(raw, cloid="err789")

        assert result.success is False
        assert "Insufficient margin" in result.status

    def test_non_ok_status(self) -> None:
        raw = {"status": "error", "message": "rate limited"}
        result = HyperliquidClient._parse_order_result(raw)

        assert result.success is False
        assert result.status == "error"

    def test_empty_statuses(self) -> None:
        raw = {
            "status": "ok",
            "response": {"type": "order", "data": {"statuses": []}},
        }
        result = HyperliquidClient._parse_order_result(raw)
        assert result.success is False
        assert result.status == "no_statuses"

    def test_missing_response_key(self) -> None:
        raw = {"status": "ok"}
        result = HyperliquidClient._parse_order_result(raw)
        assert result.success is False
