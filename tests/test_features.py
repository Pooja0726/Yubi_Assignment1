"""Phase 2 tests: causal market microstructure features and Hypothesis properties."""

from __future__ import annotations

import math
from decimal import Decimal

import pytest
from hypothesis import given
from hypothesis import strategies as st

from aegismm.config import FeatureConfig
from aegismm.market_data.features import (
    FeatureEngine,
    bid_ask_spread,
    log_momentum,
    microprice,
    mid_price,
    ofi_contribution,
    order_book_imbalance,
    realized_volatility,
    trade_flow_imbalance,
)
from aegismm.market_data.orderbook import OrderBook
from aegismm.models import MarketEvent, MarketEventType, PriceLevel, Side, TradeTick


def test_mid_spread_microprice_and_obi_exact_values() -> None:
    assert mid_price(99.90, 100.10) == pytest.approx(100.00)
    assert bid_ask_spread(99.90, 100.10) == pytest.approx(0.20)

    # Heavy bid side tilts microprice toward ask
    assert order_book_imbalance(30.0, 10.0) == pytest.approx(0.5)
    assert microprice(99.90, 100.10, 30.0, 10.0) == pytest.approx(100.05)

    # Zero total quantity handled safely without ZeroDivisionError
    assert order_book_imbalance(0.0, 0.0) == 0.0
    assert microprice(99.90, 100.10, 0.0, 0.0) == pytest.approx(100.00)


@given(
    bid=st.floats(min_value=0.01, max_value=50_000.0, allow_nan=False, allow_infinity=False),
    spread=st.floats(min_value=0.0001, max_value=500.0, allow_nan=False, allow_infinity=False),
    bid_qty=st.floats(min_value=0.0, max_value=1e6, allow_nan=False, allow_infinity=False),
    ask_qty=st.floats(min_value=0.0, max_value=1e6, allow_nan=False, allow_infinity=False),
)
def test_microstructure_invariants_property(
    bid: float, spread: float, bid_qty: float, ask_qty: float
) -> None:
    ask = bid + spread
    m = mid_price(bid, ask)
    mp = microprice(bid, ask, bid_qty, ask_qty)
    obi = order_book_imbalance(bid_qty, ask_qty)
    obi_flipped = order_book_imbalance(ask_qty, bid_qty)

    assert bid <= m <= ask
    assert bid <= mp <= ask
    assert -1.0 <= obi <= 1.0
    assert obi == pytest.approx(-obi_flipped, abs=1e-12)


def test_realized_volatility_and_momentum() -> None:
    # Fewer than 3 prices -> default_volatility
    assert realized_volatility([0, 1000], [100.0, 101.0], 0.0005, 1e-6) == 0.0005

    # Constant prices -> floored at min_volatility
    assert realized_volatility([0, 1000, 2000, 3000], [100.0] * 4, 0.0005, 1e-6) == 1e-6

    # Known log returns: two 1-second steps of +1% and -1% in log space
    p0 = 100.0
    p1 = p0 * math.exp(0.01)
    p2 = p1 * math.exp(-0.01)
    vol = realized_volatility([0, 1000, 2000], [p0, p1, p2], 0.0005, 1e-6)
    expected = math.sqrt((0.01**2 + (-0.01) ** 2) / 2.0)
    assert vol == pytest.approx(expected, rel=1e-12)

    assert log_momentum([100.0, p1]) == pytest.approx(0.01, rel=1e-12)
    assert log_momentum([100.0]) == 0.0


def test_trade_flow_and_ofi_semantics() -> None:
    assert trade_flow_imbalance([]) == 0.0
    assert trade_flow_imbalance([(Side.BUY, 15.0), (Side.SELL, 5.0)]) == pytest.approx(0.5)

    # Bid size increases at unchanged price (+10), ask unchanged (0) -> e_n = +10
    e_up, d_up = ofi_contribution(99.98, 20.0, 100.02, 20.0, 99.98, 30.0, 100.02, 20.0)
    assert e_up == pytest.approx(10.0)
    assert abs(e_up) <= d_up

    # Ask price drops (more aggressive sellers) -> negative OFI contribution
    e_down, d_down = ofi_contribution(99.98, 20.0, 100.02, 20.0, 99.98, 20.0, 100.01, 25.0)
    assert e_down == pytest.approx(-25.0)
    assert abs(e_down) <= d_down


def test_feature_engine_end_to_end_and_resync_reset() -> None:
    cfg = FeatureConfig(momentum_window=3, volatility_window=4, trade_flow_window=4, ofi_window=4)
    engine = FeatureEngine(cfg, "YUBI-PERP")
    book = OrderBook("YUBI-PERP", depth=3)

    for idx, (bid_p, ask_p, b_qty, a_qty) in enumerate(
        [
            ("99.98", "100.02", "20", "20"),
            ("99.99", "100.03", "30", "15"),
            ("100.00", "100.04", "35", "10"),
        ],
        start=1,
    ):
        ev = MarketEvent(
            event_id=f"b-{idx}",
            sequence_id=idx,
            symbol="YUBI-PERP",
            event_type=MarketEventType.SNAPSHOT if idx == 1 else MarketEventType.BOOK_UPDATE,
            event_timestamp_ms=idx * 1000,
            received_timestamp_ms=idx * 1000,
            bids=(PriceLevel(price=Decimal(bid_p), quantity=Decimal(b_qty)),),
            asks=(PriceLevel(price=Decimal(ask_p), quantity=Decimal(a_qty)),),
        )
        book.apply_event(ev)
        engine.on_book(book, ev.event_timestamp_ms)

    engine.on_trade(
        TradeTick(price=Decimal("100.04"), quantity=Decimal("8"), aggressor_side=Side.BUY)
    )
    engine.on_trade(
        TradeTick(price=Decimal("100.00"), quantity=Decimal("2"), aggressor_side=Side.SELL)
    )

    feats = engine.compute(book, timestamp_ms=3000, data_age_ms=10, is_valid=True)
    assert feats is not None
    assert feats.mid_price == pytest.approx(100.02)
    assert feats.order_book_imbalance > 0.0
    assert feats.momentum > 0.0
    assert feats.trade_flow_imbalance == pytest.approx(0.6)
    assert feats.order_flow_imbalance > 0.0
    assert -1.0 <= feats.normalized_ofi <= 1.0

    # Resetting flow baseline clears accumulated OFI on reconnect
    engine.reset_flow_baseline()
    feats_after_reset = engine.compute(book, timestamp_ms=3100, data_age_ms=0, is_valid=True)
    assert feats_after_reset is not None
    assert feats_after_reset.order_flow_imbalance == 0.0
    assert feats_after_reset.normalized_ofi == 0.0
