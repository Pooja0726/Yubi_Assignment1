"""Phase 2 tests: deterministic L2 OrderBook state, deltas, and invalidation."""

from __future__ import annotations

from decimal import Decimal

import pytest

from aegismm.market_data.orderbook import OrderBook
from aegismm.models import MarketEvent, MarketEventType, PriceLevel, Side, TradeTick


def _make_book_event(
    seq: int,
    ts: int,
    bids: list[tuple[str, str]],
    asks: list[tuple[str, str]],
    event_type: MarketEventType = MarketEventType.SNAPSHOT,
    symbol: str = "YUBI-PERP",
) -> MarketEvent:
    return MarketEvent(
        event_id=f"ev-{seq}",
        sequence_id=seq,
        symbol=symbol,
        event_type=event_type,
        event_timestamp_ms=ts,
        received_timestamp_ms=ts,
        bids=tuple(PriceLevel(price=Decimal(p), quantity=Decimal(q)) for p, q in bids),
        asks=tuple(PriceLevel(price=Decimal(p), quantity=Decimal(q)) for p, q in asks),
    )


def test_orderbook_snapshot_replacement_and_depth_truncation() -> None:
    book = OrderBook("YUBI-PERP", depth=2)
    assert not book.is_synced
    assert not book.is_two_sided
    with pytest.raises(ValueError, match="unsynced"):
        book.snapshot()

    ev1 = _make_book_event(
        seq=1,
        ts=1000,
        bids=[("99.98", "10"), ("99.97", "20"), ("99.96", "30")],
        asks=[("100.02", "15"), ("100.03", "25"), ("100.04", "35")],
    )
    book.apply_event(ev1)

    assert book.is_synced
    assert book.is_two_sided
    assert len(book.bids()) == 2
    assert len(book.asks()) == 2
    assert book.best_bid == Decimal("99.98")
    assert book.best_bid_qty == Decimal("10")
    assert book.best_ask == Decimal("100.02")
    assert book.best_ask_qty == Decimal("15")
    assert book.mid_price == Decimal("100.00")
    assert book.spread == Decimal("0.04")

    # Subsequent BOOK_UPDATE replaces previous levels completely
    ev2 = _make_book_event(
        seq=2,
        ts=1200,
        bids=[("100.00", "12")],
        asks=[("100.06", "18")],
        event_type=MarketEventType.BOOK_UPDATE,
    )
    book.apply_event(ev2)
    snap = book.snapshot()
    assert snap.sequence_id == 2
    assert snap.timestamp_ms == 1200
    assert len(snap.bids) == 1
    assert snap.best_bid == Decimal("100.00")
    assert snap.best_ask == Decimal("100.06")
    assert snap.mid_price == Decimal("100.03")


def test_orderbook_deltas_and_crossed_delta_invalidation() -> None:
    book = OrderBook("YUBI-PERP", depth=5)

    # Deltas before initial snapshot are ignored safely
    assert not book.apply_delta(Side.BUY, Decimal("99.95"), Decimal("10"), timestamp_ms=900)
    assert not book.is_synced

    book.apply_event(
        _make_book_event(
            seq=1,
            ts=1000,
            bids=[("99.95", "10"), ("99.90", "20")],
            asks=[("100.05", "12"), ("100.10", "25")],
        )
    )

    # Improve best bid via delta
    assert book.apply_delta(
        Side.BUY, Decimal("99.98"), Decimal("8"), timestamp_ms=1050, sequence_id=2
    )
    assert book.best_bid == Decimal("99.98")
    assert book.best_bid_qty == Decimal("8")

    # Delete best bid level via quantity=0 -> falls back to 99.95
    assert book.apply_delta(
        Side.BUY, Decimal("99.98"), Decimal("0"), timestamp_ms=1100, sequence_id=3
    )
    assert book.best_bid == Decimal("99.95")

    # Crossing delta invalidates book until next snapshot
    assert not book.apply_delta(
        Side.BUY, Decimal("100.05"), Decimal("5"), timestamp_ms=1150, sequence_id=4
    )
    assert not book.is_synced
    assert book.best_bid is None
    assert book.best_ask is None


def test_orderbook_rejects_wrong_symbol_and_non_book_events() -> None:
    book = OrderBook("YUBI-PERP", depth=3)

    wrong_sym = _make_book_event(
        seq=1,
        ts=1000,
        bids=[("99.95", "10")],
        asks=[("100.05", "10")],
        symbol="OTHER",
    )
    with pytest.raises(ValueError, match="symbol"):
        book.apply_event(wrong_sym)

    trade_ev = MarketEvent(
        event_id="t1",
        sequence_id=2,
        symbol="YUBI-PERP",
        event_type=MarketEventType.TRADE,
        event_timestamp_ms=1100,
        received_timestamp_ms=1100,
        trade=TradeTick(price=Decimal("100.05"), quantity=Decimal("2"), aggressor_side=Side.BUY),
    )
    with pytest.raises(ValueError, match="cannot apply event type"):
        book.apply_event(trade_ev)
