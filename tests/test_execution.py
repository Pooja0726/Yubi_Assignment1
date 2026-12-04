"""Phase 5 tests: price-time matching, partial fills, cancels, duplicates, and reconnects."""

from __future__ import annotations

from decimal import Decimal

import pytest

from aegismm.config import ExchangeConfig, RiskConfig, StrategyConfig
from aegismm.execution.exchange import SimulatedExchange
from aegismm.execution.matching_engine import validate_status_transition
from aegismm.execution.order_manager import OrderManager
from aegismm.models import (
    ExecutionReport,
    FillEvent,
    MarketEvent,
    MarketEventType,
    OrderRequest,
    OrderStatus,
    PriceLevel,
    Side,
    TradeTick,
)
from aegismm.risk.inventory import InventoryTracker
from aegismm.risk.risk_manager import RiskManager


def _make_stack() -> tuple[SimulatedExchange, InventoryTracker, RiskManager, OrderManager]:
    ex_cfg = ExchangeConfig(symbol="YUBI-PERP", tick_size=Decimal("0.01"), lot_size=Decimal("1"))
    r_cfg = RiskConfig(
        max_long_inventory=Decimal("50"),
        max_short_inventory=Decimal("50"),
        max_order_qty=Decimal("20"),
        max_outstanding_order_qty=Decimal("40"),
    )
    exchange = SimulatedExchange(ex_cfg)
    inventory = InventoryTracker("YUBI-PERP")
    risk = RiskManager(r_cfg, ex_cfg)
    om = OrderManager(exchange, inventory, risk, ex_cfg, StrategyConfig())
    return exchange, inventory, risk, om


def _trade_event(
    event_id: str, seq: int, ts: int, side: Side, price: str, qty: str
) -> MarketEvent:
    return MarketEvent(
        event_id=event_id,
        sequence_id=seq,
        symbol="YUBI-PERP",
        event_type=MarketEventType.TRADE,
        event_timestamp_ms=ts,
        received_timestamp_ms=ts,
        bids=(PriceLevel(price=Decimal("99.95"), quantity=Decimal("20")),),
        asks=(PriceLevel(price=Decimal("100.05"), quantity=Decimal("20")),),
        trade=TradeTick(price=Decimal(price), quantity=Decimal(qty), aggressor_side=side),
    )


def test_price_time_priority_and_safe_order_modification() -> None:
    exchange, _, _, om = _make_stack()

    # Submit three resting BUY orders: b1 @ 99.95, b2 @ 99.98 (better price), b3 @ 99.95 (later)
    r1 = om.submit_order(Side.BUY, Decimal("99.95"), Decimal("5"), timestamp_ms=100)[0]
    r2 = om.submit_order(Side.BUY, Decimal("99.98"), Decimal("4"), timestamp_ms=110)[0]
    r3 = om.submit_order(Side.BUY, Decimal("99.95"), Decimal("5"), timestamp_ms=120)[0]

    # Reduce b1 quantity from 5 -> 3 at SAME price (must preserve FIFO ahead of b3!)
    mod_rpts = exchange.modify_order(r1.order_id, Decimal("99.95"), Decimal("3"), timestamp_ms=130)
    om.process_execution_reports(mod_rpts)

    # Aggressive SELL trade of 6 @ 99.95 -> fills b2 (4 @ 99.98) first, then 2 of b1 (3 @ 99.95)
    fill_rpts = exchange.on_market_event(
        _trade_event("t1", seq=1, ts=200, side=Side.SELL, price="99.95", qty="6")
    )
    om.process_execution_reports(fill_rpts)

    b1 = om.get_order(r1.order_id)
    b2 = om.get_order(r2.order_id)
    b3 = om.get_order(r3.order_id)
    assert b1 is not None and b2 is not None and b3 is not None

    assert b2.status == OrderStatus.FILLED
    assert b2.filled_quantity == Decimal("4")
    assert b1.status == OrderStatus.PARTIALLY_FILLED
    assert b1.filled_quantity == Decimal("2")
    assert b1.remaining_quantity == Decimal("1")
    assert b3.status == OrderStatus.OPEN
    assert b3.filled_quantity == Decimal("0")

    # Increasing b1 total quantity from 3 -> 6 loses FIFO priority behind b3!
    mod_lose = exchange.modify_order(r1.order_id, Decimal("99.95"), Decimal("6"), timestamp_ms=210)
    om.process_execution_reports(mod_lose)

    # Next aggressive SELL of 5 @ 99.95 fills b3 completely before touching b1's remaining 4
    fill_rpts_2 = exchange.on_market_event(
        _trade_event("t2", seq=2, ts=250, side=Side.SELL, price="99.95", qty="5")
    )
    om.process_execution_reports(fill_rpts_2)
    b3_after = om.get_order(r3.order_id)
    b1_after = om.get_order(r1.order_id)
    assert b3_after is not None and b3_after.status == OrderStatus.FILLED
    assert b1_after is not None and b1_after.filled_quantity == Decimal("2")


def test_partial_fills_cancellation_and_post_cancel_fill_protection() -> None:
    exchange, inventory, _, om = _make_stack()

    rpt = om.submit_order(Side.BUY, Decimal("99.98"), Decimal("10"), timestamp_ms=100)[0]
    oid = rpt.order_id
    assert inventory.state().outstanding_buy_qty == Decimal("10")

    # Partial fill of 4 units
    rpts_part = exchange.on_market_event(
        _trade_event("t-part", seq=1, ts=200, side=Side.SELL, price="99.98", qty="4")
    )
    om.process_execution_reports(rpts_part)

    ord_part = om.get_order(oid)
    assert ord_part is not None
    assert ord_part.status == OrderStatus.PARTIALLY_FILLED
    assert ord_part.remaining_quantity == Decimal("6")
    assert inventory.inventory == Decimal("4")
    assert inventory.state().outstanding_buy_qty == Decimal("6")

    # Cancel remaining 6 units
    assert om.cancel_order(oid, timestamp_ms=250, reason="user_cancel")
    ord_canc = om.get_order(oid)
    assert ord_canc is not None
    assert ord_canc.status == OrderStatus.CANCELLED
    assert inventory.state().outstanding_buy_qty == Decimal("0")

    # Subsequent market trade through 99.98 must NOT fill cancelled order
    rpts_after = exchange.on_market_event(
        _trade_event("t-after", seq=2, ts=300, side=Side.SELL, price="99.90", qty="10")
    )
    assert rpts_after == []
    assert inventory.inventory == Decimal("4")

    # Even a forged/late ExecutionReport carrying a fill for the CANCELLED order is rejected
    spurious_fill = FillEvent(
        execution_id="forged-exec-99",
        order_id=oid,
        client_order_id=ord_canc.client_order_id,
        symbol="YUBI-PERP",
        side=Side.BUY,
        fill_price=Decimal("99.98"),
        fill_quantity=Decimal("6"),
        timestamp_ms=310,
    )
    spurious_rpt = ExecutionReport(
        report_id="forged-rpt-99",
        order_id=oid,
        client_order_id=ord_canc.client_order_id,
        symbol="YUBI-PERP",
        side=Side.BUY,
        status=OrderStatus.FILLED,
        price=Decimal("99.98"),
        quantity=Decimal("10"),
        filled_quantity=Decimal("10"),
        remaining_quantity=Decimal("0"),
        timestamp_ms=310,
        fill=spurious_fill,
    )
    assert om.process_execution_report(spurious_rpt) is False
    assert inventory.inventory == Decimal("4")

    # Illegal terminal state transition raises ValueError in engine state machine
    with pytest.raises(ValueError, match="Illegal order status transition"):
        validate_status_transition(OrderStatus.CANCELLED, OrderStatus.FILLED)


def test_duplicate_market_event_and_duplicate_execution_idempotency() -> None:
    exchange, inventory, _, om = _make_stack()
    rpt = om.submit_order(Side.SELL, Decimal("100.02"), Decimal("5"), timestamp_ms=100)[0]

    ev = _trade_event("dup-mkt-1", seq=1, ts=200, side=Side.BUY, price="100.02", qty="3")
    rpts_1 = exchange.on_market_event(ev)
    rpts_2 = exchange.on_market_event(ev)  # Exact duplicate market event
    assert len(rpts_1) == 1
    assert rpts_2 == []

    # Apply same ExecutionReport twice -> applied once
    assert om.process_execution_report(rpts_1[0]) is True
    assert om.process_execution_report(rpts_1[0]) is False
    assert inventory.inventory == Decimal("-3")

    # New report_id carrying the SAME execution_id -> fill ignored idempotently
    assert rpts_1[0].fill is not None
    dup_exec_rpt = ExecutionReport(
        report_id="distinct-rpt-id",
        order_id=rpt.order_id,
        client_order_id=rpt.client_order_id,
        symbol="YUBI-PERP",
        side=Side.SELL,
        status=OrderStatus.PARTIALLY_FILLED,
        price=Decimal("100.02"),
        quantity=Decimal("5"),
        filled_quantity=Decimal("3"),
        remaining_quantity=Decimal("2"),
        timestamp_ms=205,
        fill=rpts_1[0].fill,
    )
    om.process_execution_report(dup_exec_rpt)
    assert inventory.inventory == Decimal("-3")
    assert len(om.recent_fills()) == 1


def test_order_rejections_disconnect_pending_cancel_and_recovery() -> None:
    exchange, inventory, _, om = _make_stack()

    # Invalid tick alignment rejected by exchange
    bad_req = OrderRequest(
        client_order_id="bad-tick-1",
        symbol="YUBI-PERP",
        side=Side.BUY,
        price=Decimal("99.985"),
        quantity=Decimal("5"),
        timestamp_ms=100,
    )
    rej_rpt = exchange.submit_order(bad_req)[0]
    om.process_execution_report(rej_rpt)
    assert rej_rpt.status == OrderStatus.REJECTED
    assert om.orders_rejected == 1

    # Submit valid active order, then disconnect exchange
    open_rpt = om.submit_order(Side.BUY, Decimal("99.95"), Decimal("7"), timestamp_ms=150)[0]
    oid = open_rpt.order_id

    exchange.on_market_event(
        MarketEvent(
            event_id="disc-1",
            sequence_id=10,
            symbol="YUBI-PERP",
            event_type=MarketEventType.DISCONNECT,
            event_timestamp_ms=200,
            received_timestamp_ms=200,
        )
    )
    assert not exchange.is_connected

    # Submitting while disconnected rejects cleanly
    disc_sub = om.submit_order(Side.SELL, Decimal("100.05"), Decimal("4"), timestamp_ms=210)
    assert disc_sub[0].status == OrderStatus.REJECTED
    assert om.orders_rejected == 2

    # Cancelling while disconnected transitions order to PENDING_CANCEL and keeps exposure reserved!
    assert om.cancel_order(oid, timestamp_ms=220, reason="outage_cancel") is False
    pending_ord = om.get_order(oid)
    assert pending_ord is not None
    assert pending_ord.status == OrderStatus.PENDING_CANCEL
    assert inventory.state().outstanding_buy_qty == Decimal("7")

    # Reconnect and flush pending cancels -> transitions to CANCELLED and frees exposure
    exchange.on_market_event(
        MarketEvent(
            event_id="reconn-1",
            sequence_id=11,
            symbol="YUBI-PERP",
            event_type=MarketEventType.RECONNECT,
            event_timestamp_ms=300,
            received_timestamp_ms=300,
        )
    )
    assert exchange.is_connected
    flushed = om.flush_pending_cancels(timestamp_ms=305)
    assert flushed == 1
    final_ord = om.get_order(oid)
    assert final_ord is not None
    assert final_ord.status == OrderStatus.CANCELLED
    assert inventory.state().outstanding_buy_qty == Decimal("0")
