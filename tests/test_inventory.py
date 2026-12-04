"""Phase 4 tests: Decimal inventory accounting, RiskManager invariants, and Hypothesis."""

from __future__ import annotations

import ast
from decimal import Decimal
from pathlib import Path

from hypothesis import given
from hypothesis import strategies as st

from aegismm.config import ExchangeConfig, RiskConfig
from aegismm.models import (
    FillEvent,
    InventoryState,
    Order,
    OrderStatus,
    QuoteIntent,
    RiskDecisionType,
    Side,
)
from aegismm.risk.inventory import InventoryTracker
from aegismm.risk.risk_manager import RiskManager


def _fill(
    exec_id: str,
    side: Side,
    price: str,
    qty: str,
    fee: str = "0",
    ts: int = 1_000,
) -> FillEvent:
    return FillEvent(
        execution_id=exec_id,
        order_id=f"ord-{exec_id}",
        client_order_id=f"cli-{exec_id}",
        symbol="YUBI-PERP",
        side=side,
        fill_price=Decimal(price),
        fill_quantity=Decimal(qty),
        fee=Decimal(fee),
        timestamp_ms=ts,
    )


# ---------------------------------------------------------------------------
# 1. InventoryTracker accounting & idempotency tests
# ---------------------------------------------------------------------------


def test_inventory_cost_basis_flips_duplicate_fill_and_pnl() -> None:
    tracker = InventoryTracker("YUBI-PERP")

    # Buy 10 @ 100.00, fee 0.50
    assert tracker.apply_fill(_fill("e1", Side.BUY, "100.00", "10", "0.50", ts=100))
    assert tracker.inventory == Decimal("10")
    assert tracker.avg_entry_price == Decimal("100.00")
    assert tracker.realized_pnl == Decimal("-0.50")

    # Duplicate execution_id must be ignored completely
    assert not tracker.apply_fill(_fill("e1", Side.BUY, "100.00", "10", "0.50", ts=105))
    assert tracker.inventory == Decimal("10")
    assert tracker.realized_pnl == Decimal("-0.50")

    # Sell 15 @ 103.00, fee 0.75 -> closes 10 (+30 gross), opens -5 short @ 103.00
    assert tracker.apply_fill(_fill("e2", Side.SELL, "103.00", "15", "0.75", ts=200))
    assert tracker.inventory == Decimal("-5")
    assert tracker.avg_entry_price == Decimal("103.00")
    assert tracker.realized_pnl == Decimal("28.75")

    # Mark-to-market at 101.00: unrealized on -5 short = (-5)*(101 - 103) = +10.00
    snap1 = tracker.snapshot_pnl(timestamp_ms=300, mid_price=Decimal("101.00"))
    assert snap1.unrealized_pnl == Decimal("10.00")
    assert snap1.net_pnl == Decimal("38.75")
    assert snap1.realized_pnl + snap1.unrealized_pnl == snap1.net_pnl

    # Adverse move to 105.00 creates drawdown from 38.75 peak
    snap2 = tracker.snapshot_pnl(timestamp_ms=400, mid_price=Decimal("105.00"))
    assert snap2.unrealized_pnl == Decimal("-10.00")
    assert snap2.net_pnl == Decimal("18.75")
    assert snap2.drawdown == Decimal("20.00")
    assert tracker.max_drawdown == Decimal("20.00")

    # Regression check for repeating-fraction average cost (dividing by 21)
    rep_tracker = InventoryTracker("YUBI-PERP")
    rep_tracker.apply_fill(_fill("r1", Side.BUY, "50.00", "19", "0.00", ts=10))
    rep_tracker.apply_fill(_fill("r2", Side.BUY, "68.93", "2", "0.00", ts=20))
    rep_snap = rep_tracker.snapshot_pnl(timestamp_ms=30, mid_price=Decimal("40.00"))
    assert rep_snap.unrealized_pnl == Decimal("-247.86")
    assert rep_snap.realized_pnl + rep_snap.unrealized_pnl == rep_snap.net_pnl


def test_outstanding_order_exposure_includes_pending_cancel() -> None:
    tracker = InventoryTracker("YUBI-PERP")
    orders = [
        Order(
            order_id="o1",
            client_order_id="c1",
            symbol="YUBI-PERP",
            side=Side.BUY,
            price=Decimal("99.95"),
            quantity=Decimal("10"),
            filled_quantity=Decimal("4"),
            status=OrderStatus.PARTIALLY_FILLED,
            created_timestamp_ms=100,
            updated_timestamp_ms=120,
        ),
        Order(
            order_id="o2",
            client_order_id="c2",
            symbol="YUBI-PERP",
            side=Side.BUY,
            price=Decimal("99.90"),
            quantity=Decimal("5"),
            filled_quantity=Decimal("0"),
            status=OrderStatus.PENDING_CANCEL,
            created_timestamp_ms=110,
            updated_timestamp_ms=130,
        ),
        Order(
            order_id="o3",
            client_order_id="c3",
            symbol="YUBI-PERP",
            side=Side.SELL,
            price=Decimal("100.05"),
            quantity=Decimal("8"),
            filled_quantity=Decimal("0"),
            status=OrderStatus.OPEN,
            created_timestamp_ms=110,
            updated_timestamp_ms=110,
        ),
        Order(
            order_id="o4",
            client_order_id="c4",
            symbol="YUBI-PERP",
            side=Side.SELL,
            price=Decimal("100.10"),
            quantity=Decimal("7"),
            filled_quantity=Decimal("0"),
            status=OrderStatus.CANCELLED,
            created_timestamp_ms=100,
            updated_timestamp_ms=140,
        ),
    ]
    tracker.sync_open_orders(orders)
    st_now = tracker.state()
    # o1 remaining (6) + o2 pending_cancel (5) = 11; o3 open (8); o4 cancelled (0)
    assert st_now.outstanding_buy_qty == Decimal("11")
    assert st_now.outstanding_sell_qty == Decimal("8")
    assert st_now.open_order_count == 3


@given(
    trades=st.lists(
        st.tuples(
            st.sampled_from([Side.BUY, Side.SELL]),
            st.decimals(
                min_value=Decimal("50.00"),
                max_value=Decimal("150.00"),
                places=2,
                allow_nan=False,
                allow_infinity=False,
            ),
            st.integers(min_value=1, max_value=25),
            st.decimals(
                min_value=Decimal("0.00"),
                max_value=Decimal("1.00"),
                places=2,
                allow_nan=False,
                allow_infinity=False,
            ),
        ),
        min_size=1,
        max_size=30,
    ),
    mark_price=st.decimals(
        min_value=Decimal("40.00"),
        max_value=Decimal("160.00"),
        places=2,
        allow_nan=False,
        allow_infinity=False,
    ),
)
def test_exact_pnl_accounting_identity_property(
    trades: list[tuple[Side, Decimal, int, Decimal]],
    mark_price: Decimal,
) -> None:
    tracker = InventoryTracker("YUBI-PERP")
    for idx, (side, px, qty, fee) in enumerate(trades, start=1):
        tracker.apply_fill(
            FillEvent(
                execution_id=f"ex-{idx}",
                order_id=f"ord-{idx}",
                client_order_id=f"cli-{idx}",
                symbol="YUBI-PERP",
                side=side,
                fill_price=px,
                fill_quantity=Decimal(qty),
                fee=fee,
                timestamp_ms=idx * 100,
            )
        )
    snap = tracker.snapshot_pnl(timestamp_ms=999_999, mid_price=mark_price)
    # Exact Decimal identity: realized + unrealized == cash + inventory * mark_price
    assert snap.realized_pnl + snap.unrealized_pnl == snap.net_pnl


# ---------------------------------------------------------------------------
# 2. Independent RiskManager tests & invariants
# ---------------------------------------------------------------------------


def test_risk_manager_has_zero_strategy_imports() -> None:
    rm_path = Path(__file__).resolve().parents[1] / "src" / "aegismm" / "risk" / "risk_manager.py"
    tree = ast.parse(rm_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("aegismm.strategy")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("aegismm.strategy")


def test_risk_manager_exposure_clamping_vetoes_stale_and_emergency_stop() -> None:
    rcfg = RiskConfig(
        max_long_inventory=Decimal("30"),
        max_short_inventory=Decimal("30"),
        max_order_qty=Decimal("10"),
        max_outstanding_order_qty=Decimal("25"),
        max_notional_exposure=Decimal("3500"),
        max_daily_loss=Decimal("200"),
        max_open_orders=4,
        max_market_data_age_ms=1_500,
        taper_start_utilization=0.95,  # Keep taper out of the way for exact headroom check
    )
    rm = RiskManager(rcfg, ExchangeConfig(tick_size=Decimal("0.01"), lot_size=Decimal("1")))

    # Inventory = 22, outstanding_buy = 5 -> max_long_exposure = 27 -> only 3 units headroom!
    state = InventoryState(
        symbol="YUBI-PERP",
        inventory=Decimal("22"),
        outstanding_buy_qty=Decimal("5"),
        outstanding_sell_qty=Decimal("0"),
        open_order_count=1,
    )
    res_clamp = rm.evaluate_order(
        side=Side.BUY,
        price=Decimal("100.00"),
        quantity=Decimal("8"),
        state=state,
        timestamp_ms=1_000,
    )
    assert res_clamp.decision == RiskDecisionType.REDUCE
    assert res_clamp.approved_quantity == Decimal("3")

    # Zero headroom -> BLOCK
    state_full = state.model_copy(update={"outstanding_buy_qty": Decimal("8")})
    res_block = rm.evaluate_order(
        side=Side.BUY,
        price=Decimal("100.00"),
        quantity=Decimal("2"),
        state=state_full,
        timestamp_ms=1_100,
    )
    assert res_block.decision == RiskDecisionType.BLOCK
    assert res_block.approved_quantity == Decimal("0")

    # Selling while long 22 is allowed (risk-reducing!)
    res_sell = rm.evaluate_order(
        side=Side.SELL,
        price=Decimal("100.05"),
        quantity=Decimal("10"),
        state=state_full,
        timestamp_ms=1_150,
    )
    assert res_sell.decision == RiskDecisionType.ALLOW
    assert res_sell.approved_quantity == Decimal("10")

    # Stale market data -> BLOCK with cancel_vulnerable_orders
    res_stale = rm.evaluate_order(
        side=Side.SELL,
        price=Decimal("100.05"),
        quantity=Decimal("5"),
        state=state,
        timestamp_ms=1_200,
        data_age_ms=2_500,
    )
    assert res_stale.decision == RiskDecisionType.BLOCK
    assert res_stale.cancel_vulnerable_orders is True

    # Max daily loss breach -> triggers persistent EMERGENCY_STOP
    res_loss = rm.evaluate_order(
        side=Side.SELL,
        price=Decimal("100.05"),
        quantity=Decimal("5"),
        state=state,
        timestamp_ms=1_300,
        net_pnl=Decimal("-205.00"),
    )
    assert res_loss.decision == RiskDecisionType.EMERGENCY_STOP
    assert rm.is_emergency_stopped is True

    # Even after P&L recovers slightly, emergency stop stays latched until explicit reset
    res_latched = rm.evaluate_order(
        side=Side.SELL,
        price=Decimal("100.05"),
        quantity=Decimal("2"),
        state=state,
        timestamp_ms=1_400,
        net_pnl=Decimal("-10.00"),
    )
    assert res_latched.decision == RiskDecisionType.EMERGENCY_STOP
    assert len(rm.audit_log) >= 6

    rm.reset_emergency_stop(timestamp_ms=1_500)
    assert rm.is_emergency_stopped is False


@given(
    inv=st.integers(min_value=-40, max_value=40),
    out_buy=st.integers(min_value=0, max_value=15),
    out_sell=st.integers(min_value=0, max_value=15),
    req_bid_qty=st.integers(min_value=1, max_value=20),
    req_ask_qty=st.integers(min_value=1, max_value=20),
)
def test_filter_quote_intent_never_violates_exposure_invariants_property(
    inv: int,
    out_buy: int,
    out_sell: int,
    req_bid_qty: int,
    req_ask_qty: int,
) -> None:
    rcfg = RiskConfig(
        max_long_inventory=Decimal("40"),
        max_short_inventory=Decimal("40"),
        max_order_qty=Decimal("12"),
        max_outstanding_order_qty=Decimal("30"),
        max_notional_exposure=Decimal("10000"),
    )
    rm = RiskManager(rcfg, ExchangeConfig(tick_size=Decimal("0.01"), lot_size=Decimal("1")))
    state = InventoryState(
        symbol="YUBI-PERP",
        inventory=Decimal(inv),
        outstanding_buy_qty=Decimal(out_buy),
        outstanding_sell_qty=Decimal(out_sell),
        open_order_count=(1 if out_buy > 0 else 0) + (1 if out_sell > 0 else 0),
    )
    intent = QuoteIntent(
        timestamp_ms=5_000,
        symbol="YUBI-PERP",
        fair_price=Decimal("100.00"),
        reservation_price=Decimal("100.00"),
        half_spread=Decimal("0.03"),
        bid_price=Decimal("99.97"),
        bid_quantity=Decimal(req_bid_qty),
        ask_price=Decimal("100.03"),
        ask_quantity=Decimal(req_ask_qty),
    )

    gated, _, _ = rm.filter_quote_intent(
        intent=intent,
        state=state,
        mid_price=Decimal("100.00"),
    )

    if gated.bid_quantity > Decimal("0"):
        assert state.inventory + state.outstanding_buy_qty + gated.bid_quantity <= Decimal("40")
        assert gated.bid_quantity <= Decimal("12")
    if gated.ask_quantity > Decimal("0"):
        assert state.inventory - state.outstanding_sell_qty - gated.ask_quantity >= Decimal("-40")
        assert gated.ask_quantity <= Decimal("12")
    assert (
        state.outstanding_buy_qty
        + state.outstanding_sell_qty
        + gated.bid_quantity
        + gated.ask_quantity
        <= max(Decimal("30"), state.outstanding_buy_qty + state.outstanding_sell_qty)
    )
