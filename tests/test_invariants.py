"""Phase 5 invariant tests: simultaneous burst safety & Hypothesis lifecycle invariants."""

from __future__ import annotations

import threading
from decimal import Decimal

from hypothesis import given, settings
from hypothesis import strategies as st

from aegismm.config import ExchangeConfig, RiskConfig, StrategyConfig
from aegismm.execution.exchange import SimulatedExchange
from aegismm.execution.order_manager import OrderManager
from aegismm.models import (
    MarketEvent,
    MarketEventType,
    OrderStatus,
    PriceLevel,
    QuoteIntent,
    Side,
    TradeTick,
)
from aegismm.risk.inventory import InventoryTracker
from aegismm.risk.risk_manager import RiskManager


def test_simultaneous_execution_and_concurrent_reader_safety() -> None:
    ex_cfg = ExchangeConfig(symbol="YUBI-PERP", tick_size=Decimal("0.01"), lot_size=Decimal("1"))
    r_cfg = RiskConfig(
        max_long_inventory=Decimal("15"),
        max_short_inventory=Decimal("15"),
        max_order_qty=Decimal("8"),
        max_outstanding_order_qty=Decimal("20"),
        max_daily_loss=Decimal("10000"),
    )
    exchange = SimulatedExchange(ex_cfg)
    inventory = InventoryTracker("YUBI-PERP")
    risk = RiskManager(r_cfg, ex_cfg)
    om = OrderManager(exchange, inventory, risk, ex_cfg, StrategyConfig())

    stop_readers = threading.Event()
    observed_violations: list[str] = []

    def reader_worker() -> None:
        while not stop_readers.is_set():
            st_snap = inventory.state()
            if abs(st_snap.inventory) > Decimal("15"):
                observed_violations.append(f"inv_breach:{st_snap.inventory}")
            if st_snap.max_long_exposure > Decimal("15"):
                observed_violations.append(f"long_exp_breach:{st_snap.max_long_exposure}")
            if st_snap.max_short_exposure < Decimal("-15"):
                observed_violations.append(f"short_exp_breach:{st_snap.max_short_exposure}")
            _ = om.open_orders()

    threads = [threading.Thread(target=reader_worker, daemon=True) for _ in range(3)]
    for t in threads:
        t.start()

    try:
        for step in range(1, 120):
            ts = step * 100
            intent = QuoteIntent(
                timestamp_ms=ts,
                symbol="YUBI-PERP",
                fair_price=Decimal("100.00"),
                reservation_price=Decimal("100.00"),
                half_spread=Decimal("0.02"),
                bid_price=Decimal("99.98"),
                bid_quantity=Decimal("8"),
                ask_price=Decimal("100.02"),
                ask_quantity=Decimal("8"),
            )
            om.reconcile_quotes(intent, mid_price=Decimal("100.00"))

            # Alternate aggressive sell and buy sweeps hitting resting quotes
            aggr_side = Side.SELL if step % 3 != 0 else Side.BUY
            px = Decimal("99.95") if aggr_side == Side.SELL else Decimal("100.05")
            ev = MarketEvent(
                event_id=f"burst-{step}",
                sequence_id=step,
                symbol="YUBI-PERP",
                event_type=MarketEventType.TRADE,
                event_timestamp_ms=ts + 20,
                received_timestamp_ms=ts + 20,
                bids=(PriceLevel(price=Decimal("99.95"), quantity=Decimal("20")),),
                asks=(PriceLevel(price=Decimal("100.05"), quantity=Decimal("20")),),
                trade=TradeTick(price=px, quantity=Decimal("12"), aggressor_side=aggr_side),
            )
            rpts = exchange.on_market_event(ev)
            om.process_execution_reports(rpts)

            st_now = inventory.state()
            assert Decimal("-15") <= st_now.inventory <= Decimal("15")
            assert st_now.max_long_exposure <= Decimal("15")
            assert st_now.max_short_exposure >= Decimal("-15")
    finally:
        stop_readers.set()
        for t in threads:
            t.join(timeout=2.0)

    assert observed_violations == []


@settings(max_examples=50)
@given(
    actions=st.lists(
        st.tuples(
            st.sampled_from(["quote", "trade_buy", "trade_sell", "book_shift", "disc", "reconn"]),
            st.integers(min_value=-4, max_value=4),
            st.integers(min_value=1, max_value=12),
        ),
        min_size=5,
        max_size=45,
    )
)
def test_order_lifecycle_and_inventory_invariants_property(
    actions: list[tuple[str, int, int]],
) -> None:
    ex_cfg = ExchangeConfig(symbol="YUBI-PERP", tick_size=Decimal("0.01"), lot_size=Decimal("1"))
    max_pos = Decimal("25")
    r_cfg = RiskConfig(
        max_long_inventory=max_pos,
        max_short_inventory=max_pos,
        max_order_qty=Decimal("10"),
        max_outstanding_order_qty=Decimal("20"),
        max_notional_exposure=Decimal("100000"),
        max_daily_loss=Decimal("50000"),
    )
    exchange = SimulatedExchange(ex_cfg)
    inventory = InventoryTracker("YUBI-PERP")
    risk = RiskManager(r_cfg, ex_cfg)
    om = OrderManager(exchange, inventory, risk, ex_cfg, StrategyConfig())

    mid = Decimal("100.00")
    tick = Decimal("0.01")

    for step, (kind, tick_delta, qty_int) in enumerate(actions, start=1):
        ts = step * 100
        qty = Decimal(qty_int)

        if kind == "quote":
            bid_px = mid - Decimal("2") * tick
            ask_px = mid + Decimal("2") * tick
            intent = QuoteIntent(
                timestamp_ms=ts,
                symbol="YUBI-PERP",
                fair_price=mid,
                reservation_price=mid,
                half_spread=Decimal("0.02"),
                bid_price=bid_px,
                bid_quantity=qty,
                ask_price=ask_px,
                ask_quantity=qty,
            )
            om.reconcile_quotes(intent, mid_price=mid)

        elif kind in ("trade_buy", "trade_sell"):
            side = Side.BUY if kind == "trade_buy" else Side.SELL
            trade_px = (mid + Decimal("3") * tick) if side == Side.BUY else (
                mid - Decimal("3") * tick
            )
            ev = MarketEvent(
                event_id=f"prop-tr-{step}",
                sequence_id=step,
                symbol="YUBI-PERP",
                event_type=MarketEventType.TRADE,
                event_timestamp_ms=ts,
                received_timestamp_ms=ts,
                bids=(PriceLevel(price=mid - Decimal("3") * tick, quantity=Decimal("20")),),
                asks=(PriceLevel(price=mid + Decimal("3") * tick, quantity=Decimal("20")),),
                trade=TradeTick(price=trade_px, quantity=qty, aggressor_side=side),
            )
            rpts = exchange.on_market_event(ev)
            om.process_execution_reports(rpts)
            # Replay duplicate reports immediately to verify idempotency
            om.process_execution_reports(rpts)

        elif kind == "book_shift":
            mid = max(Decimal("10.00"), mid + Decimal(tick_delta) * tick)
            ev = MarketEvent(
                event_id=f"prop-bk-{step}",
                sequence_id=step,
                symbol="YUBI-PERP",
                event_type=MarketEventType.BOOK_UPDATE,
                event_timestamp_ms=ts,
                received_timestamp_ms=ts,
                bids=(PriceLevel(price=mid - tick, quantity=qty),),
                asks=(PriceLevel(price=mid + tick, quantity=qty),),
            )
            rpts = exchange.on_market_event(ev)
            om.process_execution_reports(rpts)

        elif kind == "disc":
            exchange.on_market_event(
                MarketEvent(
                    event_id=f"prop-dc-{step}",
                    sequence_id=step,
                    symbol="YUBI-PERP",
                    event_type=MarketEventType.DISCONNECT,
                    event_timestamp_ms=ts,
                    received_timestamp_ms=ts,
                )
            )
            om.cancel_all_orders(timestamp_ms=ts, reason="sim_disc")

        elif kind == "reconn":
            exchange.on_market_event(
                MarketEvent(
                    event_id=f"prop-rc-{step}",
                    sequence_id=step,
                    symbol="YUBI-PERP",
                    event_type=MarketEventType.RECONNECT,
                    event_timestamp_ms=ts,
                    received_timestamp_ms=ts,
                )
            )
            om.flush_pending_cancels(timestamp_ms=ts)

        # ---- Assert core system invariants at EVERY step ----
        st_now = inventory.state()
        assert -max_pos <= st_now.inventory <= max_pos
        assert st_now.inventory + st_now.outstanding_buy_qty <= max_pos
        assert st_now.inventory - st_now.outstanding_sell_qty >= -max_pos

        pnl_snap = inventory.snapshot_pnl(timestamp_ms=ts, mid_price=mid)
        assert pnl_snap.realized_pnl + pnl_snap.unrealized_pnl == pnl_snap.net_pnl

        fills = om.recent_fills()
        assert len({f.execution_id for f in fills}) == len(fills)
        assert st_now.processed_execution_count == len(fills)

        for ord_obj in om.all_orders():
            assert Decimal("0") <= ord_obj.filled_quantity <= ord_obj.quantity
            assert ord_obj.remaining_quantity == ord_obj.quantity - ord_obj.filled_quantity
            if ord_obj.status == OrderStatus.FILLED:
                assert ord_obj.remaining_quantity == Decimal("0")
