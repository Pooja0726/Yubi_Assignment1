"""Single-writer OrderManager coordinating RiskManager, ExchangeGateway, and Inventory.

Concurrency & atomicity model
-----------------------------
``OrderManager`` follows a **single-writer event-processing architecture** guarded
by a re-entrant ``threading.RLock``. Every order submission, cancellation,
modification, and execution-report application executes atomically inside this
lock, updating canonical ``Order`` state, ``InventoryTracker`` position/cash, and
``outstanding_buy_qty`` / ``outstanding_sell_qty`` in one indivisible critical
section. Concurrent API/WebSocket reader threads calling snapshot methods never
observe torn state, and simultaneous event bursts cannot bypass inventory limits.
"""

from __future__ import annotations

import itertools
import logging
import threading
from decimal import Decimal

from aegismm.analytics.markout import MarkoutTracker
from aegismm.config import ExchangeConfig, StrategyConfig
from aegismm.execution.exchange import ExchangeDisconnectedError, ExchangeGateway
from aegismm.execution.matching_engine import TERMINAL_ORDER_STATUSES
from aegismm.models import (
    CancelRequest,
    ExecutionReport,
    FillEvent,
    Order,
    OrderRequest,
    OrderStatus,
    QuoteIntent,
    RiskDecisionType,
    Side,
    price_to_ticks,
)
from aegismm.risk.inventory import InventoryTracker
from aegismm.risk.risk_manager import RiskManager

LOGGER = logging.getLogger(__name__)
ZERO = Decimal("0")


class OrderManager:
    """Atomic order-lifecycle and quote-reconciliation manager."""

    def __init__(
        self,
        exchange: ExchangeGateway,
        inventory: InventoryTracker,
        risk_manager: RiskManager,
        exchange_config: ExchangeConfig | None = None,
        strategy_config: StrategyConfig | None = None,
        markout_tracker: MarkoutTracker | None = None,
    ) -> None:
        self.exchange = exchange
        self.inventory = inventory
        self.risk_manager = risk_manager
        self.exchange_config = exchange_config or ExchangeConfig()
        self.strategy_config = strategy_config or StrategyConfig()
        self.markout_tracker = markout_tracker

        self._lock = threading.RLock()
        self._orders: dict[str, Order] = {}
        self._fills: list[FillEvent] = []
        self._seen_report_ids: set[str] = set()
        self._pending_cancel_ids: set[str] = set()
        self._client_seq = itertools.count(1)

        # Telemetry counters for analytics & API
        self.orders_submitted: int = 0
        self.orders_rejected: int = 0
        self.orders_cancelled: int = 0
        self.risk_vetoes: int = 0
        self.submitted_quantity: Decimal = ZERO
        self.filled_quantity: Decimal = ZERO

    # -------------------------------------------------------------- snapshots
    def open_orders(self) -> list[Order]:
        with self._lock:
            return [
                o.model_copy()
                for o in self._orders.values()
                if o.is_active and o.remaining_quantity > ZERO
            ]

    def all_orders(self) -> list[Order]:
        with self._lock:
            return [o.model_copy() for o in self._orders.values()]

    def recent_fills(self, limit: int | None = None) -> list[FillEvent]:
        with self._lock:
            if limit is None:
                return list(self._fills)
            return list(self._fills[-limit:])

    def get_order(self, order_id: str) -> Order | None:
        with self._lock:
            order = self._orders.get(order_id)
            return order.model_copy() if order is not None else None

    # ------------------------------------------------------ report processing
    def process_execution_report(self, report: ExecutionReport) -> bool:
        """Apply one exchange ``ExecutionReport`` atomically. Returns False if duplicate/ignored."""
        with self._lock:
            if report.report_id in self._seen_report_ids:
                return False
            self._seen_report_ids.add(report.report_id)

            existing = self._orders.get(report.order_id)
            if existing is not None and existing.status in TERMINAL_ORDER_STATUSES:
                # Guard: a cancelled, filled, or rejected order cannot accept new fills or reopen
                if report.fill is not None:
                    LOGGER.warning(
                        "Ignoring fill %s for already-terminal order %s (%s)",
                        report.fill.execution_id,
                        existing.order_id,
                        existing.status.value,
                    )
                return False

            # Apply fill idempotently to inventory before updating order state
            if report.fill is not None:
                fill = report.fill
                if self.inventory.has_processed_execution(fill.execution_id):
                    LOGGER.debug("Duplicate execution_id=%s ignored", fill.execution_id)
                else:
                    applied = self.inventory.apply_fill(fill)
                    if applied:
                        self._fills.append(fill)
                        self.filled_quantity += fill.fill_quantity
                        if self.markout_tracker is not None:
                            self.markout_tracker.record_fill(fill)

            created_ts = (
                existing.created_timestamp_ms if existing is not None else report.timestamp_ms
            )
            updated_order = Order(
                order_id=report.order_id,
                client_order_id=report.client_order_id,
                symbol=report.symbol,
                side=report.side,
                price=report.price,
                quantity=report.quantity,
                filled_quantity=report.filled_quantity,
                status=report.status,
                created_timestamp_ms=created_ts,
                updated_timestamp_ms=report.timestamp_ms,
                reject_reason=report.reason if report.status == OrderStatus.REJECTED else None,
            )
            self._orders[report.order_id] = updated_order

            if report.status in TERMINAL_ORDER_STATUSES:
                self._pending_cancel_ids.discard(report.order_id)
            if report.status == OrderStatus.REJECTED and (
                existing is None or existing.status != OrderStatus.REJECTED
            ):
                self.orders_rejected += 1
            if report.status == OrderStatus.CANCELLED and (
                existing is None or existing.status != OrderStatus.CANCELLED
            ):
                self.orders_cancelled += 1

            self.inventory.sync_open_orders(self._orders.values())
            return True

    def process_execution_reports(self, reports: list[ExecutionReport]) -> int:
        """Apply a batch of execution reports in sequence inside the single-writer lock."""
        with self._lock:
            applied = 0
            for rpt in reports:
                if self.process_execution_report(rpt):
                    applied += 1
            return applied

    # --------------------------------------------------- order entry & cancel
    def submit_order(
        self,
        side: Side,
        price: Decimal,
        quantity: Decimal,
        timestamp_ms: int,
        net_pnl: Decimal = ZERO,
        data_age_ms: int = 0,
        is_data_valid: bool = True,
        client_order_id: str | None = None,
    ) -> list[ExecutionReport]:
        """Run independent pre-trade risk check and submit approved order atomically."""
        with self._lock:
            self.inventory.sync_open_orders(self._orders.values())
            state = self.inventory.state()

            risk_res = self.risk_manager.evaluate_order(
                side=side,
                price=price,
                quantity=quantity,
                state=state,
                timestamp_ms=timestamp_ms,
                net_pnl=net_pnl,
                data_age_ms=data_age_ms,
                is_data_valid=is_data_valid,
            )
            if risk_res.cancel_vulnerable_orders:
                self._cancel_vulnerable_orders(side, timestamp_ms, reason="risk_breach_cancel")

            if risk_res.decision in (RiskDecisionType.BLOCK, RiskDecisionType.EMERGENCY_STOP):
                self.risk_vetoes += 1
                return []

            approved_qty = risk_res.approved_quantity
            if approved_qty <= ZERO:
                self.risk_vetoes += 1
                return []

            cid = client_order_id or f"aegis-{next(self._client_seq)}"
            req = OrderRequest(
                client_order_id=cid,
                symbol=self.exchange_config.symbol,
                side=side,
                price=price,
                quantity=approved_qty,
                timestamp_ms=timestamp_ms,
            )
            self.orders_submitted += 1
            self.submitted_quantity += approved_qty
            reports = self.exchange.submit_order(req)
            self.process_execution_reports(reports)
            return reports

    def cancel_order(self, order_id: str, timestamp_ms: int, reason: str = "") -> bool:
        """Cancel an active order; marks ``PENDING_CANCEL`` safely if venue is offline."""
        with self._lock:
            order = self._orders.get(order_id)
            if order is None or order.status in TERMINAL_ORDER_STATUSES:
                return False

            try:
                rpt = self.exchange.cancel_order(
                    CancelRequest(
                        order_id=order_id,
                        symbol=order.symbol,
                        timestamp_ms=timestamp_ms,
                        reason=reason,
                    )
                )
                self.process_execution_report(rpt)
                return True
            except ExchangeDisconnectedError:
                order.status = OrderStatus.PENDING_CANCEL
                order.updated_timestamp_ms = timestamp_ms
                self._pending_cancel_ids.add(order_id)
                self.inventory.sync_open_orders(self._orders.values())
                return False

    def cancel_all_orders(self, timestamp_ms: int, reason: str = "cancel_all") -> int:
        """Cancel all active orders (or queue as ``PENDING_CANCEL`` if disconnected)."""
        with self._lock:
            active_ids = [
                o.order_id
                for o in self._orders.values()
                if o.is_active and o.remaining_quantity > ZERO
            ]
            cancelled_now = 0
            for oid in active_ids:
                if self.cancel_order(oid, timestamp_ms=timestamp_ms, reason=reason):
                    cancelled_now += 1
            return cancelled_now

    def flush_pending_cancels(self, timestamp_ms: int) -> int:
        """Flush queued ``PENDING_CANCEL`` orders once exchange connectivity recovers."""
        with self._lock:
            if not self.exchange.is_connected or not self._pending_cancel_ids:
                return 0
            flushed = 0
            for oid in list(self._pending_cancel_ids):
                if self.cancel_order(oid, timestamp_ms=timestamp_ms, reason="reconnect_flush"):
                    flushed += 1
            return flushed

    def _cancel_vulnerable_orders(self, blocked_side: Side, timestamp_ms: int, reason: str) -> None:
        if self.risk_manager.is_emergency_stopped:
            self.cancel_all_orders(timestamp_ms=timestamp_ms, reason=reason)
            return
        for order in list(self._orders.values()):
            if order.is_active and order.side == blocked_side and order.remaining_quantity > ZERO:
                self.cancel_order(order.order_id, timestamp_ms=timestamp_ms, reason=reason)

    # --------------------------------------------------- quote reconciliation
    def _active_side_orders(self, side: Side) -> list[Order]:
        return [
            o
            for o in self._orders.values()
            if o.side == side and o.is_active and o.remaining_quantity > ZERO
        ]

    def _needs_reprice(self, current_price: Decimal, target_price: Decimal) -> bool:
        tick = self.exchange_config.tick_size
        diff_ticks = abs(price_to_ticks(current_price, tick) - price_to_ticks(target_price, tick))
        return diff_ticks > self.strategy_config.reprice_threshold_ticks

    def reconcile_quotes(
        self,
        intent: QuoteIntent,
        mid_price: Decimal,
        net_pnl: Decimal | None = None,
        data_age_ms: int = 0,
        is_data_valid: bool = True,
    ) -> list[ExecutionReport]:
        """Reconcile active resting orders with desired ``QuoteIntent`` under full risk gating."""
        with self._lock:
            ts = intent.timestamp_ms
            if self.exchange.is_connected and self._pending_cancel_ids:
                self.flush_pending_cancels(ts)

            self.inventory.sync_open_orders(self._orders.values())
            cur_net_pnl = self.inventory.net_pnl(mid_price) if net_pnl is None else net_pnl

            # Portfolio-level health gate first (emergency stop, max daily loss, stale data)
            health = self.risk_manager.check_portfolio_health(
                state=self.inventory.state(),
                net_pnl=cur_net_pnl,
                mid_price=mid_price,
                timestamp_ms=ts,
                data_age_ms=data_age_ms,
                is_data_valid=is_data_valid,
            )
            if health.cancel_vulnerable_orders:
                self.cancel_all_orders(timestamp_ms=ts, reason="portfolio_risk_gate")
            if health.decision in (RiskDecisionType.EMERGENCY_STOP, RiskDecisionType.CANCEL_ALL):
                self.risk_vetoes += 1
                return []

            if not self.exchange.is_connected:
                return []

            reports: list[ExecutionReport] = []

            # Reconcile BID side
            reports.extend(
                self._reconcile_side(
                    side=Side.BUY,
                    want_cancel=intent.cancel_bid or intent.bid_price is None,
                    target_price=intent.bid_price,
                    target_qty=intent.bid_quantity,
                    timestamp_ms=ts,
                    mid_price=mid_price,
                    data_age_ms=data_age_ms,
                    is_data_valid=is_data_valid,
                )
            )

            # Reconcile ASK side using freshest post-bid InventoryState
            reports.extend(
                self._reconcile_side(
                    side=Side.SELL,
                    want_cancel=intent.cancel_ask or intent.ask_price is None,
                    target_price=intent.ask_price,
                    target_qty=intent.ask_quantity,
                    timestamp_ms=ts,
                    mid_price=mid_price,
                    data_age_ms=data_age_ms,
                    is_data_valid=is_data_valid,
                )
            )
            return reports

    def _reconcile_side(
        self,
        side: Side,
        want_cancel: bool,
        target_price: Decimal | None,
        target_qty: Decimal,
        timestamp_ms: int,
        mid_price: Decimal,
        data_age_ms: int,
        is_data_valid: bool,
    ) -> list[ExecutionReport]:
        active = self._active_side_orders(side)
        if want_cancel or target_price is None or target_qty <= ZERO:
            for ord_obj in active:
                self.cancel_order(ord_obj.order_id, timestamp_ms=timestamp_ms, reason="quote_pull")
            return []

        # Keep single resting order if within reprice threshold to preserve queue priority
        if len(active) == 1 and active[0].status != OrderStatus.PENDING_CANCEL:
            existing = active[0]
            if not self._needs_reprice(existing.price, target_price):
                return []

        # Otherwise cancel stale resting orders on this side before placing replacement
        for ord_obj in active:
            self.cancel_order(ord_obj.order_id, timestamp_ms=timestamp_ms, reason="quote_replace")

        cur_net_pnl = self.inventory.net_pnl(mid_price)
        return self.submit_order(
            side=side,
            price=target_price,
            quantity=target_qty,
            timestamp_ms=timestamp_ms,
            net_pnl=cur_net_pnl,
            data_age_ms=data_age_ms,
            is_data_valid=is_data_valid,
        )
