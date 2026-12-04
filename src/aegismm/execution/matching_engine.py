"""Deterministic price-time priority limit-order matching engine.

Capabilities and realism scope
------------------------------
* Supports ``LIMIT`` orders on ``BUY`` and ``SELL`` sides with exact ``Decimal``
  tick and lot arithmetic.
* Enforces strict **price-time (FIFO) priority** among resting orders:
  - ``BUY`` orders: highest price first, then earliest arrival sequence.
  - ``SELL`` orders: lowest price first, then earliest arrival sequence.
* Validates every ``OrderStatus`` transition explicitly. Terminal orders
  (``FILLED``, ``CANCELLED``, ``REJECTED``) can never transition again or
  receive a subsequent fill.
* Matches resting agent orders deterministically against:
  1. Opposing orders submitted directly to the engine (e.g. marketable orders).
  2. Public ``MarketEvent`` updates (``SNAPSHOT`` / ``BOOK_UPDATE`` crossing
     resting quotes and ``TRADE`` prints hitting/lifting resting quotes up to
     traded volume).
* **Queue-position disclaimer**: While FIFO priority among engine-managed orders
  is exact, matching against external L2 ``MarketEvent`` streams does *not*
  claim L3 exchange-level queue-position simulation ahead/behind anonymous
  external participants at the same price level.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal

from aegismm.config import ExchangeConfig
from aegismm.models import (
    ExecutionReport,
    FillEvent,
    MarketEvent,
    MarketEventType,
    Order,
    OrderRequest,
    OrderStatus,
    PriceLevel,
    Side,
)

ZERO = Decimal("0")
BPS_DIVISOR = Decimal("10000")

TERMINAL_ORDER_STATUSES: frozenset[OrderStatus] = frozenset(
    {OrderStatus.FILLED, OrderStatus.CANCELLED, OrderStatus.REJECTED}
)

VALID_ORDER_TRANSITIONS: dict[OrderStatus, frozenset[OrderStatus]] = {
    OrderStatus.NEW: frozenset(
        {
            OrderStatus.OPEN,
            OrderStatus.PARTIALLY_FILLED,
            OrderStatus.FILLED,
            OrderStatus.CANCELLED,
            OrderStatus.REJECTED,
        }
    ),
    OrderStatus.OPEN: frozenset(
        {
            OrderStatus.OPEN,
            OrderStatus.PARTIALLY_FILLED,
            OrderStatus.FILLED,
            OrderStatus.PENDING_CANCEL,
            OrderStatus.CANCELLED,
        }
    ),
    OrderStatus.PARTIALLY_FILLED: frozenset(
        {
            OrderStatus.PARTIALLY_FILLED,
            OrderStatus.FILLED,
            OrderStatus.PENDING_CANCEL,
            OrderStatus.CANCELLED,
        }
    ),
    OrderStatus.PENDING_CANCEL: frozenset(
        {
            OrderStatus.PARTIALLY_FILLED,
            OrderStatus.FILLED,
            OrderStatus.CANCELLED,
        }
    ),
    OrderStatus.FILLED: frozenset(),
    OrderStatus.CANCELLED: frozenset(),
    OrderStatus.REJECTED: frozenset(),
}


def validate_status_transition(current: OrderStatus, target: OrderStatus) -> None:
    """Raise ``ValueError`` if ``current -> target`` is an illegal order transition."""
    allowed = VALID_ORDER_TRANSITIONS.get(current, frozenset())
    if target not in allowed:
        raise ValueError(f"Illegal order status transition: {current.value} -> {target.value}")


@dataclass(slots=True)
class _BookEntry:
    order: Order
    arrival_seq: int


class MatchingEngine:
    """Single-symbol deterministic price-time priority matching engine."""

    def __init__(self, config: ExchangeConfig | None = None) -> None:
        self.config = config or ExchangeConfig()
        self.symbol = self.config.symbol

        self._orders: dict[str, _BookEntry] = {}
        self._client_ids: set[str] = set()
        self._order_seq = itertools.count(1)
        self._exec_seq = itertools.count(1)
        self._report_seq = itertools.count(1)
        self._arrival_seq = itertools.count(1)

        # Latest observed external top-of-book levels for marketable submission checks
        self._public_bids: tuple[PriceLevel, ...] = ()
        self._public_asks: tuple[PriceLevel, ...] = ()

    @property
    def public_mid_price(self) -> Decimal | None:
        if not self._public_bids or not self._public_asks:
            return None
        return (self._public_bids[0].price + self._public_asks[0].price) / Decimal("2")

    def get_order(self, order_id: str) -> Order | None:
        entry = self._orders.get(order_id)
        return entry.order.model_copy() if entry is not None else None

    def open_orders(self) -> list[Order]:
        """Return copies of all active resting orders sorted by arrival."""
        active = [
            entry
            for entry in self._orders.values()
            if entry.order.is_active and entry.order.remaining_quantity > ZERO
        ]
        active.sort(key=lambda e: e.arrival_seq)
        return [e.order.model_copy() for e in active]

    def _sorted_resting_side(self, side: Side) -> list[_BookEntry]:
        """Return active resting entries in strict price-time priority order."""
        entries = [
            e
            for e in self._orders.values()
            if e.order.side == side
            and e.order.status in (OrderStatus.OPEN, OrderStatus.PARTIALLY_FILLED)
            and e.order.remaining_quantity > ZERO
        ]
        if side == Side.BUY:
            # Highest price first, earliest arrival_seq first
            entries.sort(key=lambda e: (-e.order.price, e.arrival_seq))
        else:
            # Lowest price first, earliest arrival_seq first
            entries.sort(key=lambda e: (e.order.price, e.arrival_seq))
        return entries

    def _compute_fee(self, price: Decimal, quantity: Decimal, is_maker: bool) -> Decimal:
        rate_bps = self.config.maker_fee_bps if is_maker else self.config.taker_fee_bps
        raw_fee = (price * quantity * rate_bps) / BPS_DIVISOR
        return raw_fee.quantize(Decimal("0.00000001"), rounding=ROUND_HALF_UP)

    def _make_report(
        self,
        order: Order,
        timestamp_ms: int,
        fill: FillEvent | None = None,
        reason: str | None = None,
    ) -> ExecutionReport:
        return ExecutionReport(
            report_id=f"ex-rpt-{next(self._report_seq)}",
            order_id=order.order_id,
            client_order_id=order.client_order_id,
            symbol=order.symbol,
            side=order.side,
            status=order.status,
            price=order.price,
            quantity=order.quantity,
            filled_quantity=order.filled_quantity,
            remaining_quantity=order.remaining_quantity,
            timestamp_ms=timestamp_ms,
            fill=fill,
            reason=reason,
        )

    def _transition(self, order: Order, new_status: OrderStatus, timestamp_ms: int) -> None:
        validate_status_transition(order.status, new_status)
        order.status = new_status
        order.updated_timestamp_ms = timestamp_ms

    def _apply_fill_to_order(
        self,
        order: Order,
        fill_price: Decimal,
        fill_qty: Decimal,
        is_maker: bool,
        timestamp_ms: int,
    ) -> ExecutionReport:
        if order.status in TERMINAL_ORDER_STATUSES:
            raise ValueError(f"Terminal order {order.order_id} ({order.status}) cannot be filled")
        if fill_qty <= ZERO or fill_qty > order.remaining_quantity:
            raise ValueError(
                f"Invalid fill_qty {fill_qty} for remaining {order.remaining_quantity}"
            )

        order.filled_quantity += fill_qty
        target_status = (
            OrderStatus.FILLED if order.remaining_quantity == ZERO else OrderStatus.PARTIALLY_FILLED
        )
        self._transition(order, target_status, timestamp_ms)

        fee = self._compute_fee(fill_price, fill_qty, is_maker=is_maker)
        fill = FillEvent(
            execution_id=f"ex-fill-{next(self._exec_seq)}",
            order_id=order.order_id,
            client_order_id=order.client_order_id,
            symbol=order.symbol,
            side=order.side,
            fill_price=fill_price,
            fill_quantity=fill_qty,
            fee=fee,
            is_maker=is_maker,
            timestamp_ms=timestamp_ms,
            mid_price_at_fill=self.public_mid_price,
        )
        return self._make_report(order, timestamp_ms=timestamp_ms, fill=fill)

    def reject_request(
        self, request: OrderRequest, reason: str, timestamp_ms: int | None = None
    ) -> ExecutionReport:
        """Create and record a deterministic ``REJECTED`` order & execution report."""
        ts = request.timestamp_ms if timestamp_ms is None else timestamp_ms
        order = Order(
            order_id=f"ex-ord-{next(self._order_seq)}",
            client_order_id=request.client_order_id,
            symbol=request.symbol,
            side=request.side,
            price=request.price,
            quantity=request.quantity,
            filled_quantity=ZERO,
            status=OrderStatus.NEW,
            order_type=request.order_type,
            created_timestamp_ms=ts,
            updated_timestamp_ms=ts,
            reject_reason=reason,
        )
        self._transition(order, OrderStatus.REJECTED, ts)
        self._orders[order.order_id] = _BookEntry(
            order=order, arrival_seq=next(self._arrival_seq)
        )
        return self._make_report(order, timestamp_ms=ts, reason=reason)

    def submit_order(self, request: OrderRequest) -> list[ExecutionReport]:
        """Validate, match if marketable, and rest remaining quantity on the book."""
        if request.symbol != self.symbol:
            return [self.reject_request(request, f"wrong_symbol:{request.symbol}")]
        if request.client_order_id in self._client_ids:
            return [
                self.reject_request(request, f"duplicate_client_order_id:{request.client_order_id}")
            ]
        if request.price % self.config.tick_size != ZERO:
            return [self.reject_request(request, f"price_not_tick_aligned:{request.price}")]
        if request.quantity % self.config.lot_size != ZERO:
            return [self.reject_request(request, f"quantity_not_lot_aligned:{request.quantity}")]

        self._client_ids.add(request.client_order_id)
        ts = request.timestamp_ms
        order = Order(
            order_id=f"ex-ord-{next(self._order_seq)}",
            client_order_id=request.client_order_id,
            symbol=request.symbol,
            side=request.side,
            price=request.price,
            quantity=request.quantity,
            filled_quantity=ZERO,
            status=OrderStatus.NEW,
            order_type=request.order_type,
            created_timestamp_ms=ts,
            updated_timestamp_ms=ts,
        )
        entry = _BookEntry(order=order, arrival_seq=next(self._arrival_seq))
        self._orders[order.order_id] = entry

        # Acknowledge acceptance into OPEN state before matching
        self._transition(order, OrderStatus.OPEN, ts)
        reports: list[ExecutionReport] = [self._make_report(order, timestamp_ms=ts)]

        # 1. Match against opposing resting engine orders in price-time priority
        opposing_side = Side.SELL if order.side == Side.BUY else Side.BUY
        for resting_entry in self._sorted_resting_side(opposing_side):
            if order.remaining_quantity == ZERO:
                break
            resting = resting_entry.order
            crosses = (
                order.price >= resting.price
                if order.side == Side.BUY
                else order.price <= resting.price
            )
            if not crosses:
                break
            match_qty = min(order.remaining_quantity, resting.remaining_quantity)
            exec_px = resting.price
            # Resting maker report first, then incoming taker report
            reports.append(
                self._apply_fill_to_order(
                    resting, exec_px, match_qty, is_maker=True, timestamp_ms=ts
                )
            )
            reports.append(
                self._apply_fill_to_order(
                    order, exec_px, match_qty, is_maker=False, timestamp_ms=ts
                )
            )

        # 2. Match remaining quantity if marketable against observed public book levels
        if order.remaining_quantity > ZERO:
            reports.extend(self._match_against_public_book(order, is_maker=False, timestamp_ms=ts))

        return reports

    def _match_against_public_book(
        self, order: Order, is_maker: bool, timestamp_ms: int
    ) -> list[ExecutionReport]:
        reports: list[ExecutionReport] = []
        if order.side == Side.BUY and self._public_asks:
            for ask_lvl in self._public_asks:
                if order.remaining_quantity == ZERO or order.price < ask_lvl.price:
                    break
                fill_qty = min(order.remaining_quantity, ask_lvl.quantity)
                if fill_qty > ZERO:
                    exec_px = order.price if is_maker else ask_lvl.price
                    reports.append(
                        self._apply_fill_to_order(
                            order, exec_px, fill_qty, is_maker=is_maker, timestamp_ms=timestamp_ms
                        )
                    )
        elif order.side == Side.SELL and self._public_bids:
            for bid_lvl in self._public_bids:
                if order.remaining_quantity == ZERO or order.price > bid_lvl.price:
                    break
                fill_qty = min(order.remaining_quantity, bid_lvl.quantity)
                if fill_qty > ZERO:
                    exec_px = order.price if is_maker else bid_lvl.price
                    reports.append(
                        self._apply_fill_to_order(
                            order, exec_px, fill_qty, is_maker=is_maker, timestamp_ms=timestamp_ms
                        )
                    )
        return reports

    def cancel_order(self, order_id: str, timestamp_ms: int, reason: str = "") -> ExecutionReport:
        """Cancel an active order atomically. Terminal orders return current state without fill."""
        entry = self._orders.get(order_id)
        if entry is None:
            raise KeyError(f"Unknown order_id: {order_id!r}")
        order = entry.order
        if order.status in TERMINAL_ORDER_STATUSES:
            return self._make_report(
                order, timestamp_ms=timestamp_ms, reason=f"already_terminal:{order.status.value}"
            )
        self._transition(order, OrderStatus.CANCELLED, timestamp_ms)
        return self._make_report(order, timestamp_ms=timestamp_ms, reason=reason or "cancelled")

    def modify_order(
        self,
        order_id: str,
        new_price: Decimal,
        new_quantity: Decimal,
        timestamp_ms: int,
    ) -> list[ExecutionReport]:
        """Modify an open order's price/quantity safely with standard priority semantics.

        * Decreasing total quantity at the **same price** preserves queue priority.
        * Changing price or increasing quantity assigns a fresh arrival sequence.
        """
        entry = self._orders.get(order_id)
        if entry is None:
            raise KeyError(f"Unknown order_id: {order_id!r}")
        order = entry.order
        if order.status in TERMINAL_ORDER_STATUSES:
            return [
                self._make_report(
                    order,
                    timestamp_ms=timestamp_ms,
                    reason=f"cannot_modify_terminal:{order.status.value}",
                )
            ]
        if new_price <= ZERO or new_price % self.config.tick_size != ZERO:
            return [
                self._make_report(
                    order, timestamp_ms=timestamp_ms, reason=f"invalid_new_price:{new_price}"
                )
            ]
        if new_quantity <= order.filled_quantity or new_quantity % self.config.lot_size != ZERO:
            return [
                self._make_report(
                    order,
                    timestamp_ms=timestamp_ms,
                    reason=f"invalid_new_quantity:{new_quantity}<=filled:{order.filled_quantity}",
                )
            ]

        loses_priority = (new_price != order.price) or (new_quantity > order.quantity)
        order.price = new_price
        order.quantity = new_quantity
        order.updated_timestamp_ms = timestamp_ms
        if loses_priority:
            entry.arrival_seq = next(self._arrival_seq)

        reports = [self._make_report(order, timestamp_ms=timestamp_ms, reason="modified")]
        if order.remaining_quantity > ZERO:
            reports.extend(
                self._match_against_public_book(order, is_maker=False, timestamp_ms=timestamp_ms)
            )
        return reports

    def on_market_event(self, event: MarketEvent) -> list[ExecutionReport]:
        """Advance exchange market state and match resting orders deterministically."""
        if event.symbol != self.symbol:
            return []

        ts = event.event_timestamp_ms
        reports: list[ExecutionReport] = []

        if event.event_type in (MarketEventType.SNAPSHOT, MarketEventType.BOOK_UPDATE):
            self._public_bids = event.bids
            self._public_asks = event.asks

            # Resting bids crossed by incoming lower public asks fill passively at resting limit
            if self._public_asks:
                avail_asks = [[lvl.price, lvl.quantity] for lvl in self._public_asks]
                for entry in self._sorted_resting_side(Side.BUY):
                    order = entry.order
                    for ask_pair in avail_asks:
                        ask_px, ask_rem = ask_pair[0], ask_pair[1]
                        if order.remaining_quantity == ZERO or order.price < ask_px:
                            break
                        if ask_rem <= ZERO:
                            continue
                        fill_qty = min(order.remaining_quantity, ask_rem)
                        ask_pair[1] -= fill_qty
                        reports.append(
                            self._apply_fill_to_order(
                                order, order.price, fill_qty, is_maker=True, timestamp_ms=ts
                            )
                        )

            # Resting asks crossed by incoming higher public bids fill passively at resting limit
            if self._public_bids:
                avail_bids = [[lvl.price, lvl.quantity] for lvl in self._public_bids]
                for entry in self._sorted_resting_side(Side.SELL):
                    order = entry.order
                    for bid_pair in avail_bids:
                        bid_px, bid_rem = bid_pair[0], bid_pair[1]
                        if order.remaining_quantity == ZERO or order.price > bid_px:
                            break
                        if bid_rem <= ZERO:
                            continue
                        fill_qty = min(order.remaining_quantity, bid_rem)
                        bid_pair[1] -= fill_qty
                        reports.append(
                            self._apply_fill_to_order(
                                order, order.price, fill_qty, is_maker=True, timestamp_ms=ts
                            )
                        )

        elif event.event_type == MarketEventType.TRADE and event.trade is not None:
            trade = event.trade
            remaining_trade_qty = trade.quantity

            if trade.aggressor_side == Side.SELL:
                # Aggressive seller hits resting BUY orders with bid_price >= trade.price
                for entry in self._sorted_resting_side(Side.BUY):
                    if remaining_trade_qty <= ZERO:
                        break
                    order = entry.order
                    if order.price < trade.price:
                        break
                    fill_qty = min(order.remaining_quantity, remaining_trade_qty)
                    remaining_trade_qty -= fill_qty
                    reports.append(
                        self._apply_fill_to_order(
                            order, order.price, fill_qty, is_maker=True, timestamp_ms=ts
                        )
                    )
            else:
                # Aggressive buyer lifts resting SELL orders with ask_price <= trade.price
                for entry in self._sorted_resting_side(Side.SELL):
                    if remaining_trade_qty <= ZERO:
                        break
                    order = entry.order
                    if order.price > trade.price:
                        break
                    fill_qty = min(order.remaining_quantity, remaining_trade_qty)
                    remaining_trade_qty -= fill_qty
                    reports.append(
                        self._apply_fill_to_order(
                            order, order.price, fill_qty, is_maker=True, timestamp_ms=ts
                        )
                    )

        return reports
