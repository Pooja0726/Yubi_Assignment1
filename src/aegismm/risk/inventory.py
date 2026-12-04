"""Deterministic Decimal inventory, cash, exposure, and cost-basis accounting.

Core invariants
---------------
1. **Execution idempotency**:
   Every ``FillEvent.execution_id`` affects inventory, cash, and P&L **at most once**.
   Duplicate execution deliveries return ``False`` with zero state mutation.
2. **Exact accounting identity**:
   Open position cost is tracked via ``_signed_cost_basis`` (quantized to 8 decimal
   places only on proportional partial closes, and exact ``ZERO`` when flat), with
   ``realized_pnl = cash + _signed_cost_basis`` and
   ``unrealized_pnl(M) = inventory * M - _signed_cost_basis``. Consequently, at any
   positive mark price ``M``, exact ``Decimal`` arithmetic satisfies::

       realized_pnl + unrealized_pnl(M) == cash + inventory * M

   without repeating-fraction drift (e.g., dividing by 21 or 3).
3. **Conservative active exposure**:
   ``sync_open_orders`` includes ``remaining_quantity`` of all active orders
   (``NEW``, ``OPEN``, ``PARTIALLY_FILLED``, and ``PENDING_CANCEL``) in
   ``outstanding_buy_qty`` and ``outstanding_sell_qty``.
"""

from __future__ import annotations

from collections.abc import Iterable
from decimal import ROUND_HALF_UP, Decimal

from aegismm.models import FillEvent, InventoryState, Order, PnLSnapshot, Side

ZERO = Decimal("0")
BASIS_QUANT = Decimal("0.00000001")


class InventoryTracker:
    """Single-symbol deterministic position, cash, and open-exposure ledger."""

    def __init__(self, symbol: str = "YUBI-PERP") -> None:
        if not symbol:
            raise ValueError("symbol must be non-empty")
        self.symbol = symbol
        self._inventory: Decimal = ZERO
        self._cash: Decimal = ZERO
        self._signed_cost_basis: Decimal = ZERO
        self._realized_pnl: Decimal = ZERO
        self._total_fees: Decimal = ZERO
        self._outstanding_buy_qty: Decimal = ZERO
        self._outstanding_sell_qty: Decimal = ZERO
        self._open_order_count: int = 0
        self._processed_execution_ids: set[str] = set()
        self._peak_net_pnl: Decimal = ZERO
        self._max_drawdown: Decimal = ZERO

    @property
    def inventory(self) -> Decimal:
        return self._inventory

    @property
    def cash(self) -> Decimal:
        return self._cash

    @property
    def avg_entry_price(self) -> Decimal:
        if self._inventory == ZERO:
            return ZERO
        return (abs(self._signed_cost_basis) / abs(self._inventory)).quantize(
            BASIS_QUANT, rounding=ROUND_HALF_UP
        )

    @property
    def realized_pnl(self) -> Decimal:
        return self._realized_pnl

    @property
    def total_fees(self) -> Decimal:
        return self._total_fees

    @property
    def max_drawdown(self) -> Decimal:
        return self._max_drawdown

    def has_processed_execution(self, execution_id: str) -> bool:
        return execution_id in self._processed_execution_ids

    def apply_fill(self, fill: FillEvent) -> bool:
        """Apply a fill atomically. Returns False if ``execution_id`` was already processed."""
        if fill.symbol != self.symbol:
            raise ValueError(f"Fill symbol {fill.symbol!r} != tracker symbol {self.symbol!r}")
        if fill.fee < ZERO or not fill.fee.is_finite():
            raise ValueError(f"Fill fee must be finite and >= 0, got {fill.fee}")
        if fill.execution_id in self._processed_execution_ids:
            return False

        self._processed_execution_ids.add(fill.execution_id)
        price = fill.fill_price
        qty = fill.fill_quantity
        fee = fill.fee
        signed_qty = qty if fill.side == Side.BUY else -qty

        if fill.side == Side.BUY:
            self._cash -= price * qty + fee
        else:
            self._cash += price * qty - fee
        self._total_fees += fee

        cur_inv = self._inventory
        new_inv = cur_inv + signed_qty

        if cur_inv == ZERO or (cur_inv > ZERO and signed_qty > ZERO) or (
            cur_inv < ZERO and signed_qty < ZERO
        ):
            # Opening from flat or increasing position in the same direction (exact)
            self._signed_cost_basis += signed_qty * price
        elif new_inv == ZERO:
            # Position closed completely flat (exact)
            self._signed_cost_basis = ZERO
        elif (cur_inv > ZERO and new_inv < ZERO) or (cur_inv < ZERO and new_inv > ZERO):
            # Flipped sign through zero: remaining new_inv opened at fill price (exact)
            self._signed_cost_basis = new_inv * price
        else:
            # Partial reduction without sign flip: scale cost basis proportionally
            self._signed_cost_basis = (
                (self._signed_cost_basis * new_inv) / cur_inv
            ).quantize(BASIS_QUANT, rounding=ROUND_HALF_UP)

        self._inventory = new_inv
        self._realized_pnl = self._cash + self._signed_cost_basis
        return True

    def sync_open_orders(self, orders: Iterable[Order]) -> None:
        """Recompute active buy/sell exposure from canonical order states."""
        buy_rem = ZERO
        sell_rem = ZERO
        active_count = 0
        for order in orders:
            if order.symbol != self.symbol:
                continue
            if order.is_active and order.remaining_quantity > ZERO:
                active_count += 1
                if order.side == Side.BUY:
                    buy_rem += order.remaining_quantity
                else:
                    sell_rem += order.remaining_quantity

        self._outstanding_buy_qty = buy_rem
        self._outstanding_sell_qty = sell_rem
        self._open_order_count = active_count

    def unrealized_pnl(self, mark_price: Decimal) -> Decimal:
        """Compute mark-to-market unrealized P&L on open inventory."""
        if not mark_price.is_finite() or mark_price <= ZERO:
            raise ValueError(f"mark_price must be finite and > 0, got {mark_price}")
        if self._inventory == ZERO:
            return ZERO
        return self._inventory * mark_price - self._signed_cost_basis

    def net_pnl(self, mark_price: Decimal) -> Decimal:
        """Compute net mark-to-market P&L after fees (``cash + inventory * mark_price``)."""
        if not mark_price.is_finite() or mark_price <= ZERO:
            raise ValueError(f"mark_price must be finite and > 0, got {mark_price}")
        return self._cash + self._inventory * mark_price

    def snapshot_pnl(self, timestamp_ms: int, mid_price: Decimal) -> PnLSnapshot:
        """Record mark-to-market P&L and update peak-to-trough drawdown."""
        unrealized = self.unrealized_pnl(mid_price)
        net = self.net_pnl(mid_price)
        if net > self._peak_net_pnl:
            self._peak_net_pnl = net
        drawdown = max(ZERO, self._peak_net_pnl - net)
        if drawdown > self._max_drawdown:
            self._max_drawdown = drawdown

        return PnLSnapshot(
            timestamp_ms=timestamp_ms,
            mid_price=mid_price,
            inventory=self._inventory,
            cash=self._cash,
            realized_pnl=self._realized_pnl,
            unrealized_pnl=unrealized,
            total_fees=self._total_fees,
            net_pnl=net,
            drawdown=drawdown,
        )

    def state(self) -> InventoryState:
        """Return an immutable ``InventoryState`` snapshot for strategy and risk checks."""
        return InventoryState(
            symbol=self.symbol,
            inventory=self._inventory,
            cash=self._cash,
            avg_entry_price=self.avg_entry_price,
            realized_pnl=self._realized_pnl,
            total_fees=self._total_fees,
            outstanding_buy_qty=self._outstanding_buy_qty,
            outstanding_sell_qty=self._outstanding_sell_qty,
            open_order_count=self._open_order_count,
            processed_execution_count=len(self._processed_execution_ids),
        )
