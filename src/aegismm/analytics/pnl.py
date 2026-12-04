"""Mark-to-market P&L and inventory time-series recorder.

Mark-to-market (MtM) convention
-------------------------------
1. Open positions are marked to the contemporaneous validated order-book
   mid-price ``M_t = (best_bid_t + best_ask_t) / 2`` in exact ``Decimal``
   arithmetic via ``InventoryTracker.snapshot_pnl``.
2. **Net profitability vs gross spread revenue**:
   * ``gross_realized_pnl = realized_pnl + total_fees`` reflects closed trade
     margins before exchange fees.
   * ``realized_pnl`` deducts all maker/taker fees incurred.
   * ``unrealized_pnl = inventory * M_t - signed_cost_basis`` values open
     inventory at ``M_t``, capturing adverse inventory drift immediately.
   * ``net_pnl = cash + inventory * M_t == realized_pnl + unrealized_pnl`` is
     the true bottom-line net profitability used for Sharpe ratio and drawdown.
"""

from __future__ import annotations

from decimal import Decimal

from aegismm.models import PnLSnapshot
from aegismm.risk.inventory import InventoryTracker


class PnLRecorder:
    """Chronological recorder for mark-to-market P&L and inventory series."""

    def __init__(self) -> None:
        self._snapshots: list[PnLSnapshot] = []

    @property
    def snapshots(self) -> list[PnLSnapshot]:
        return list(self._snapshots)

    @property
    def latest(self) -> PnLSnapshot | None:
        return self._snapshots[-1] if self._snapshots else None

    def record(
        self,
        timestamp_ms: int,
        inventory_tracker: InventoryTracker,
        mid_price: Decimal,
    ) -> PnLSnapshot:
        """Capture and append a mark-to-market ``PnLSnapshot`` at ``timestamp_ms``."""
        snap = inventory_tracker.snapshot_pnl(timestamp_ms=timestamp_ms, mid_price=mid_price)
        self._snapshots.append(snap)
        return snap
