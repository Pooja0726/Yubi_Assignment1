"""Post-execution adverse-selection markout measurement across multiple horizons.

Markout conventions
-------------------
For a passive market-maker fill at price ``p_fill`` executed at ``t_fill`` and
evaluated against the future mid-price ``m_{t_fill + h}`` at horizon ``h > 0``:

* **Buy fill** (market maker bought from an aggressive seller)::

      markout_per_unit = future_mid_price - fill_price

* **Sell fill** (market maker sold to an aggressive buyer)::

      markout_per_unit = fill_price - future_mid_price

Negative markout indicates **adverse selection**: the market moved against the
market maker's newly acquired inventory after the fill.

Strict causality
----------------
Pending markouts are resolved **only** when an observed market timestamp reaches
``timestamp_ms >= fill.timestamp_ms + horizon_ms``. Consequently, feeding online
resolved markouts back into ``ToxicityDetector`` uses strictly past fills whose
evaluation window has already completed, never future prices.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from aegismm.models import FillEvent, MarkoutObservation, Side


@dataclass(frozen=True, slots=True)
class _PendingMarkout:
    fill: FillEvent
    horizon_ms: int
    target_timestamp_ms: int


def compute_markout_per_unit(side: Side, fill_price: float, future_mid_price: float) -> float:
    """Calculate signed per-unit markout for a buy or sell fill."""
    if side == Side.BUY:
        return future_mid_price - fill_price
    return fill_price - future_mid_price


class MarkoutTracker:
    """Tracks multi-horizon post-execution markouts causally in event time."""

    def __init__(
        self,
        horizons_ms: tuple[int, ...] = (500, 2_000, 5_000),
        recent_window: int = 20,
    ) -> None:
        if not horizons_ms or any(h <= 0 for h in horizons_ms):
            raise ValueError(f"horizons_ms must be non-empty positive integers, got {horizons_ms}")
        if recent_window < 1:
            raise ValueError(f"recent_window must be >= 1, got {recent_window}")

        self.horizons_ms = tuple(sorted(set(horizons_ms)))
        self.primary_horizon_ms = self.horizons_ms[0]
        self.recent_window = recent_window

        self._pending: deque[_PendingMarkout] = deque()
        self._resolved: list[MarkoutObservation] = []
        self._recent_bps_by_side: dict[Side, deque[float]] = {
            Side.BUY: deque(maxlen=recent_window),
            Side.SELL: deque(maxlen=recent_window),
        }

    @property
    def observations(self) -> list[MarkoutObservation]:
        """All resolved markout observations in chronological resolution order."""
        return list(self._resolved)

    @property
    def pending_count(self) -> int:
        return len(self._pending)

    def record_fill(self, fill: FillEvent) -> None:
        """Register a fill for future multi-horizon markout evaluation."""
        for horizon in self.horizons_ms:
            self._pending.append(
                _PendingMarkout(
                    fill=fill,
                    horizon_ms=horizon,
                    target_timestamp_ms=fill.timestamp_ms + horizon,
                )
            )

    def on_mid_price(self, timestamp_ms: int, mid_price: float) -> list[MarkoutObservation]:
        """Resolve all pending markouts whose target timestamp has been reached."""
        if mid_price <= 0.0:
            raise ValueError(f"mid_price must be > 0, got {mid_price}")
        if not self._pending:
            return []

        newly_resolved: list[MarkoutObservation] = []
        still_pending: deque[_PendingMarkout] = deque()

        while self._pending:
            item = self._pending.popleft()
            if timestamp_ms >= item.target_timestamp_ms:
                fill_px = float(item.fill.fill_price)
                fill_qty = float(item.fill.fill_quantity)
                per_unit = compute_markout_per_unit(item.fill.side, fill_px, mid_price)
                obs = MarkoutObservation(
                    execution_id=item.fill.execution_id,
                    side=item.fill.side,
                    fill_price=fill_px,
                    fill_quantity=fill_qty,
                    fill_timestamp_ms=item.fill.timestamp_ms,
                    horizon_ms=item.horizon_ms,
                    future_mid_price=mid_price,
                    markout_per_unit=per_unit,
                    markout_total=per_unit * fill_qty,
                )
                self._resolved.append(obs)
                newly_resolved.append(obs)

                if item.horizon_ms == self.primary_horizon_ms and fill_px > 0.0:
                    markout_bps = (per_unit / fill_px) * 10_000.0
                    self._recent_bps_by_side[item.fill.side].append(markout_bps)
            else:
                still_pending.append(item)

        self._pending = still_pending
        return newly_resolved

    def recent_adverse_markout_bps(self, side: Side) -> float:
        """Return positive adverse-selection magnitude (bps) when recent fills lost money.

        For ``side == Side.BUY`` (resting bid fills), if the mean recent markout is
        ``-4.2 bps``, this returns ``+4.2``. If mean recent markout is positive
        (favorable), returns ``0.0``.
        """
        window = self._recent_bps_by_side[side]
        if not window:
            return 0.0
        mean_bps = float(np.mean(window))
        return max(0.0, -mean_bps)

    def summary_by_horizon(self) -> dict[int, dict[str, float]]:
        """Aggregate mean per-unit markout, bps, and adverse fill fraction per horizon."""
        result: dict[int, dict[str, float]] = {}
        for horizon in self.horizons_ms:
            subset = [o for o in self._resolved if o.horizon_ms == horizon]
            if not subset:
                result[horizon] = {
                    "count": 0.0,
                    "mean_markout_per_unit": 0.0,
                    "mean_markout_bps": 0.0,
                    "total_markout": 0.0,
                    "adverse_fill_ratio": 0.0,
                }
                continue
            per_unit_arr = np.asarray([o.markout_per_unit for o in subset], dtype=float)
            bps_arr = np.asarray(
                [(o.markout_per_unit / o.fill_price) * 10_000.0 for o in subset], dtype=float
            )
            adverse_ratio = float(np.mean(per_unit_arr < 0.0))
            result[horizon] = {
                "count": float(len(subset)),
                "mean_markout_per_unit": float(np.mean(per_unit_arr)),
                "mean_markout_bps": float(np.mean(bps_arr)),
                "total_markout": float(sum(o.markout_total for o in subset)),
                "adverse_fill_ratio": adverse_ratio,
            }
        return result
