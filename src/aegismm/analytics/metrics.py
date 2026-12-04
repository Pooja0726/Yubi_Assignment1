"""Empirical trading performance, inventory, adverse-selection, and latency metrics."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict

from aegismm.analytics.markout import MarkoutTracker
from aegismm.models import FillEvent, PnLSnapshot

# Session normalization constant: Sharpe is computed on 1-second resampled MtM P&L
# increments and scaled to a 1-hour (3,600-second) live market-making session
# (Lo, 2002; avoids spurious 10^4x sub-second tick-count inflation).
SESSION_SECONDS = 3_600.0


class PerformanceMetrics(BaseModel):
    """Comprehensive empirical evaluation metrics for a single agent run."""

    model_config = ConfigDict(frozen=True)

    agent_name: str
    scenario: str
    seed: int

    # Profitability & drawdown (mark-to-market at mid-price, net of fees)
    gross_realized_pnl: float
    realized_pnl: float
    unrealized_pnl: float
    total_fees: float
    net_pnl: float
    sharpe_ratio: float
    max_drawdown: float

    # Execution & order lifecycle
    orders_submitted: int
    orders_rejected: int
    orders_cancelled: int
    risk_vetoes: int
    fill_count: int
    fill_rate: float
    filled_quantity_ratio: float
    order_rejection_rate: float

    # Inventory behavior
    final_inventory: float
    average_inventory: float
    average_abs_inventory: float
    max_inventory: float
    inventory_variance: float

    # Adverse selection & quoting width
    adverse_selection_markout_per_unit: float
    adverse_selection_markout_bps: float
    adverse_fill_ratio: float
    mean_quote_spread: float
    mean_quote_spread_bps: float

    # Latency (microseconds) & throughput
    events_processed: int
    wall_time_seconds: float
    events_per_second: float
    event_latency_mean_us: float
    event_latency_p50_us: float
    event_latency_p95_us: float
    event_latency_p99_us: float
    quote_latency_mean_us: float
    quote_latency_p50_us: float
    quote_latency_p95_us: float
    quote_latency_p99_us: float


def _latency_percentiles_us(samples_ns: Sequence[int]) -> tuple[float, float, float, float]:
    if not samples_ns:
        return 0.0, 0.0, 0.0, 0.0
    arr_us = np.asarray(samples_ns, dtype=float) / 1_000.0
    mean_us = float(np.mean(arr_us))
    p50, p95, p99 = np.percentile(arr_us, [50.0, 95.0, 99.0])
    return mean_us, float(p50), float(p95), float(p99)


def compute_sharpe_ratio(snapshots: Sequence[PnLSnapshot]) -> float:
    """Compute 1-hour session Sharpe ratio from 1-second resampled net P&L increments."""
    if len(snapshots) < 3:
        return 0.0

    # Resample to 1-second buckets (last mark-to-market snapshot per 1,000ms bucket)
    buckets: dict[int, float] = {}
    t0 = snapshots[0].timestamp_ms
    for snap in snapshots:
        sec_idx = (snap.timestamp_ms - t0) // 1_000
        buckets[sec_idx] = float(snap.net_pnl)

    series = (
        np.asarray([buckets[k] for k in sorted(buckets)], dtype=float)
        if len(buckets) >= 3
        else np.asarray([float(s.net_pnl) for s in snapshots], dtype=float)
    )
    pnl_diffs = np.diff(series)
    if len(pnl_diffs) < 2:
        return 0.0

    std = float(np.std(pnl_diffs, ddof=1))
    if std <= 1e-12 or not math.isfinite(std):
        return 0.0

    mean_diff = float(np.mean(pnl_diffs))
    elapsed_s = max(1.0, (snapshots[-1].timestamp_ms - snapshots[0].timestamp_ms) / 1_000.0)
    bucket_seconds = elapsed_s / len(pnl_diffs)
    buckets_per_session = SESSION_SECONDS / max(1e-6, bucket_seconds)
    return float((mean_diff / std) * math.sqrt(buckets_per_session))


def compute_performance_metrics(
    *,
    agent_name: str,
    scenario: str,
    seed: int,
    snapshots: Sequence[PnLSnapshot],
    fills: Sequence[FillEvent],
    markout_tracker: MarkoutTracker,
    orders_submitted: int,
    orders_rejected: int,
    orders_cancelled: int,
    risk_vetoes: int,
    submitted_quantity: float,
    filled_quantity: float,
    quote_spreads: Sequence[float],
    quote_spreads_bps: Sequence[float],
    event_latencies_ns: Sequence[int],
    quote_latencies_ns: Sequence[int],
    events_processed: int,
    wall_time_seconds: float,
) -> PerformanceMetrics:
    """Aggregate empirical ``PerformanceMetrics`` from recorded run telemetry."""
    if snapshots:
        last = snapshots[-1]
        realized = float(last.realized_pnl)
        unrealized = float(last.unrealized_pnl)
        fees = float(last.total_fees)
        net = float(last.net_pnl)
        max_dd = float(max(s.drawdown for s in snapshots))
        inv_arr = np.asarray([float(s.inventory) for s in snapshots], dtype=float)
        final_inv = float(last.inventory)
        avg_inv = float(np.mean(inv_arr))
        avg_abs_inv = float(np.mean(np.abs(inv_arr)))
        max_inv = float(np.max(np.abs(inv_arr)))
        inv_var = float(np.var(inv_arr))
    else:
        realized = unrealized = fees = net = max_dd = 0.0
        final_inv = avg_inv = avg_abs_inv = max_inv = inv_var = 0.0

    gross_realized = realized + fees
    sharpe = compute_sharpe_ratio(snapshots)

    filled_order_ids = {f.order_id for f in fills}
    fill_rate = (len(filled_order_ids) / orders_submitted) if orders_submitted > 0 else 0.0
    filled_qty_ratio = (filled_quantity / submitted_quantity) if submitted_quantity > 0.0 else 0.0
    rejection_rate = (orders_rejected / orders_submitted) if orders_submitted > 0 else 0.0

    m_summary = markout_tracker.summary_by_horizon().get(markout_tracker.primary_horizon_ms, {})
    markout_unit = float(m_summary.get("mean_markout_per_unit", 0.0))
    markout_bps = float(m_summary.get("mean_markout_bps", 0.0))
    adv_ratio = float(m_summary.get("adverse_fill_ratio", 0.0))

    mean_sp = float(np.mean(quote_spreads)) if quote_spreads else 0.0
    mean_sp_bps = float(np.mean(quote_spreads_bps)) if quote_spreads_bps else 0.0

    ev_mean, ev_p50, ev_p95, ev_p99 = _latency_percentiles_us(event_latencies_ns)
    qt_mean, qt_p50, qt_p95, qt_p99 = _latency_percentiles_us(quote_latencies_ns)
    eps = (events_processed / wall_time_seconds) if wall_time_seconds > 0.0 else 0.0

    return PerformanceMetrics(
        agent_name=agent_name,
        scenario=scenario,
        seed=seed,
        gross_realized_pnl=gross_realized,
        realized_pnl=realized,
        unrealized_pnl=unrealized,
        total_fees=fees,
        net_pnl=net,
        sharpe_ratio=sharpe,
        max_drawdown=max_dd,
        orders_submitted=orders_submitted,
        orders_rejected=orders_rejected,
        orders_cancelled=orders_cancelled,
        risk_vetoes=risk_vetoes,
        fill_count=len(fills),
        fill_rate=fill_rate,
        filled_quantity_ratio=filled_qty_ratio,
        order_rejection_rate=rejection_rate,
        final_inventory=final_inv,
        average_inventory=avg_inv,
        average_abs_inventory=avg_abs_inv,
        max_inventory=max_inv,
        inventory_variance=inv_var,
        adverse_selection_markout_per_unit=markout_unit,
        adverse_selection_markout_bps=markout_bps,
        adverse_fill_ratio=adv_ratio,
        mean_quote_spread=mean_sp,
        mean_quote_spread_bps=mean_sp_bps,
        events_processed=events_processed,
        wall_time_seconds=wall_time_seconds,
        events_per_second=eps,
        event_latency_mean_us=ev_mean,
        event_latency_p50_us=ev_p50,
        event_latency_p95_us=ev_p95,
        event_latency_p99_us=ev_p99,
        quote_latency_mean_us=qt_mean,
        quote_latency_p50_us=qt_p50,
        quote_latency_p95_us=qt_p95,
        quote_latency_p99_us=qt_p99,
    )
