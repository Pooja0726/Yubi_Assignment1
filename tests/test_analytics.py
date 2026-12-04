"""Phase 6 analytics & strategy-comparison tests."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import pytest

from aegismm.analytics.backtest import (
    BacktestEngine,
    save_benchmark_reports,
    summarize_by_agent,
)
from aegismm.analytics.metrics import compute_sharpe_ratio
from aegismm.analytics.pnl import PnLRecorder
from aegismm.config import AegisMMConfig
from aegismm.models import FillEvent, PnLSnapshot, ScenarioType, Side
from aegismm.risk.inventory import InventoryTracker


def test_pnl_recorder_and_sharpe_ratio_calculations() -> None:
    tracker = InventoryTracker("YUBI-PERP")
    recorder = PnLRecorder()

    tracker.apply_fill(
        FillEvent(
            execution_id="s1",
            order_id="o1",
            client_order_id="c1",
            symbol="YUBI-PERP",
            side=Side.BUY,
            fill_price=Decimal("100.00"),
            fill_quantity=Decimal("5"),
            fee=Decimal("0.25"),
            timestamp_ms=1_000,
        )
    )
    snap1 = recorder.record(1_000, tracker, Decimal("100.00"))
    assert snap1.net_pnl == Decimal("-0.25")

    tracker.apply_fill(
        FillEvent(
            execution_id="s2",
            order_id="o2",
            client_order_id="c2",
            symbol="YUBI-PERP",
            side=Side.SELL,
            fill_price=Decimal("100.20"),
            fill_quantity=Decimal("5"),
            fee=Decimal("0.25"),
            timestamp_ms=2_000,
        )
    )
    snap2 = recorder.record(2_000, tracker, Decimal("100.10"))
    # Gross spread = 5 * 0.20 = 1.00; fees = 0.50 -> net_pnl = +0.50 (never confuse gross vs net!)
    assert snap2.total_fees == Decimal("0.50")
    assert snap2.realized_pnl == Decimal("0.50")
    assert snap2.unrealized_pnl == Decimal("0")
    assert snap2.net_pnl == Decimal("0.50")

    # Zero-variance equity curve returns Sharpe == 0.0 safely
    flat_snaps = [
        PnLSnapshot(
            timestamp_ms=i * 1_000,
            mid_price=Decimal("100"),
            inventory=Decimal("0"),
            cash=Decimal("10"),
            realized_pnl=Decimal("10"),
            unrealized_pnl=Decimal("0"),
            total_fees=Decimal("0"),
            net_pnl=Decimal("10"),
        )
        for i in range(5)
    ]
    assert compute_sharpe_ratio(flat_snaps) == 0.0

    # Strictly rising noisy equity curve produces positive Sharpe
    up_vals = [Decimal("0"), Decimal("1.2"), Decimal("2.0"), Decimal("3.5"), Decimal("4.4")]
    up_snaps = [
        PnLSnapshot(
            timestamp_ms=i * 1_000,
            mid_price=Decimal("100"),
            inventory=Decimal("0"),
            cash=v,
            realized_pnl=v,
            unrealized_pnl=Decimal("0"),
            total_fees=Decimal("0"),
            net_pnl=v,
        )
        for i, v in enumerate(up_vals)
    ]
    assert compute_sharpe_ratio(up_snaps) > 0.0


def test_strategy_comparison_determinism_and_report_export(tmp_path: Path) -> None:
    cfg = AegisMMConfig()
    engine = BacktestEngine(cfg)

    run_a = engine.run_suite(
        scenarios=[ScenarioType.NORMAL, ScenarioType.BULLISH],
        seeds=[42],
        num_steps=150,
    )
    run_b = engine.run_suite(
        scenarios=[ScenarioType.NORMAL, ScenarioType.BULLISH],
        seeds=[42],
        num_steps=150,
    )
    assert len(run_a) == 6  # 2 scenarios * 1 seed * 3 agents

    # Deterministic trading metrics across repeated runs
    for ma, mb in zip(run_a, run_b, strict=True):
        assert ma.agent_name == mb.agent_name
        assert ma.net_pnl == pytest.approx(mb.net_pnl)
        assert ma.realized_pnl == pytest.approx(mb.realized_pnl)
        assert ma.unrealized_pnl == pytest.approx(mb.unrealized_pnl)
        assert ma.total_fees == pytest.approx(mb.total_fees)
        assert ma.fill_count == mb.fill_count
        assert ma.max_drawdown == pytest.approx(mb.max_drawdown)
        assert ma.events_processed == mb.events_processed
        assert ma.gross_realized_pnl == pytest.approx(ma.realized_pnl + ma.total_fees)
        assert 0.0 <= ma.event_latency_p50_us <= ma.event_latency_p95_us <= ma.event_latency_p99_us
        assert 0.0 <= ma.quote_latency_p50_us <= ma.quote_latency_p95_us <= ma.quote_latency_p99_us
        assert ma.events_per_second > 0.0

    csv_path, json_path = save_benchmark_reports(run_a, tmp_path / "reports")
    assert csv_path.is_file()
    assert json_path.is_file()

    summary = summarize_by_agent(run_a)
    assert [row["agent_name"] for row in summary] == [
        "fixed_spread",
        "basic_avellaneda_stoikov",
        "aegismm_adaptive",
    ]

    parsed_json = json.loads(json_path.read_text(encoding="utf-8"))
    assert parsed_json["total_runs"] == 6
    assert len(parsed_json["agent_summary"]) == 3
