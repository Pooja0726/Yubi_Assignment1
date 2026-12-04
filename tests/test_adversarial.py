"""Phase 6 adversarial scenario tests: crash, spike, extreme vol, toxic flow, and outages."""

from __future__ import annotations

import pytest

from aegismm.analytics.backtest import BacktestEngine
from aegismm.config import AegisMMConfig
from aegismm.models import ScenarioType


def _by_agent(metrics_list: list) -> dict[str, object]:
    return {m.agent_name: m for m in metrics_list}


def test_sudden_market_crash_survival_and_invariants() -> None:
    cfg = AegisMMConfig()
    engine = BacktestEngine(cfg)
    results = engine.run_scenario(ScenarioType.SUDDEN_CRASH, seed=42, num_steps=250)
    by_name = _by_agent(results)

    fixed = by_name["fixed_spread"]
    adaptive = by_name["aegismm_adaptive"]

    for m in results:
        assert m.max_inventory <= float(cfg.risk.max_long_inventory)
        assert m.events_processed > 200

    # Adaptive strategy widens quotes under crash volatility/toxicity vs fixed baseline
    assert adaptive.mean_quote_spread_bps > fixed.mean_quote_spread_bps


def test_sudden_market_spike_survival_and_invariants() -> None:
    cfg = AegisMMConfig()
    engine = BacktestEngine(cfg)
    results = engine.run_scenario(ScenarioType.SUDDEN_SPIKE, seed=42, num_steps=250)
    by_name = _by_agent(results)

    fixed = by_name["fixed_spread"]
    adaptive = by_name["aegismm_adaptive"]

    for m in results:
        assert m.max_inventory <= float(cfg.risk.max_short_inventory)
        assert m.events_processed > 200

    assert adaptive.mean_quote_spread_bps > fixed.mean_quote_spread_bps


def test_extreme_volatility_spread_adaptation() -> None:
    cfg = AegisMMConfig()
    engine = BacktestEngine(cfg)

    norm_res = _by_agent(engine.run_scenario(ScenarioType.NORMAL, seed=19, num_steps=250))
    hivol_res = _by_agent(engine.run_scenario(ScenarioType.HIGH_VOLATILITY, seed=19, num_steps=250))

    # Agent B (AS) and Agent C (Adaptive) widen spread in high volatility; Agent A does not
    assert (
        hivol_res["basic_avellaneda_stoikov"].mean_quote_spread
        > norm_res["basic_avellaneda_stoikov"].mean_quote_spread
    )
    assert (
        hivol_res["aegismm_adaptive"].mean_quote_spread
        > norm_res["aegismm_adaptive"].mean_quote_spread
    )
    assert hivol_res["fixed_spread"].mean_quote_spread == pytest.approx(
        norm_res["fixed_spread"].mean_quote_spread, abs=0.01
    )


def test_exchange_interruption_and_delayed_data_resilience() -> None:
    cfg = AegisMMConfig()
    engine = BacktestEngine(cfg)

    outage_res = engine.run_scenario(ScenarioType.EXCHANGE_INTERRUPTION, seed=11, num_steps=220)
    for m in outage_res:
        assert m.max_inventory <= float(cfg.risk.max_long_inventory)
        assert m.orders_submitted > 0
        assert m.fill_count >= 0

    delayed_res = engine.run_scenario(ScenarioType.DELAYED_MARKET_DATA, seed=55, num_steps=220)
    for m in delayed_res:
        assert m.max_inventory <= float(cfg.risk.max_long_inventory)
        # Stale events trigger risk vetoes / quote cancellations safely
        assert m.risk_vetoes > 0 or m.orders_cancelled > 0


def test_toxic_order_flow_adverse_selection_mitigation() -> None:
    cfg = AegisMMConfig()
    engine = BacktestEngine(cfg)

    # Evaluate across multiple seeds on toxic order flow
    metrics = engine.run_suite(
        scenarios=[ScenarioType.TOXIC_ORDER_FLOW],
        seeds=[42, 77, 101],
        num_steps=300,
    )
    fixed_runs = [m for m in metrics if m.agent_name == "fixed_spread"]
    adaptive_runs = [m for m in metrics if m.agent_name == "aegismm_adaptive"]

    mean_fixed_dd = sum(m.max_drawdown for m in fixed_runs) / len(fixed_runs)
    mean_adaptive_dd = sum(m.max_drawdown for m in adaptive_runs) / len(adaptive_runs)
    mean_fixed_net = sum(m.net_pnl for m in fixed_runs) / len(fixed_runs)
    mean_adaptive_net = sum(m.net_pnl for m in adaptive_runs) / len(adaptive_runs)

    # Adaptive toxicity gating reduces drawdown or improves net P&L vs naive fixed quoting
    assert (mean_adaptive_dd < mean_fixed_dd) or (mean_adaptive_net > mean_fixed_net)
