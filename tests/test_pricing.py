"""Phase 3 tests: Avellaneda–Stoikov pricing, fair value, quoting, and Hypothesis properties."""

from __future__ import annotations

import math
from decimal import Decimal

import pytest
from hypothesis import given
from hypothesis import strategies as st

from aegismm.config import ExchangeConfig, SimulatorConfig, StrategyConfig
from aegismm.market_data.simulator import MarketSimulator
from aegismm.models import (
    MarketFeatures,
    ScenarioType,
    SideToxicity,
    ToxicityLevel,
    ToxicitySignal,
)
from aegismm.strategy.avellaneda_stoikov import (
    calibrate_from_events,
    compute_continuous_quotes,
    optimal_half_spread,
    reservation_price,
    round_quotes_to_ticks,
)
from aegismm.strategy.fair_value import FairValueEstimator, compute_fair_value
from aegismm.strategy.quoting import (
    AdaptiveQuoter,
    BasicASQuoter,
    FixedSpreadQuoter,
)


def _sample_features(
    *,
    mid: float = 100.00,
    spread: float = 0.04,
    obi: float = 0.0,
    micro: float | None = None,
    momentum: float = 0.0,
    ret_vol: float = 0.0008,
    is_valid: bool = True,
) -> MarketFeatures:
    half = spread / 2.0
    bid = Decimal(f"{mid - half:.2f}")
    ask = Decimal(f"{mid + half:.2f}")
    mp = micro if micro is not None else mid
    return MarketFeatures(
        timestamp_ms=1_700_000_010_000,
        symbol="YUBI-PERP",
        best_bid=bid,
        best_ask=ask,
        best_bid_qty=Decimal("25"),
        best_ask_qty=Decimal("25"),
        mid_price=mid,
        spread=spread,
        spread_bps=spread / mid * 10_000.0,
        order_book_imbalance=obi,
        microprice=mp,
        microprice_deviation=(mp - mid) / mid * 10_000.0,
        momentum=momentum,
        realized_volatility=ret_vol,
        price_volatility=ret_vol * mid,
        trade_flow_imbalance=0.0,
        order_flow_imbalance=0.0,
        normalized_ofi=0.0,
        data_age_ms=0 if is_valid else 3_500,
        is_valid=is_valid,
    )


# ---------------------------------------------------------------------------
# 1. Exact analytical & boundary verification of Avellaneda-Stoikov formulas
# ---------------------------------------------------------------------------


def test_reservation_price_exact_formula_and_inventory_direction() -> None:
    # r = s - q * gamma * sigma^2 * (T - t)
    s = 100.0
    gamma = 0.05
    sigma = 0.10  # $0.10 / sqrt(s) -> sigma^2 = 0.01
    tau = 20.0  # gamma * sigma^2 * tau = 0.05 * 0.01 * 20 = 0.01 per unit q

    assert reservation_price(s, 0.0, gamma, sigma, tau) == pytest.approx(100.0, rel=1e-15)
    assert reservation_price(s, 10.0, gamma, sigma, tau) == pytest.approx(99.90, rel=1e-12)
    assert reservation_price(s, -10.0, gamma, sigma, tau) == pytest.approx(100.10, rel=1e-12)


def test_optimal_half_spread_exact_and_gamma_approaching_zero_limit() -> None:
    gamma = 0.10
    sigma = 0.08
    tau = 25.0
    k = 40.0

    expected = 0.5 * gamma * (sigma**2) * tau + math.log(1.0 + gamma / k) / gamma
    assert optimal_half_spread(gamma, sigma, tau, k) == pytest.approx(expected, rel=1e-13)

    # Exact risk-neutral limit at gamma == 0: delta -> 1 / k
    assert optimal_half_spread(0.0, sigma, tau, k) == pytest.approx(1.0 / k, rel=1e-15)

    # Smoothness across gamma -> 0+ without cancellation or jump
    tiny_gammas = [1e-4, 1e-6, 1e-8, 1e-10, 1e-12, 0.0]
    deltas = [optimal_half_spread(g, sigma, tau, k) for g in tiny_gammas]
    assert abs(deltas[-2] - deltas[-1]) < 1e-11
    for d in deltas:
        assert math.isfinite(d) and d > 0.0


def test_as_parameter_validation_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="fair_price"):
        reservation_price(0.0, 0.0, 0.05, 0.1, 10.0)
    with pytest.raises(ValueError, match="gamma"):
        reservation_price(100.0, 0.0, -0.01, 0.1, 10.0)
    with pytest.raises(ValueError, match="sigma"):
        optimal_half_spread(0.05, -0.1, 10.0, 35.0)
    with pytest.raises(ValueError, match="k"):
        optimal_half_spread(0.05, 0.1, 10.0, 0.0)
    with pytest.raises(ValueError, match="cannot exceed horizon_T"):
        compute_continuous_quotes(100.0, 0.0, 0.05, 0.1, 35.0, horizon_T=10.0, current_t=12.0)
    with pytest.raises(ValueError, match="finite"):
        reservation_price(float("nan"), 0.0, 0.05, 0.1, 10.0)
    with pytest.raises(ValueError, match="finite"):
        reservation_price(True, 0.0, 0.05, 0.1, 10.0)  # type: ignore[arg-type]


@given(
    fair_price=st.floats(min_value=1.0, max_value=10_000.0, allow_nan=False, allow_infinity=False),
    inventory=st.floats(min_value=-200.0, max_value=200.0, allow_nan=False, allow_infinity=False),
    gamma=st.floats(min_value=0.0, max_value=2.0, allow_nan=False, allow_infinity=False),
    sigma=st.floats(min_value=0.0, max_value=5.0, allow_nan=False, allow_infinity=False),
    k=st.floats(min_value=0.5, max_value=500.0, allow_nan=False, allow_infinity=False),
    tau=st.floats(min_value=0.0, max_value=300.0, allow_nan=False, allow_infinity=False),
    tick_size=st.sampled_from([Decimal("0.01"), Decimal("0.05"), Decimal("0.10")]),
)
def test_as_mathematical_and_tick_invariants_property(
    fair_price: float,
    inventory: float,
    gamma: float,
    sigma: float,
    k: float,
    tau: float,
    tick_size: Decimal,
) -> None:
    q_pos = compute_continuous_quotes(fair_price, inventory, gamma, sigma, k, horizon_T=tau)
    q_neg = compute_continuous_quotes(fair_price, -inventory, gamma, sigma, k, horizon_T=tau)

    # Antisymmetry of inventory skew around fair_price
    assert (q_pos.reservation_price - fair_price) == pytest.approx(
        -(q_neg.reservation_price - fair_price), abs=1e-9
    )
    assert q_pos.half_spread > 0.0
    assert q_pos.bid < q_pos.ask

    # Higher volatility never narrows half-spread
    q_high_vol = compute_continuous_quotes(
        fair_price, inventory, gamma, sigma * 2.0 + 0.01, k, horizon_T=tau
    )
    assert q_high_vol.half_spread >= q_pos.half_spread - 1e-12

    # Tick-rounded quotes strictly maintain positive tick alignment and bid < ask
    ticks = round_quotes_to_ticks(
        reservation_px=q_pos.reservation_price,
        bid_half_spread=q_pos.half_spread,
        ask_half_spread=q_pos.half_spread,
        tick_size=tick_size,
        min_half_spread_ticks=1,
        max_half_spread_ticks=500,
    )
    assert ticks.bid_price >= tick_size
    assert ticks.bid_price < ticks.ask_price
    assert ticks.bid_price % tick_size == Decimal("0")
    assert ticks.ask_price % tick_size == Decimal("0")


# ---------------------------------------------------------------------------
# 2. Fair-value module tests
# ---------------------------------------------------------------------------


def test_fair_value_microprice_and_bounded_momentum() -> None:
    feats = _sample_features(mid=100.00, spread=0.10, micro=100.03, momentum=0.005)

    # Pure mid when weights are zero
    fv_mid = compute_fair_value(feats, microprice_weight=0.0, momentum_weight=0.0)
    assert fv_mid.fair_price == pytest.approx(100.00)

    # Pure microprice when microprice_weight=1, momentum_weight=0
    fv_micro = compute_fair_value(feats, microprice_weight=1.0, momentum_weight=0.0)
    assert fv_micro.fair_price == pytest.approx(100.03)

    # Positive momentum tilts fair value upward, bounded safely
    fv_full = FairValueEstimator(
        StrategyConfig(microprice_weight=0.5, momentum_weight=0.2, momentum_scale=100.0)
    ).estimate(feats)
    assert fv_full.fair_price > 100.015
    assert fv_full.fair_price <= float(feats.best_ask) + feats.spread


# ---------------------------------------------------------------------------
# 3. Quoting strategies (Agents A, B, and C)
# ---------------------------------------------------------------------------


def test_fixed_and_basic_as_quoter_behaviors() -> None:
    strat_cfg = StrategyConfig(
        gamma=0.10,
        order_arrival_k=35.0,
        horizon_seconds=30.0,
        fixed_half_spread_ticks=3,
    )
    ex_cfg = ExchangeConfig(tick_size=Decimal("0.01"), lot_size=Decimal("1"))

    fixed = FixedSpreadQuoter(strat_cfg, ex_cfg)
    basic_as = BasicASQuoter(strat_cfg, ex_cfg)

    feats_low_vol = _sample_features(mid=100.00, spread=0.04, ret_vol=0.0005)
    feats_high_vol = _sample_features(mid=100.00, spread=0.04, ret_vol=0.0040)

    # FixedSpreadQuoter is invariant to inventory and volatility
    q_fixed_0 = fixed.generate_quotes(feats_low_vol, inventory=Decimal("0"))
    q_fixed_long = fixed.generate_quotes(feats_high_vol, inventory=Decimal("30"))
    assert q_fixed_0.bid_price == Decimal("99.97")
    assert q_fixed_0.ask_price == Decimal("100.03")
    assert q_fixed_long.bid_price == q_fixed_0.bid_price
    assert q_fixed_long.ask_price == q_fixed_0.ask_price

    # BasicASQuoter skews quotes down when long and widens spread in high vol
    q_as_flat = basic_as.generate_quotes(feats_low_vol, inventory=Decimal("0"))
    q_as_long = basic_as.generate_quotes(feats_low_vol, inventory=Decimal("25"))
    q_as_short = basic_as.generate_quotes(feats_low_vol, inventory=Decimal("-25"))
    q_as_hivol = basic_as.generate_quotes(feats_high_vol, inventory=Decimal("0"))

    assert q_as_long.reservation_price < q_as_flat.reservation_price < q_as_short.reservation_price
    assert q_as_long.bid_price <= q_as_flat.bid_price
    assert q_as_short.ask_price >= q_as_flat.ask_price
    assert (q_as_hivol.ask_price - q_as_hivol.bid_price) > (
        q_as_flat.ask_price - q_as_flat.bid_price
    )


def test_adaptive_quoter_asymmetric_toxicity_and_stale_guard() -> None:
    strat_cfg = StrategyConfig(base_order_qty=Decimal("6"))
    ex_cfg = ExchangeConfig(tick_size=Decimal("0.01"), lot_size=Decimal("1"))
    adaptive = AdaptiveQuoter(strat_cfg, ex_cfg)
    feats = _sample_features(mid=100.00, spread=0.04)

    # Baseline normal quote
    normal_q = adaptive.generate_quotes(feats, inventory=Decimal("0"))
    assert normal_q.bid_price is not None and normal_q.ask_price is not None
    assert normal_q.bid_price < normal_q.ask_price
    assert normal_q.bid_quantity == Decimal("6")
    assert normal_q.ask_quantity == Decimal("6")

    # Asymmetric MEDIUM toxicity on bid side (e.g. informed selling hitting bids)
    med_bid_tox = ToxicitySignal(
        timestamp_ms=feats.timestamp_ms,
        overall_score=0.55,
        overall_level=ToxicityLevel.MEDIUM,
        bid_toxicity=SideToxicity(
            score=0.55,
            level=ToxicityLevel.MEDIUM,
            spread_multiplier=2.5,
            size_multiplier=0.5,
            pause_quoting=False,
        ),
        ask_toxicity=SideToxicity(
            score=0.15,
            level=ToxicityLevel.LOW,
            spread_multiplier=1.0,
            size_multiplier=1.0,
            pause_quoting=False,
        ),
    )
    med_q = adaptive.generate_quotes(feats, inventory=Decimal("0"), toxicity=med_bid_tox)
    assert med_q.bid_price is not None and med_q.ask_price is not None
    assert med_q.bid_price < normal_q.bid_price  # bid widened away from mid
    assert med_q.ask_price == normal_q.ask_price  # safe ask side unchanged
    assert med_q.bid_quantity == Decimal("3")
    assert med_q.ask_quantity == Decimal("6")

    # Asymmetric HIGH toxicity on bid side pauses/cancels vulnerable bid while keeping ask active
    high_bid_tox = ToxicitySignal(
        timestamp_ms=feats.timestamp_ms,
        overall_score=0.85,
        overall_level=ToxicityLevel.HIGH,
        bid_toxicity=SideToxicity(
            score=0.85,
            level=ToxicityLevel.HIGH,
            spread_multiplier=3.0,
            size_multiplier=0.0,
            pause_quoting=True,
        ),
        ask_toxicity=SideToxicity(
            score=0.20,
            level=ToxicityLevel.LOW,
            spread_multiplier=1.0,
            size_multiplier=1.0,
            pause_quoting=False,
        ),
    )
    high_q = adaptive.generate_quotes(feats, inventory=Decimal("10"), toxicity=high_bid_tox)
    assert high_q.bid_price is None
    assert high_q.bid_quantity == Decimal("0")
    assert high_q.cancel_bid is True
    assert high_q.ask_price is not None
    assert high_q.ask_quantity == Decimal("6")
    assert high_q.cancel_ask is False

    # Stale market data cancels both sides across all strategies
    stale_feats = _sample_features(is_valid=False)
    all_quoters = (
        FixedSpreadQuoter(strat_cfg, ex_cfg),
        BasicASQuoter(strat_cfg, ex_cfg),
        adaptive,
    )
    for quoter in all_quoters:
        stale_q = quoter.generate_quotes(stale_feats, inventory=Decimal("0"))
        assert stale_q.bid_price is None
        assert stale_q.ask_price is None
        assert stale_q.cancel_bid is True
        assert stale_q.cancel_ask is True


def test_empirical_calibration_from_simulated_events() -> None:
    events = MarketSimulator(
        SimulatorConfig(scenario=ScenarioType.NORMAL, seed=42, num_steps=300)
    ).generate_events()
    cal = calibrate_from_events(events)

    assert cal.book_observations == 300
    assert cal.trade_observations > 50
    assert 95.0 < cal.mean_mid_price < 105.0
    assert 0.0002 < cal.realized_return_vol_per_sqrt_s < 0.0030
    assert 15.0 < cal.estimated_k < 80.0
