"""Phase 4 tests: post-trade markouts, rule-based toxicity, and leakage-free ML."""

from __future__ import annotations

from decimal import Decimal

import pytest
from hypothesis import given
from hypothesis import strategies as st

from aegismm.analytics.markout import MarkoutTracker, compute_markout_per_unit
from aegismm.config import SimulatorConfig, ToxicityConfig
from aegismm.market_data.simulator import MarketSimulator
from aegismm.models import FillEvent, MarketFeatures, ScenarioType, Side, ToxicityLevel
from aegismm.strategy.toxicity import (
    LogisticToxicityClassifier,
    ToxicityDetector,
    build_toxicity_dataset,
    chronological_split_with_purge,
)


def _make_features(
    *,
    ts_ms: int = 10_000,
    obi: float = 0.0,
    tfi: float = 0.0,
    ofi: float = 0.0,
    mp_dev_bps: float = 0.0,
    momentum: float = 0.0,
    vol: float = 0.0005,
) -> MarketFeatures:
    mid = 100.0
    mp = mid * (1.0 + mp_dev_bps / 10_000.0)
    return MarketFeatures(
        timestamp_ms=ts_ms,
        symbol="YUBI-PERP",
        best_bid=Decimal("99.98"),
        best_ask=Decimal("100.02"),
        best_bid_qty=Decimal("25"),
        best_ask_qty=Decimal("25"),
        mid_price=mid,
        spread=0.04,
        spread_bps=4.0,
        order_book_imbalance=obi,
        microprice=max(99.98, min(100.02, mp)),
        microprice_deviation=mp_dev_bps,
        momentum=momentum,
        realized_volatility=vol,
        price_volatility=vol * mid,
        trade_flow_imbalance=tfi,
        order_flow_imbalance=ofi * 100.0,
        normalized_ofi=ofi,
        data_age_ms=0,
        is_valid=True,
    )


# ---------------------------------------------------------------------------
# 1. Post-execution markout tests
# ---------------------------------------------------------------------------


def test_markout_formulas_and_multi_horizon_causality() -> None:
    # Buy fill: markout = future_mid - fill_price
    assert compute_markout_per_unit(Side.BUY, 100.00, 99.92) == pytest.approx(-0.08)
    assert compute_markout_per_unit(Side.BUY, 100.00, 100.05) == pytest.approx(0.05)

    # Sell fill: markout = fill_price - future_mid
    assert compute_markout_per_unit(Side.SELL, 100.00, 100.10) == pytest.approx(-0.10)
    assert compute_markout_per_unit(Side.SELL, 100.00, 99.94) == pytest.approx(0.06)

    tracker = MarkoutTracker(horizons_ms=(500, 2_000), recent_window=10)
    buy_fill = FillEvent(
        execution_id="exec-1",
        order_id="ord-1",
        client_order_id="cli-1",
        symbol="YUBI-PERP",
        side=Side.BUY,
        fill_price=Decimal("100.00"),
        fill_quantity=Decimal("4"),
        timestamp_ms=1_000,
    )
    tracker.record_fill(buy_fill)
    assert tracker.pending_count == 2

    # Strictly causal: before t = 1500ms nothing resolves
    assert tracker.on_mid_price(1_499, 99.80) == []
    assert tracker.recent_adverse_markout_bps(Side.BUY) == 0.0

    # At t = 1500ms, the 500ms horizon resolves; 2000ms remains pending
    res_500 = tracker.on_mid_price(1_500, 99.90)
    assert len(res_500) == 1
    assert res_500[0].horizon_ms == 500
    assert res_500[0].markout_per_unit == pytest.approx(-0.10)
    assert res_500[0].markout_total == pytest.approx(-0.40)
    assert tracker.pending_count == 1
    assert tracker.recent_adverse_markout_bps(Side.BUY) == pytest.approx(10.0)

    # At t = 3000ms, the 2000ms horizon resolves
    res_2000 = tracker.on_mid_price(3_000, 99.85)
    assert len(res_2000) == 1
    assert res_2000[0].horizon_ms == 2_000
    assert tracker.pending_count == 0
    summary = tracker.summary_by_horizon()
    assert summary[500]["adverse_fill_ratio"] == 1.0
    assert summary[2_000]["mean_markout_per_unit"] == pytest.approx(-0.15)


# ---------------------------------------------------------------------------
# 2. Rule-based toxicity detection, asymmetry, cooldown, and bounds
# ---------------------------------------------------------------------------


def test_toxicity_asymmetric_regimes_cooldown_and_markout_feedback() -> None:
    cfg = ToxicityConfig(
        low_threshold=0.35,
        high_threshold=0.68,
        high_toxicity_pause_ms=1_000,
    )
    tracker = MarkoutTracker(horizons_ms=(500,))
    detector = ToxicityDetector(config=cfg, markout_tracker=tracker)

    # Calm symmetric market -> LOW on both sides
    calm = detector.evaluate(_make_features(ts_ms=1_000))
    assert calm.overall_level == ToxicityLevel.LOW
    assert calm.bid_toxicity.level == ToxicityLevel.LOW
    assert calm.ask_toxicity.level == ToxicityLevel.LOW
    assert not calm.bid_toxicity.pause_quoting
    assert not calm.ask_toxicity.pause_quoting

    # Moderate sell pressure -> MEDIUM on BID side, LOW on ASK side
    med_sell = detector.evaluate(
        _make_features(
            ts_ms=2_000,
            obi=-0.65,
            tfi=-0.60,
            ofi=-0.55,
            mp_dev_bps=-3.0,
            momentum=-0.0015,
        )
    )
    assert med_sell.bid_toxicity.level == ToxicityLevel.MEDIUM
    assert med_sell.bid_toxicity.spread_multiplier == cfg.medium_spread_multiplier
    assert med_sell.bid_toxicity.size_multiplier == cfg.medium_size_multiplier
    assert med_sell.ask_toxicity.level == ToxicityLevel.LOW

    # Severe aggressive buying -> HIGH on ASK side (pauses ASK), BID stays LOW
    high_buy = detector.evaluate(
        _make_features(
            ts_ms=3_000,
            obi=0.95,
            tfi=0.95,
            ofi=0.90,
            mp_dev_bps=8.0,
            momentum=0.004,
            vol=0.0025,
        )
    )
    assert high_buy.ask_toxicity.level == ToxicityLevel.HIGH
    assert high_buy.ask_toxicity.pause_quoting is True
    assert high_buy.bid_toxicity.level == ToxicityLevel.LOW
    assert high_buy.bid_toxicity.pause_quoting is False

    # Cooldown hysteresis: at t = 3500ms (< 3000 + 1000), ASK stays HIGH/paused even if calm
    during_cooldown = detector.evaluate(_make_features(ts_ms=3_500))
    assert during_cooldown.ask_toxicity.level == ToxicityLevel.HIGH
    assert during_cooldown.ask_toxicity.pause_quoting is True

    # At t = 4000ms (>= 3000 + 1000), cooldown expires -> ASK returns to LOW
    after_cooldown = detector.evaluate(_make_features(ts_ms=4_000))
    assert after_cooldown.ask_toxicity.level == ToxicityLevel.LOW
    assert after_cooldown.ask_toxicity.pause_quoting is False

    # Adverse buy-fill markout elevates bid-side toxicity score
    tracker.record_fill(
        FillEvent(
            execution_id="adv-1",
            order_id="o-1",
            client_order_id="c-1",
            symbol="YUBI-PERP",
            side=Side.BUY,
            fill_price=Decimal("100.00"),
            fill_quantity=Decimal("5"),
            timestamp_ms=4_100,
        )
    )
    tracker.on_mid_price(4_700, 99.80)  # -20 bps adverse markout on BUY
    with_markout = detector.evaluate(_make_features(ts_ms=4_800))
    assert with_markout.bid_toxicity.score > after_cooldown.bid_toxicity.score


@given(
    obi=st.floats(min_value=-1.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    tfi=st.floats(min_value=-1.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    ofi=st.floats(min_value=-1.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    mp_dev=st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
    mom=st.floats(min_value=-0.10, max_value=0.10, allow_nan=False, allow_infinity=False),
    vol=st.floats(min_value=1e-6, max_value=0.10, allow_nan=False, allow_infinity=False),
)
def test_toxicity_scores_always_bounded_property(
    obi: float, tfi: float, ofi: float, mp_dev: float, mom: float, vol: float
) -> None:
    det = ToxicityDetector()
    sig = det.evaluate(
        _make_features(obi=obi, tfi=tfi, ofi=ofi, mp_dev_bps=mp_dev, momentum=mom, vol=vol)
    )
    assert 0.0 <= sig.bid_toxicity.score <= 1.0
    assert 0.0 <= sig.ask_toxicity.score <= 1.0
    assert 0.0 <= sig.overall_score <= 1.0


# ---------------------------------------------------------------------------
# 3. Leakage-free ML dataset, chronological purge split, and comparison
# ---------------------------------------------------------------------------


def test_leakage_free_ml_toxicity_training_and_baseline_comparison() -> None:
    events = MarketSimulator(
        SimulatorConfig(
            scenario=ScenarioType.TOXIC_ORDER_FLOW,
            seed=123,
            num_steps=900,
            toxic_burst_probability=0.25,
            toxic_jump_bps_per_step=12.0,
        )
    ).generate_events()

    dataset = build_toxicity_dataset(
        events,
        horizon_ms=600,
        adverse_move_bps=3.0,
    )
    splits = chronological_split_with_purge(dataset, train_frac=0.60, val_frac=0.20)

    # Verify strict chronological ordering and non-overlapping horizon purge gaps
    train_last_ts = int(dataset.timestamps_ms[splits.train.stop - 1])
    val_first_ts = int(dataset.timestamps_ms[splits.val.start])
    val_last_ts = int(dataset.timestamps_ms[splits.val.stop - 1])
    test_first_ts = int(dataset.timestamps_ms[splits.test.start])

    assert train_last_ts + dataset.horizon_ms <= val_first_ts
    assert val_last_ts + dataset.horizon_ms <= test_first_ts

    clf = LogisticToxicityClassifier(random_state=42)
    report = clf.fit_and_compare(dataset)

    assert clf.is_fitted
    assert report.test_samples >= 50
    for metrics in (report.ml_bid, report.ml_ask, report.rule_bid, report.rule_ask):
        assert 0.0 <= metrics.precision <= 1.0
        assert 0.0 <= metrics.recall <= 1.0
        assert 0.0 <= metrics.f1 <= 1.0
        assert 0.0 <= metrics.brier_score <= 1.0

    # Verify optional ML blending works seamlessly inside ToxicityDetector
    blended = ToxicityDetector(ml_classifier=clf, ml_blend_weight=0.4)
    sig = blended.evaluate(dataset.features[splits.test.start])
    assert "ml_bid" in sig.components and "ml_ask" in sig.components
    assert 0.0 <= sig.overall_score <= 1.0
