"""Adverse-selection and toxic order-flow detection (rule-based + optional ML).

Design overview
---------------
1. **Asymmetric side-specific evaluation**:
   * **Ask-side toxicity** measures informed *buying* pressure (positive OBI, TFI,
     OFI, microprice deviation, upward momentum, volatility surge, and realized
     adverse sell-fill markouts) that threatens resting **ASK** quotes.
   * **Bid-side toxicity** measures informed *selling* pressure (negative OBI, TFI,
     OFI, microprice deviation, downward momentum, volatility surge, and realized
     adverse buy-fill markouts) that threatens resting **BID** quotes.
2. **Bounded normalization**:
   Every input feature is mapped into ``[0, 1]`` prior to convex combination so
   no single unbounded feature can corrupt the score, guaranteeing
   ``score in [0, 1]``.
3. **Configurable discrete response regimes**:
   * ``LOW``    : Normal quoting (``spread_multiplier=1.0, size_multiplier=1.0``).
   * ``MEDIUM`` : Widen spread and scale down order size.
   * ``HIGH``   : Cancel vulnerable quotes and pause quoting on that side for
     ``high_toxicity_pause_ms``.
4. **Optional leakage-free Logistic Regression enhancement**:
   * Strictly optional: ``ToxicityDetector`` operates out-of-the-box with zero ML
     artifacts.
   * Dataset construction uses causal features at ``t`` and labels from future
     mid-price moves over ``horizon_ms``.
   * Train / validation / test splits are **strictly chronological** with an
     explicit **purge gap** equal to ``horizon_ms`` between splits so no training
     or validation label ever overlaps the next split's time range.
   * ``StandardScaler`` is fit exclusively inside the training ``Pipeline``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from aegismm.analytics.markout import MarkoutTracker
from aegismm.config import FeatureConfig, ToxicityConfig
from aegismm.market_data.features import FeatureEngine
from aegismm.market_data.orderbook import OrderBook
from aegismm.models import (
    MarketEvent,
    MarketEventType,
    MarketFeatures,
    Side,
    SideToxicity,
    ToxicityLevel,
    ToxicitySignal,
)

FEATURE_NAMES: tuple[str, ...] = (
    "order_book_imbalance",
    "trade_flow_imbalance",
    "normalized_ofi",
    "microprice_deviation",
    "momentum",
    "realized_volatility",
    "spread_bps",
)


def features_to_vector(features: MarketFeatures) -> np.ndarray:
    """Extract the 7-dimensional causal numerical feature vector at time ``t``."""
    return np.asarray(
        [
            features.order_book_imbalance,
            features.trade_flow_imbalance,
            features.normalized_ofi,
            features.microprice_deviation,
            features.momentum,
            features.realized_volatility,
            features.spread_bps,
        ],
        dtype=float,
    )


# ---------------------------------------------------------------------------
# Optional leakage-free ML dataset, chronological split, and classifier
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ToxicityDataset:
    """Chronologically ordered causal feature matrix and future-move labels."""

    timestamps_ms: np.ndarray  # shape (N,)
    features: list[MarketFeatures]
    X: np.ndarray  # shape (N, 7)
    y_bid: np.ndarray  # shape (N,), 1 = downward adverse move > threshold_bps
    y_ask: np.ndarray  # shape (N,), 1 = upward adverse move > threshold_bps
    horizon_ms: int
    adverse_move_bps: float


@dataclass(frozen=True, slots=True)
class SplitIndices:
    """Purged chronological train / validation / test index ranges."""

    train: slice
    val: slice
    test: slice


@dataclass(frozen=True, slots=True)
class BinaryEvalMetrics:
    """Classification and probability calibration metrics on a held-out split."""

    precision: float
    recall: float
    f1: float
    brier_score: float
    positive_rate: float
    mean_predicted_prob: float
    confusion: tuple[tuple[int, int], tuple[int, int]]


@dataclass(frozen=True, slots=True)
class ModelComparisonReport:
    """Held-out chronological test comparison between ML and rule-based baseline."""

    test_samples: int
    ml_bid: BinaryEvalMetrics
    ml_ask: BinaryEvalMetrics
    rule_bid: BinaryEvalMetrics
    rule_ask: BinaryEvalMetrics
    selected_c_bid: float
    selected_c_ask: float


def build_toxicity_dataset(
    events: Sequence[MarketEvent],
    feature_config: FeatureConfig | None = None,
    symbol: str = "YUBI-PERP",
    horizon_ms: int = 1_000,
    adverse_move_bps: float = 4.0,
) -> ToxicityDataset:
    """Build a leakage-free dataset from chronological ``MarketEvent`` observations.

    At each book update ``i`` at timestamp ``t_i``, ``X[i]`` uses **only** causal
    ``MarketFeatures`` computed up to ``t_i``. The binary targets ``y_bid[i]`` and
    ``y_ask[i]`` are computed from the first observed mid-price at ``t_j >= t_i + horizon_ms``.
    Trailing observations without a realized ``t_i + horizon_ms`` are dropped.
    """
    if horizon_ms <= 0:
        raise ValueError("horizon_ms must be > 0")
    if adverse_move_bps <= 0.0:
        raise ValueError("adverse_move_bps must be > 0")

    fcfg = feature_config or FeatureConfig()
    book = OrderBook(symbol=symbol, depth=5)
    engine = FeatureEngine(fcfg, symbol=symbol)

    snapshots: list[tuple[int, float, MarketFeatures]] = []
    for ev in events:
        if ev.symbol != symbol:
            continue
        if ev.event_type in (MarketEventType.SNAPSHOT, MarketEventType.BOOK_UPDATE):
            if ev.bids and ev.asks:
                book.apply_event(ev)
                engine.on_book(book, ev.event_timestamp_ms)
                mf = engine.compute(
                    book,
                    timestamp_ms=ev.event_timestamp_ms,
                    data_age_ms=ev.data_age_ms,
                    is_valid=True,
                )
                if mf is not None and np.all(np.isfinite(features_to_vector(mf))):
                    snapshots.append((ev.event_timestamp_ms, mf.mid_price, mf))
        elif ev.event_type == MarketEventType.TRADE and ev.trade is not None:
            engine.on_trade(ev.trade)
        elif ev.event_type in (MarketEventType.DISCONNECT, MarketEventType.RECONNECT):
            book.invalidate()
            engine.reset_flow_baseline()

    n_raw = len(snapshots)
    if n_raw < 10:
        raise ValueError(f"Insufficient valid snapshots ({n_raw}) to build toxicity dataset")

    ts_all = [s[0] for s in snapshots]
    mid_all = [s[1] for s in snapshots]

    out_ts: list[int] = []
    out_feats: list[MarketFeatures] = []
    out_x: list[np.ndarray] = []
    out_y_bid: list[int] = []
    out_y_ask: list[int] = []

    j = 0
    for i in range(n_raw):
        target_ts = ts_all[i] + horizon_ms
        while j < n_raw and ts_all[j] < target_ts:
            j += 1
        if j >= n_raw:
            break  # Drop trailing samples that lack a full future horizon

        cur_mid = mid_all[i]
        fut_mid = mid_all[j]
        move_bps = ((fut_mid - cur_mid) / cur_mid) * 10_000.0

        out_ts.append(ts_all[i])
        out_feats.append(snapshots[i][2])
        out_x.append(features_to_vector(snapshots[i][2]))
        out_y_ask.append(1 if move_bps >= adverse_move_bps else 0)
        out_y_bid.append(1 if -move_bps >= adverse_move_bps else 0)

    if not out_x:
        raise ValueError("No labeled observations remained after horizon alignment")

    return ToxicityDataset(
        timestamps_ms=np.asarray(out_ts, dtype=np.int64),
        features=out_feats,
        X=np.vstack(out_x),
        y_bid=np.asarray(out_y_bid, dtype=int),
        y_ask=np.asarray(out_y_ask, dtype=int),
        horizon_ms=horizon_ms,
        adverse_move_bps=adverse_move_bps,
    )


def chronological_split_with_purge(
    dataset: ToxicityDataset,
    train_frac: float = 0.60,
    val_frac: float = 0.20,
) -> SplitIndices:
    """Chronologically split dataset into train/val/test with horizon purge gaps."""
    if not (0.1 <= train_frac <= 0.8 and 0.1 <= val_frac <= 0.4 and train_frac + val_frac < 0.95):
        raise ValueError("Invalid chronological split fractions")

    n = len(dataset.timestamps_ms)
    raw_train_end = int(n * train_frac)
    raw_val_end = int(n * (train_frac + val_frac))

    val_start_ts = int(dataset.timestamps_ms[raw_train_end])
    test_start_ts = int(dataset.timestamps_ms[raw_val_end])

    # Purge training samples whose future label horizon reaches into validation
    train_end = raw_train_end
    while (
        train_end > 0
        and dataset.timestamps_ms[train_end - 1] + dataset.horizon_ms > val_start_ts
    ):
        train_end -= 1

    # Purge validation samples whose future label horizon reaches into test
    val_end = raw_val_end
    while (
        val_end > raw_train_end
        and dataset.timestamps_ms[val_end - 1] + dataset.horizon_ms > test_start_ts
    ):
        val_end -= 1

    if train_end < 5 or (val_end - raw_train_end) < 5 or (n - raw_val_end) < 5:
        raise ValueError("Dataset too small after chronological horizon purging")

    return SplitIndices(
        train=slice(0, train_end),
        val=slice(raw_train_end, val_end),
        test=slice(raw_val_end, n),
    )


def _evaluate_predictions(
    y_true: np.ndarray, probs: np.ndarray, threshold: float
) -> BinaryEvalMetrics:
    preds = (probs >= threshold).astype(int)
    cm = confusion_matrix(y_true, preds, labels=[0, 1])
    return BinaryEvalMetrics(
        precision=float(precision_score(y_true, preds, zero_division=0)),
        recall=float(recall_score(y_true, preds, zero_division=0)),
        f1=float(f1_score(y_true, preds, zero_division=0)),
        brier_score=float(brier_score_loss(y_true, np.clip(probs, 0.0, 1.0))),
        positive_rate=float(np.mean(y_true)),
        mean_predicted_prob=float(np.mean(probs)),
        confusion=((int(cm[0, 0]), int(cm[0, 1])), (int(cm[1, 0]), int(cm[1, 1]))),
    )


class LogisticToxicityClassifier:
    """Side-specific standardized Logistic Regression toxicity estimator."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self._bid_pipeline: Pipeline | None = None
        self._ask_pipeline: Pipeline | None = None
        self.selected_c_bid: float = 1.0
        self.selected_c_ask: float = 1.0

    @property
    def is_fitted(self) -> bool:
        return self._bid_pipeline is not None and self._ask_pipeline is not None

    @staticmethod
    def _fit_side_with_validation(
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        c_grid: Sequence[float],
        random_state: int,
    ) -> tuple[Pipeline, float]:
        if len(np.unique(y_train)) < 2:
            raise ValueError("Training split must contain both positive and negative examples")

        best_pipe: Pipeline | None = None
        best_c = c_grid[0]
        best_score = -float("inf")

        for c_val in c_grid:
            pipe = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "logreg",
                        LogisticRegression(
                            C=c_val,
                            solver="newton-cholesky",
                            class_weight="balanced",
                            max_iter=500,
                            random_state=random_state,
                        ),
                    ),
                ]
            )
            pipe.fit(X_train, y_train)
            val_probs = pipe.predict_proba(X_val)[:, 1]
            val_preds = (val_probs >= 0.5).astype(int)
            # Combine F1 with Brier calibration tie-breaker on validation set only
            f1 = float(f1_score(y_val, val_preds, zero_division=0))
            brier = float(brier_score_loss(y_val, val_probs))
            composite = f1 - 0.1 * brier
            if composite > best_score:
                best_score = composite
                best_pipe = pipe
                best_c = c_val

        assert best_pipe is not None
        return best_pipe, best_c

    def fit_and_compare(
        self,
        dataset: ToxicityDataset,
        toxicity_config: ToxicityConfig | None = None,
        c_grid: Sequence[float] = (0.1, 1.0, 5.0),
    ) -> ModelComparisonReport:
        """Fit on chronological train, tune C on val, and compare vs rule baseline on test."""
        splits = chronological_split_with_purge(dataset)
        X_tr, X_val, X_te = dataset.X[splits.train], dataset.X[splits.val], dataset.X[splits.test]

        self._bid_pipeline, self.selected_c_bid = self._fit_side_with_validation(
            X_tr,
            dataset.y_bid[splits.train],
            X_val,
            dataset.y_bid[splits.val],
            c_grid,
            self.random_state,
        )
        self._ask_pipeline, self.selected_c_ask = self._fit_side_with_validation(
            X_tr,
            dataset.y_ask[splits.train],
            X_val,
            dataset.y_ask[splits.val],
            c_grid,
            self.random_state,
        )

        ml_bid_probs = self._bid_pipeline.predict_proba(X_te)[:, 1]
        ml_ask_probs = self._ask_pipeline.predict_proba(X_te)[:, 1]

        tcfg = toxicity_config or ToxicityConfig()
        rule_detector = ToxicityDetector(tcfg)
        test_features = dataset.features[splits.test]
        rule_bid_scores = np.empty(len(test_features), dtype=float)
        rule_ask_scores = np.empty(len(test_features), dtype=float)
        for idx, mf in enumerate(test_features):
            sig = rule_detector.evaluate(mf)
            rule_bid_scores[idx] = sig.bid_toxicity.score
            rule_ask_scores[idx] = sig.ask_toxicity.score

        return ModelComparisonReport(
            test_samples=len(test_features),
            ml_bid=_evaluate_predictions(dataset.y_bid[splits.test], ml_bid_probs, threshold=0.5),
            ml_ask=_evaluate_predictions(dataset.y_ask[splits.test], ml_ask_probs, threshold=0.5),
            rule_bid=_evaluate_predictions(
                dataset.y_bid[splits.test], rule_bid_scores, threshold=tcfg.low_threshold
            ),
            rule_ask=_evaluate_predictions(
                dataset.y_ask[splits.test], rule_ask_scores, threshold=tcfg.low_threshold
            ),
            selected_c_bid=self.selected_c_bid,
            selected_c_ask=self.selected_c_ask,
        )

    def predict_side_probabilities(self, features: MarketFeatures) -> tuple[float, float]:
        """Predict ``(p_bid_toxic, p_ask_toxic)`` for a single ``MarketFeatures`` vector."""
        if not self.is_fitted:
            raise RuntimeError("LogisticToxicityClassifier must be fitted before prediction")
        assert self._bid_pipeline is not None and self._ask_pipeline is not None
        vec = features_to_vector(features).reshape(1, -1)
        p_bid = float(self._bid_pipeline.predict_proba(vec)[0, 1])
        p_ask = float(self._ask_pipeline.predict_proba(vec)[0, 1])
        return max(0.0, min(1.0, p_bid)), max(0.0, min(1.0, p_ask))


# ---------------------------------------------------------------------------
# Core rule-based (and optionally ML-blended) online ToxicityDetector
# ---------------------------------------------------------------------------


class ToxicityDetector:
    """Online side-specific toxicity detector with configurable response regimes."""

    def __init__(
        self,
        config: ToxicityConfig | None = None,
        markout_tracker: MarkoutTracker | None = None,
        ml_classifier: LogisticToxicityClassifier | None = None,
        ml_blend_weight: float = 0.0,
    ) -> None:
        if not (0.0 <= ml_blend_weight <= 1.0):
            raise ValueError("ml_blend_weight must be in [0, 1]")
        self.config = config or ToxicityConfig()
        self.markout_tracker = markout_tracker
        self.ml_classifier = ml_classifier
        self.ml_blend_weight = ml_blend_weight

        self._pause_bid_until_ms: int = -1
        self._pause_ask_until_ms: int = -1

    def _classify_side(self, score: float, timestamp_ms: int, side: Side) -> SideToxicity:
        cfg = self.config
        clamped = max(0.0, min(1.0, score))

        if clamped >= cfg.high_threshold:
            pause_until = timestamp_ms + cfg.high_toxicity_pause_ms
            if side == Side.BUY:
                self._pause_bid_until_ms = max(self._pause_bid_until_ms, pause_until)
            else:
                self._pause_ask_until_ms = max(self._pause_ask_until_ms, pause_until)

        active_pause_until = (
            self._pause_bid_until_ms if side == Side.BUY else self._pause_ask_until_ms
        )
        in_cooldown = cfg.high_toxicity_pause_ms > 0 and timestamp_ms < active_pause_until

        if clamped >= cfg.high_threshold or in_cooldown:
            return SideToxicity(
                score=clamped,
                level=ToxicityLevel.HIGH,
                spread_multiplier=cfg.high_spread_multiplier,
                size_multiplier=cfg.high_size_multiplier,
                pause_quoting=True,
            )
        if clamped >= cfg.low_threshold:
            return SideToxicity(
                score=clamped,
                level=ToxicityLevel.MEDIUM,
                spread_multiplier=cfg.medium_spread_multiplier,
                size_multiplier=cfg.medium_size_multiplier,
                pause_quoting=False,
            )
        return SideToxicity(
            score=clamped,
            level=ToxicityLevel.LOW,
            spread_multiplier=1.0,
            size_multiplier=1.0,
            pause_quoting=False,
        )

    def evaluate(self, features: MarketFeatures) -> ToxicitySignal:
        """Compute bounded bid-side, ask-side, and overall toxicity at ``features.timestamp_ms``."""
        cfg = self.config
        w_sum = (
            cfg.weight_obi
            + cfg.weight_tfi
            + cfg.weight_ofi
            + cfg.weight_microprice_dev
            + cfg.weight_momentum
            + cfg.weight_volatility
            + cfg.weight_markout
        )

        # Normalize directional features into [0, 1] per side
        obi = features.order_book_imbalance
        tfi = features.trade_flow_imbalance
        ofi = features.normalized_ofi
        mp_scaled = features.microprice_deviation / 5.0
        mom_scaled = features.momentum / cfg.momentum_reference

        # Upward pressure -> threatens resting ASK
        ask_obi = max(0.0, obi)
        ask_tfi = max(0.0, tfi)
        ask_ofi = max(0.0, ofi)
        ask_mp = max(0.0, math.tanh(mp_scaled))
        ask_mom = max(0.0, math.tanh(mom_scaled))

        # Downward pressure -> threatens resting BID
        bid_obi = max(0.0, -obi)
        bid_tfi = max(0.0, -tfi)
        bid_ofi = max(0.0, -ofi)
        bid_mp = max(0.0, math.tanh(-mp_scaled))
        bid_mom = max(0.0, math.tanh(-mom_scaled))

        # Volatility & realized post-fill adverse markouts
        vol_norm = math.tanh(features.realized_volatility / cfg.volatility_reference)
        adv_bid_bps = (
            self.markout_tracker.recent_adverse_markout_bps(Side.BUY)
            if self.markout_tracker is not None
            else 0.0
        )
        adv_ask_bps = (
            self.markout_tracker.recent_adverse_markout_bps(Side.SELL)
            if self.markout_tracker is not None
            else 0.0
        )
        bid_markout_norm = math.tanh(adv_bid_bps / cfg.markout_reference_bps)
        ask_markout_norm = math.tanh(adv_ask_bps / cfg.markout_reference_bps)

        rule_bid = (
            cfg.weight_obi * bid_obi
            + cfg.weight_tfi * bid_tfi
            + cfg.weight_ofi * bid_ofi
            + cfg.weight_microprice_dev * bid_mp
            + cfg.weight_momentum * bid_mom
            + cfg.weight_volatility * vol_norm
            + cfg.weight_markout * bid_markout_norm
        ) / w_sum

        rule_ask = (
            cfg.weight_obi * ask_obi
            + cfg.weight_tfi * ask_tfi
            + cfg.weight_ofi * ask_ofi
            + cfg.weight_microprice_dev * ask_mp
            + cfg.weight_momentum * ask_mom
            + cfg.weight_volatility * vol_norm
            + cfg.weight_markout * ask_markout_norm
        ) / w_sum

        bid_score = rule_bid
        ask_score = rule_ask
        components: dict[str, float] = {
            "rule_bid": rule_bid,
            "rule_ask": rule_ask,
            "vol_norm": vol_norm,
            "bid_markout_norm": bid_markout_norm,
            "ask_markout_norm": ask_markout_norm,
        }

        if (
            self.ml_classifier is not None
            and self.ml_classifier.is_fitted
            and self.ml_blend_weight > 0.0
        ):
            ml_bid, ml_ask = self.ml_classifier.predict_side_probabilities(features)
            w_ml = self.ml_blend_weight
            bid_score = (1.0 - w_ml) * rule_bid + w_ml * ml_bid
            ask_score = (1.0 - w_ml) * rule_ask + w_ml * ml_ask
            components["ml_bid"] = ml_bid
            components["ml_ask"] = ml_ask

        bid_side = self._classify_side(bid_score, features.timestamp_ms, Side.BUY)
        ask_side = self._classify_side(ask_score, features.timestamp_ms, Side.SELL)

        overall_score = max(bid_side.score, ask_side.score)
        if bid_side.level == ToxicityLevel.HIGH or ask_side.level == ToxicityLevel.HIGH:
            overall_level = ToxicityLevel.HIGH
        elif bid_side.level == ToxicityLevel.MEDIUM or ask_side.level == ToxicityLevel.MEDIUM:
            overall_level = ToxicityLevel.MEDIUM
        else:
            overall_level = ToxicityLevel.LOW

        return ToxicitySignal(
            timestamp_ms=features.timestamp_ms,
            overall_score=overall_score,
            overall_level=overall_level,
            bid_toxicity=bid_side,
            ask_toxicity=ask_side,
            components=components,
        )
