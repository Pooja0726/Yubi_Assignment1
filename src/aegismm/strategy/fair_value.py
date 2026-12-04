"""Causal fair-value reference price estimator.

Combines top-of-book mid-price, volume-weighted microprice, and an optional
bounded short-horizon momentum signal:

1. Book-imbalance anchor::

       p_book = (1 - w_micro) * mid + w_micro * microprice

   Since ``microprice`` lies in ``[best_bid, best_ask]`` and ``w_micro`` lies in
   ``[0, 1]``, ``p_book`` is guaranteed to stay inside the current inside spread.

2. Optional normalized momentum tilt::

       mom_signal = tanh(momentum * momentum_scale)   in (-1, 1)
       mom_adj    = w_mom * mom_signal * (0.5 * spread)

   Scaling by ``0.5 * spread`` ensures the momentum tilt adapts automatically to
   the instrument's current liquidity regime while remaining bounded within one
   half-spread even during extreme price jumps.
"""

from __future__ import annotations

import math

from aegismm.config import StrategyConfig
from aegismm.models import FairValueEstimate, MarketFeatures


def compute_fair_value(
    features: MarketFeatures,
    microprice_weight: float = 0.65,
    momentum_weight: float = 0.15,
    momentum_scale: float = 100.0,
) -> FairValueEstimate:
    """Compute a strictly positive, bounded fair reference price from causal features."""
    if not (0.0 <= microprice_weight <= 1.0):
        raise ValueError(f"microprice_weight must be in [0, 1], got {microprice_weight}")
    if not (0.0 <= momentum_weight <= 1.0):
        raise ValueError(f"momentum_weight must be in [0, 1], got {momentum_weight}")
    if momentum_scale <= 0.0 or not math.isfinite(momentum_scale):
        raise ValueError(f"momentum_scale must be finite and > 0, got {momentum_scale}")

    mid = features.mid_price
    micro = features.microprice
    spread = features.spread

    book_price = (1.0 - microprice_weight) * mid + microprice_weight * micro

    if momentum_weight > 0.0:
        norm_mom = math.tanh(features.momentum * momentum_scale)
        mom_adj = momentum_weight * norm_mom * (0.5 * spread)
    else:
        mom_adj = 0.0

    raw_fair = book_price + mom_adj
    lower_bound = max(1e-8, float(features.best_bid) - spread)
    upper_bound = float(features.best_ask) + spread
    fair_px = min(upper_bound, max(lower_bound, raw_fair))

    return FairValueEstimate(
        timestamp_ms=features.timestamp_ms,
        mid_price=mid,
        microprice=micro,
        momentum_adjustment=mom_adj,
        fair_price=fair_px,
    )


class FairValueEstimator:
    """Configurable fair-value module backed by ``StrategyConfig``."""

    def __init__(self, config: StrategyConfig | None = None) -> None:
        self.config = config or StrategyConfig()

    def estimate(self, features: MarketFeatures) -> FairValueEstimate:
        """Estimate fair value at ``features.timestamp_ms``."""
        return compute_fair_value(
            features=features,
            microprice_weight=self.config.microprice_weight,
            momentum_weight=self.config.momentum_weight,
            momentum_scale=self.config.momentum_scale,
        )
