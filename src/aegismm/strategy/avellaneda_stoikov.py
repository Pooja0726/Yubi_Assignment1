"""Avellaneda–Stoikov (2008) inventory-aware market-making pricing model.

Baseline mathematical formulation
---------------------------------
Under arithmetic Brownian motion ``dS_t = sigma * dW_t`` with CARA utility
risk aversion ``gamma`` and exponential order-arrival intensity
``lambda(delta) = A * exp(-k * delta)``, the reservation (indifference) price
and optimal symmetric half-spread are:

1. Reservation price::

       r(s, q, t) = s - q * gamma * sigma^2 * (T - t)

2. Optimal half-spread::

       delta(t) = 0.5 * gamma * sigma^2 * (T - t) + ln(1 + gamma / k) / gamma

3. Continuous quotes::

       bid = r - delta
       ask = r + delta

Dimensional consistency
-----------------------
* ``s``      : fair reference price in currency units (``s > 0``).
* ``q``      : signed inventory in asset units (``> 0`` long, ``< 0`` short).
* ``sigma``  : price volatility in **currency units per sqrt(second)**
               (``MarketFeatures.price_volatility = realized_volatility * mid``).
* ``T - t``  : remaining horizon ``tau`` in **seconds** (``tau >= 0``).
* ``gamma``  : inventory risk aversion in ``1 / (asset * currency)`` (``gamma >= 0``).
* ``k``      : order-arrival decay in ``1 / currency`` (``k > 0``).

Documented numerical & operational refinements
----------------------------------------------
1. **Risk-neutral limit (gamma -> 0+)**:
   Direct evaluation of ``ln(1 + gamma / k) / gamma`` divides by zero at
   ``gamma == 0`` and suffers floating-point cancellation when ``gamma / k`` is
   tiny. Using ``x = gamma / k``, when ``gamma <= gamma_epsilon`` or
   ``x < 1e-7`` we evaluate the exact Maclaurin expansion
   ``(1 / k) * (1 - x / 2 + x^2 / 3)``, which converges smoothly to ``1 / k``
   at ``gamma = 0``. Otherwise we evaluate ``math.log1p(x) / gamma``.
2. **Tick-grid rounding**:
   Continuous quotes are mapped to ``Decimal`` and rounded *outward*
   (``ROUND_FLOOR`` on bid, ``ROUND_CEILING`` on ask) so rounding never
   under-compensates risk, clamped to ``[min_half_spread_ticks, max_half_spread_ticks]``,
   floored at ``>= tick_size``, and guaranteed to satisfy ``bid < ask``.
3. **Horizon semantics**:
   Supports both finite terminal horizon ``tau = max(0, T - t)`` and continuous
   rolling horizon ``tau = horizon_seconds`` (controlled by ``StrategyConfig``).
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP, Decimal

import numpy as np

from aegismm.models import (
    MarketEvent,
    MarketEventType,
    quantize_to_tick,
)


@dataclass(frozen=True, slots=True)
class ASContinuousQuotes:
    """Continuous-space output of the baseline Avellaneda–Stoikov equations."""

    fair_price: float
    inventory: float
    gamma: float
    sigma: float
    k: float
    tau_seconds: float
    reservation_price: float
    half_spread: float
    bid: float
    ask: float


@dataclass(frozen=True, slots=True)
class ASTickQuotes:
    """Tick-rounded Decimal quotes derived from continuous Avellaneda–Stoikov prices."""

    reservation_price: Decimal
    half_spread: Decimal
    bid_price: Decimal
    ask_price: Decimal


@dataclass(frozen=True, slots=True)
class CalibrationSummary:
    """Empirical microstructure parameter estimates from an event sample."""

    sample_events: int
    book_observations: int
    trade_observations: int
    mean_mid_price: float
    mean_half_spread: float
    realized_return_vol_per_sqrt_s: float
    price_vol_per_sqrt_s: float
    estimated_k: float


def _validate_finite_non_negative(name: str, value: float, strictly_positive: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite real number, got {value!r}")
    if strictly_positive and value <= 0.0:
        raise ValueError(f"{name} must be > 0, got {value}")
    if not strictly_positive and value < 0.0:
        raise ValueError(f"{name} must be >= 0, got {value}")


def reservation_price(
    fair_price: float,
    inventory: float,
    gamma: float,
    sigma: float,
    tau_seconds: float,
) -> float:
    """Calculate ``r = s - q * gamma * sigma^2 * (T - t)``."""
    _validate_finite_non_negative("fair_price", fair_price, strictly_positive=True)
    if isinstance(inventory, bool) or not math.isfinite(inventory):
        raise ValueError(f"inventory must be finite, got {inventory!r}")
    _validate_finite_non_negative("gamma", gamma)
    _validate_finite_non_negative("sigma", sigma)
    _validate_finite_non_negative("tau_seconds", tau_seconds)

    skew = inventory * gamma * (sigma * sigma) * tau_seconds
    return fair_price - skew


def optimal_half_spread(
    gamma: float,
    sigma: float,
    tau_seconds: float,
    k: float,
    gamma_epsilon: float = 1e-9,
) -> float:
    """Calculate ``delta = 0.5 * gamma * sigma^2 * (T - t) + ln(1 + gamma / k) / gamma``.

    Safely evaluates the ``gamma -> 0+`` limit ``1 / k`` via Maclaurin expansion.
    """
    _validate_finite_non_negative("gamma", gamma)
    _validate_finite_non_negative("sigma", sigma)
    _validate_finite_non_negative("tau_seconds", tau_seconds)
    _validate_finite_non_negative("k", k, strictly_positive=True)
    _validate_finite_non_negative("gamma_epsilon", gamma_epsilon, strictly_positive=True)

    vol_term = 0.5 * gamma * (sigma * sigma) * tau_seconds
    x = gamma / k
    if gamma <= gamma_epsilon or x < 1e-7:
        liquidity_term = (1.0 / k) * (1.0 - 0.5 * x + (x * x) / 3.0)
    else:
        liquidity_term = math.log1p(x) / gamma

    return vol_term + liquidity_term


def compute_continuous_quotes(
    fair_price: float,
    inventory: float,
    gamma: float,
    sigma: float,
    k: float,
    horizon_T: float,
    current_t: float = 0.0,
    gamma_epsilon: float = 1e-9,
) -> ASContinuousQuotes:
    """Compute exact baseline Avellaneda–Stoikov continuous quotes at time ``t <= T``."""
    _validate_finite_non_negative("horizon_T", horizon_T)
    _validate_finite_non_negative("current_t", current_t)
    if current_t > horizon_T:
        raise ValueError(f"current_t ({current_t}) cannot exceed horizon_T ({horizon_T})")

    tau = horizon_T - current_t
    r = reservation_price(
        fair_price=fair_price,
        inventory=inventory,
        gamma=gamma,
        sigma=sigma,
        tau_seconds=tau,
    )
    delta = optimal_half_spread(
        gamma=gamma,
        sigma=sigma,
        tau_seconds=tau,
        k=k,
        gamma_epsilon=gamma_epsilon,
    )
    return ASContinuousQuotes(
        fair_price=fair_price,
        inventory=inventory,
        gamma=gamma,
        sigma=sigma,
        k=k,
        tau_seconds=tau,
        reservation_price=r,
        half_spread=delta,
        bid=r - delta,
        ask=r + delta,
    )


def round_quotes_to_ticks(
    reservation_px: float,
    bid_half_spread: float,
    ask_half_spread: float,
    tick_size: Decimal,
    min_half_spread_ticks: int = 1,
    max_half_spread_ticks: int = 100,
) -> ASTickQuotes:
    """Map continuous reservation price and side half-spreads onto exchange ticks.

    * Bid is rounded downward (``ROUND_FLOOR``), ask is rounded upward (``ROUND_CEILING``).
    * Both side half-spreads are clamped to ``[min_half_spread_ticks, max_half_spread_ticks]``
      ticks before rounding.
    * Guarantees ``bid_price >= tick_size`` and ``bid_price < ask_price``.
    """
    if not math.isfinite(reservation_px):
        raise ValueError(f"reservation_px must be finite, got {reservation_px!r}")
    _validate_finite_non_negative("bid_half_spread", bid_half_spread)
    _validate_finite_non_negative("ask_half_spread", ask_half_spread)
    if not tick_size.is_finite() or tick_size <= Decimal("0"):
        raise ValueError(f"tick_size must be positive and finite, got {tick_size!r}")
    if min_half_spread_ticks < 1 or min_half_spread_ticks > max_half_spread_ticks:
        raise ValueError(
            f"Invalid spread tick bounds: [{min_half_spread_ticks}, {max_half_spread_ticks}]"
        )

    tick_f = float(tick_size)
    min_hs = min_half_spread_ticks * tick_f
    max_hs = max_half_spread_ticks * tick_f

    eff_bid_hs = min(max_hs, max(min_hs, bid_half_spread))
    eff_ask_hs = min(max_hs, max(min_hs, ask_half_spread))

    # Clamp reservation price floor so extreme long inventory cannot produce <= 0 prices
    safe_r = max(tick_f * (min_half_spread_ticks + 1), reservation_px)

    r_dec = quantize_to_tick(Decimal(f"{safe_r:.10f}"), tick_size, rounding=ROUND_HALF_UP)
    avg_hs_dec = quantize_to_tick(
        Decimal(f"{0.5 * (eff_bid_hs + eff_ask_hs):.10f}"),
        tick_size,
        rounding=ROUND_CEILING,
    )

    raw_bid = Decimal(f"{safe_r - eff_bid_hs:.10f}")
    raw_ask = Decimal(f"{safe_r + eff_ask_hs:.10f}")

    bid_dec = quantize_to_tick(max(tick_size, raw_bid), tick_size, rounding=ROUND_FLOOR)
    if bid_dec < tick_size:
        bid_dec = tick_size

    ask_dec = quantize_to_tick(max(bid_dec + tick_size, raw_ask), tick_size, rounding=ROUND_CEILING)
    if ask_dec <= bid_dec:
        ask_dec = bid_dec + tick_size

    return ASTickQuotes(
        reservation_price=r_dec,
        half_spread=max(tick_size, avg_hs_dec),
        bid_price=bid_dec,
        ask_price=ask_dec,
    )


def calibrate_from_events(events: Iterable[MarketEvent]) -> CalibrationSummary:
    """Empirically estimate volatility ``sigma`` and arrival sensitivity ``k`` from events.

    Uses only observable book mid-prices, spreads, and aggressive trade distances
    from contemporaneous mid-price:
    * ``realized_return_vol_per_sqrt_s``: ``sqrt(sum(r_i^2) / elapsed_s)`` across book updates.
    * ``estimated_k``: Under the risk-neutral competitive benchmark ``delta* = 1 / k``
      and exponential fill distance ``E[|trade_px - mid|] = 1 / k``, we estimate
      ``k_hat = 1 / mean_fill_or_half_spread_distance``.
    """
    book_ts: list[int] = []
    mids: list[float] = []
    half_spreads: list[float] = []
    trade_distances: list[float] = []
    total_events = 0
    current_mid: float | None = None

    for ev in events:
        total_events += 1
        if (
            ev.event_type in (MarketEventType.SNAPSHOT, MarketEventType.BOOK_UPDATE)
            and ev.best_bid is not None
            and ev.best_ask is not None
        ):
            b = float(ev.best_bid)
            a = float(ev.best_ask)
            current_mid = 0.5 * (b + a)
            book_ts.append(ev.event_timestamp_ms)
            mids.append(current_mid)
            half_spreads.append(0.5 * (a - b))
        elif ev.event_type == MarketEventType.TRADE and ev.trade is not None:
            ref_mid = current_mid
            if ref_mid is None and ev.best_bid is not None and ev.best_ask is not None:
                ref_mid = 0.5 * (float(ev.best_bid) + float(ev.best_ask))
            if ref_mid is not None:
                dist = abs(float(ev.trade.price) - ref_mid)
                if dist > 0.0:
                    trade_distances.append(dist)

    if len(mids) < 3:
        raise ValueError("At least 3 book observations are required for calibration")

    elapsed_s = (book_ts[-1] - book_ts[0]) / 1_000.0
    if elapsed_s <= 0.0:
        raise ValueError("Positive elapsed time is required for calibration")

    mid_arr = np.asarray(mids, dtype=float)
    returns = np.diff(np.log(mid_arr))
    ret_vol = math.sqrt(float(np.dot(returns, returns)) / elapsed_s)
    mean_mid = float(np.mean(mid_arr))
    price_vol = ret_vol * mean_mid
    mean_hs = float(np.mean(half_spreads))

    characteristic_distance = (
        float(np.mean(trade_distances)) if trade_distances else mean_hs
    )
    estimated_k = 1.0 / max(1e-6, characteristic_distance)

    return CalibrationSummary(
        sample_events=total_events,
        book_observations=len(mids),
        trade_observations=len(trade_distances),
        mean_mid_price=mean_mid,
        mean_half_spread=mean_hs,
        realized_return_vol_per_sqrt_s=ret_vol,
        price_vol_per_sqrt_s=price_vol,
        estimated_k=estimated_k,
    )
