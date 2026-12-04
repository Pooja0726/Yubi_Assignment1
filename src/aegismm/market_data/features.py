"""Causal market-microstructure features.

Every feature at decision time ``t`` uses only book states and trades the
ingestion gate accepted at or before ``t``. Nothing looks ahead.

Units and conventions
---------------------
* Prices are converted from ``Decimal`` to ``float`` here. Exchange-facing
  arithmetic stays in ``Decimal``. Features are statistical signals where
  float precision (~1e-16 relative) is far below tick size.
* ``realized_volatility`` is the *log-return* volatility per sqrt(second):
  ``sigma = sqrt(sum(r_i^2) / elapsed_seconds)``. This realized-variance estimator
  is not demeaned and stays correct under irregular event spacing.
* ``price_volatility = realized_volatility * mid`` is volatility in *price units*
  per sqrt(second), which is the sigma the Avellaneda-Stoikov model expects when
  time is measured in seconds.

Order Flow Imbalance (Cont, Kukanov & Stoikov, 2014), best-level form
---------------------------------------------------------------------
For consecutive accepted book states n-1 -> n with best bid/ask prices P^b, P^a
and quantities q^b, q^a::

    e_n =  1{P^b_n >= P^b_{n-1}} q^b_n - 1{P^b_n <= P^b_{n-1}} q^b_{n-1}
         - 1{P^a_n <= P^a_{n-1}} q^a_n + 1{P^a_n >= P^a_{n-1}} q^a_{n-1}

Positive ``e_n`` is net buying pressure: the bid strengthens or the ask is
depleted. OFI is the sum of ``e_n`` over the last ``ofi_window`` book updates.
The normalized OFI divides by ``sum(D_n)`` with
``D_n = q^b_n + q^b_{n-1} + q^a_n + q^a_{n-1}``. Since ``|e_n| <= D_n``, the
result is mathematically bounded in [-1, 1]. The OFI baseline is reset whenever
the book is re-synced after a disconnect, because the state before the
disconnect is not a valid predecessor.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Sequence

import numpy as np

from aegismm.config import FeatureConfig
from aegismm.market_data.orderbook import OrderBook
from aegismm.models import MarketFeatures, Side, TradeTick

# --------------------------------------------------------------------------
# Pure feature formulas (directly unit-tested)
# --------------------------------------------------------------------------


def _check_quotes(best_bid: float, best_ask: float) -> None:
    if not (math.isfinite(best_bid) and math.isfinite(best_ask)):
        raise ValueError("Quotes must be finite")
    if best_bid <= 0.0 or best_ask <= 0.0:
        raise ValueError(f"Quotes must be positive, got bid={best_bid}, ask={best_ask}")
    if best_bid > best_ask:
        raise ValueError(f"Crossed quotes: bid={best_bid} > ask={best_ask}")


def _check_qty(bid_qty: float, ask_qty: float) -> None:
    if not (math.isfinite(bid_qty) and math.isfinite(ask_qty)):
        raise ValueError("Quantities must be finite")
    if bid_qty < 0.0 or ask_qty < 0.0:
        raise ValueError(f"Quantities must be >= 0, got {bid_qty}, {ask_qty}")


def mid_price(best_bid: float, best_ask: float) -> float:
    """mid = (best_bid + best_ask) / 2."""
    _check_quotes(best_bid, best_ask)
    return (best_bid + best_ask) / 2.0


def bid_ask_spread(best_bid: float, best_ask: float) -> float:
    """spread = best_ask - best_bid."""
    _check_quotes(best_bid, best_ask)
    return best_ask - best_bid


def order_book_imbalance(bid_qty: float, ask_qty: float) -> float:
    """OBI = (q_b - q_a) / (q_b + q_a); defined as 0 when both sides are empty."""
    _check_qty(bid_qty, ask_qty)
    total = bid_qty + ask_qty
    if total <= 0.0:
        return 0.0
    return max(-1.0, min(1.0, (bid_qty - ask_qty) / total))


def microprice(best_bid: float, best_ask: float, bid_qty: float, ask_qty: float) -> float:
    """microprice = (ask * q_b + bid * q_a) / (q_b + q_a); falls back to mid if empty."""
    _check_quotes(best_bid, best_ask)
    _check_qty(bid_qty, ask_qty)
    total = bid_qty + ask_qty
    if total <= 0.0:
        return (best_bid + best_ask) / 2.0
    value = (best_ask * bid_qty + best_bid * ask_qty) / total
    # Clamp float round-off so the result never leaves [bid, ask].
    return max(best_bid, min(best_ask, value))


def log_momentum(prices: Sequence[float]) -> float:
    """ln(p_last / p_first) over the supplied causal window (0 if < 2 points)."""
    if len(prices) < 2:
        return 0.0
    first, last = prices[0], prices[-1]
    if first <= 0.0 or last <= 0.0:
        raise ValueError("Prices must be positive for log momentum")
    return math.log(last / first)


def realized_volatility(
    timestamps_ms: Sequence[int],
    prices: Sequence[float],
    default_volatility: float,
    min_volatility: float,
) -> float:
    """Realized log-return volatility per sqrt(second).

    ``sigma = sqrt(sum(r_i^2) / elapsed_seconds)``. Returns
    ``default_volatility`` when fewer than two returns exist or no time has
    elapsed. The result is floored at ``min_volatility``.
    """
    if len(timestamps_ms) != len(prices):
        raise ValueError("timestamps_ms and prices must have equal length")
    if len(prices) < 3:
        return default_volatility
    elapsed_s = (timestamps_ms[-1] - timestamps_ms[0]) / 1_000.0
    if elapsed_s <= 0.0:
        return default_volatility
    arr = np.asarray(prices, dtype=float)
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError("Prices must be finite and positive for volatility")
    returns = np.diff(np.log(arr))
    sigma = math.sqrt(float(np.dot(returns, returns)) / elapsed_s)
    return max(min_volatility, sigma)


def trade_flow_imbalance(trades: Iterable[tuple[Side, float]]) -> float:
    """TFI = (aggressive buy vol - aggressive sell vol) / total vol; 0 with no trades."""
    buy = 0.0
    sell = 0.0
    for side, qty in trades:
        if qty < 0.0:
            raise ValueError("Trade quantity must be non-negative")
        if side == Side.BUY:
            buy += qty
        else:
            sell += qty
    total = buy + sell
    if total <= 0.0:
        return 0.0
    return max(-1.0, min(1.0, (buy - sell) / total))


def ofi_contribution(
    prev_bid: float,
    prev_bid_qty: float,
    prev_ask: float,
    prev_ask_qty: float,
    bid: float,
    bid_qty: float,
    ask: float,
    ask_qty: float,
) -> tuple[float, float]:
    """Return (e_n, D_n) for one best-level book transition (see module docstring)."""
    e = 0.0
    if bid >= prev_bid:
        e += bid_qty
    if bid <= prev_bid:
        e -= prev_bid_qty
    if ask <= prev_ask:
        e -= ask_qty
    if ask >= prev_ask:
        e += prev_ask_qty
    d = bid_qty + prev_bid_qty + ask_qty + prev_ask_qty
    return e, d


# --------------------------------------------------------------------------
# Stateful causal feature engine
# --------------------------------------------------------------------------


class FeatureEngine:
    """Maintains rolling windows and emits ``MarketFeatures`` snapshots."""

    def __init__(self, config: FeatureConfig, symbol: str) -> None:
        self.config = config
        self.symbol = symbol
        history = max(config.volatility_window, config.momentum_window) + 1
        self._mid_history: deque[tuple[int, float]] = deque(maxlen=history)
        self._trades: deque[tuple[Side, float]] = deque(maxlen=config.trade_flow_window)
        self._ofi: deque[tuple[float, float]] = deque(maxlen=config.ofi_window)
        self._prev_top: tuple[float, float, float, float] | None = None

    def on_book(self, book: OrderBook, timestamp_ms: int) -> None:
        """Record a newly applied book state."""
        if not book.is_two_sided:
            self._prev_top = None
            return
        assert book.best_bid is not None and book.best_ask is not None
        bid = float(book.best_bid)
        ask = float(book.best_ask)
        bid_qty = float(book.best_bid_qty)
        ask_qty = float(book.best_ask_qty)
        self._mid_history.append((timestamp_ms, (bid + ask) / 2.0))
        if self._prev_top is not None:
            self._ofi.append(ofi_contribution(*self._prev_top, bid, bid_qty, ask, ask_qty))
        self._prev_top = (bid, bid_qty, ask, ask_qty)

    def on_trade(self, trade: TradeTick) -> None:
        """Record an accepted public trade print."""
        self._trades.append((trade.aggressor_side, float(trade.quantity)))

    def reset_flow_baseline(self) -> None:
        """Drop the OFI predecessor state (called on disconnect / resync)."""
        self._prev_top = None
        self._ofi.clear()

    def compute(
        self,
        book: OrderBook,
        timestamp_ms: int,
        data_age_ms: int,
        is_valid: bool,
    ) -> MarketFeatures | None:
        """Compute the feature vector at ``timestamp_ms``; None if book is not two-sided."""
        if not book.is_two_sided:
            return None
        assert book.best_bid is not None and book.best_ask is not None
        cfg = self.config
        bid = float(book.best_bid)
        ask = float(book.best_ask)
        bid_qty = float(book.best_bid_qty)
        ask_qty = float(book.best_ask_qty)

        mid = mid_price(bid, ask)
        spread = bid_ask_spread(bid, ask)
        # Prefer exact Decimal arithmetic for the tick-grid quantities, then convert.
        mid = float((book.best_bid + book.best_ask) / 2)
        spread = float(book.best_ask - book.best_bid)
        obi = order_book_imbalance(bid_qty, ask_qty)
        micro = microprice(bid, ask, bid_qty, ask_qty)

        history = list(self._mid_history)
        mom_window = history[-(cfg.momentum_window + 1) :]
        vol_window = history[-(cfg.volatility_window + 1) :]
        momentum = log_momentum([m for _, m in mom_window])
        vol = realized_volatility(
            [t for t, _ in vol_window],
            [m for _, m in vol_window],
            cfg.default_volatility,
            cfg.min_volatility,
        )

        ofi_sum = sum(e for e, _ in self._ofi)
        depth_sum = sum(d for _, d in self._ofi)
        normalized_ofi = 0.0 if depth_sum <= 0.0 else max(-1.0, min(1.0, ofi_sum / depth_sum))

        return MarketFeatures(
            timestamp_ms=timestamp_ms,
            symbol=self.symbol,
            best_bid=book.best_bid,
            best_ask=book.best_ask,
            best_bid_qty=book.best_bid_qty,
            best_ask_qty=book.best_ask_qty,
            mid_price=mid,
            spread=spread,
            spread_bps=spread / mid * 10_000.0,
            order_book_imbalance=obi,
            microprice=micro,
            microprice_deviation=(micro - mid) / mid * 10_000.0,
            momentum=momentum,
            realized_volatility=vol,
            price_volatility=vol * mid,
            trade_flow_imbalance=trade_flow_imbalance(self._trades),
            order_flow_imbalance=ofi_sum,
            normalized_ofi=normalized_ofi,
            data_age_ms=max(0, data_age_ms),
            is_valid=is_valid,
        )
