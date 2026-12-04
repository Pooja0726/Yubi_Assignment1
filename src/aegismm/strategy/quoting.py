"""Market-making quote generation strategies (Agents A, B, and C).

Three strategies share a single ``QuotingStrategy`` interface so they can be
evaluated head-to-head on identical event streams in backtesting and live replay:

* ``FixedSpreadQuoter`` (Agent A): Symmetric fixed tick spread around mid-price;
  ignores inventory, volatility, and toxicity.
* ``BasicASQuoter`` (Agent B): Baseline Avellaneda–Stoikov reservation price and
  volatility-sensitive half-spread around mid-price; inventory-aware, toxicity-blind.
* ``AdaptiveQuoter`` (Agent C – AegisMM): Combines microprice + momentum fair value,
  Avellaneda–Stoikov inventory skew and volatility scaling, market-spread awareness,
  and asymmetric bid/ask toxicity response (spread widening, size scaling, and
  vulnerable-quote cancellation/pause).

All quoters immediately cancel both sides when ``features.is_valid`` is False
(e.g., stale market data). Independent pre-trade risk limits are enforced
downstream by ``aegismm.risk.risk_manager.RiskManager``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from decimal import ROUND_HALF_UP, Decimal

from aegismm.config import ExchangeConfig, StrategyConfig
from aegismm.models import (
    MarketFeatures,
    QuoteIntent,
    ToxicitySignal,
    quantize_to_lot,
    quantize_to_tick,
)
from aegismm.strategy.avellaneda_stoikov import (
    compute_continuous_quotes,
    round_quotes_to_ticks,
)
from aegismm.strategy.fair_value import FairValueEstimator

ZERO = Decimal("0")


def _clamp_post_only(
    bid_price: Decimal,
    ask_price: Decimal,
    best_bid: Decimal,
    best_ask: Decimal,
    tick_size: Decimal,
) -> tuple[Decimal, Decimal]:
    """Clamp passive maker quotes so they do not cross opposing public top-of-book.

    A passive market maker joins or improves inside quotes (``bid <= best_ask - tick``
    and ``ask >= best_bid + tick``) to capture maker spread rather than crossing the
    book as an aggressive liquidity taker. Guarantees ``bid < ask``.
    """
    clamped_bid = min(bid_price, best_ask - tick_size)
    clamped_bid = max(tick_size, clamped_bid)
    clamped_ask = max(ask_price, best_bid + tick_size)
    if clamped_ask <= clamped_bid:
        clamped_ask = clamped_bid + tick_size
    return clamped_bid, clamped_ask


def _stale_quote_intent(features: MarketFeatures, tick_size: Decimal) -> QuoteIntent:
    mid_dec = quantize_to_tick(
        Decimal(f"{features.mid_price:.10f}"), tick_size, rounding=ROUND_HALF_UP
    )
    half_sp_dec = max(
        tick_size,
        quantize_to_tick(
            Decimal(f"{0.5 * features.spread:.10f}"), tick_size, rounding=ROUND_HALF_UP
        ),
    )
    return QuoteIntent(
        timestamp_ms=features.timestamp_ms,
        symbol=features.symbol,
        fair_price=mid_dec,
        reservation_price=mid_dec,
        half_spread=half_sp_dec,
        bid_price=None,
        bid_quantity=ZERO,
        ask_price=None,
        ask_quantity=ZERO,
        cancel_bid=True,
        cancel_ask=True,
        reason="stale_or_invalid_market_data",
    )


class QuotingStrategy(ABC):
    """Common interface for all benchmarked and live quoting agents."""

    name: str = "base"

    @abstractmethod
    def generate_quotes(
        self,
        features: MarketFeatures,
        inventory: Decimal,
        toxicity: ToxicitySignal | None = None,
        elapsed_seconds: float = 0.0,
    ) -> QuoteIntent:
        """Produce a tick-aligned ``QuoteIntent`` from current market state."""


class FixedSpreadQuoter(QuotingStrategy):
    """Agent A: Fixed symmetric spread around mid-price (inventory- and toxicity-blind)."""

    name = "fixed_spread"

    def __init__(
        self,
        strategy_config: StrategyConfig | None = None,
        exchange_config: ExchangeConfig | None = None,
    ) -> None:
        self.strategy_config = strategy_config or StrategyConfig()
        self.exchange_config = exchange_config or ExchangeConfig()

    def generate_quotes(
        self,
        features: MarketFeatures,
        inventory: Decimal,
        toxicity: ToxicitySignal | None = None,
        elapsed_seconds: float = 0.0,
    ) -> QuoteIntent:
        del inventory, toxicity, elapsed_seconds
        tick = self.exchange_config.tick_size
        lot = self.exchange_config.lot_size
        if not features.is_valid:
            return _stale_quote_intent(features, tick)

        fixed_hs = float(self.strategy_config.fixed_half_spread_ticks) * float(tick)
        rounded = round_quotes_to_ticks(
            reservation_px=features.mid_price,
            bid_half_spread=fixed_hs,
            ask_half_spread=fixed_hs,
            tick_size=tick,
            min_half_spread_ticks=self.strategy_config.min_half_spread_ticks,
            max_half_spread_ticks=self.strategy_config.max_half_spread_ticks,
        )
        qty = quantize_to_lot(self.strategy_config.base_order_qty, lot)
        return QuoteIntent(
            timestamp_ms=features.timestamp_ms,
            symbol=features.symbol,
            fair_price=rounded.reservation_price,
            reservation_price=rounded.reservation_price,
            half_spread=rounded.half_spread,
            bid_price=rounded.bid_price if qty > ZERO else None,
            bid_quantity=qty,
            ask_price=rounded.ask_price if qty > ZERO else None,
            ask_quantity=qty,
            cancel_bid=qty <= ZERO,
            cancel_ask=qty <= ZERO,
            reason="fixed_symmetric_spread",
        )


class BasicASQuoter(QuotingStrategy):
    """Agent B: Classic Avellaneda–Stoikov strategy around mid-price (toxicity-blind)."""

    name = "basic_avellaneda_stoikov"

    def __init__(
        self,
        strategy_config: StrategyConfig | None = None,
        exchange_config: ExchangeConfig | None = None,
    ) -> None:
        self.strategy_config = strategy_config or StrategyConfig()
        self.exchange_config = exchange_config or ExchangeConfig()

    def _remaining_horizon(self, elapsed_seconds: float) -> tuple[float, float]:
        horizon = self.strategy_config.horizon_seconds
        if self.strategy_config.use_rolling_horizon:
            return horizon, 0.0
        clamped_t = min(horizon, max(0.0, elapsed_seconds))
        return horizon, clamped_t

    def generate_quotes(
        self,
        features: MarketFeatures,
        inventory: Decimal,
        toxicity: ToxicitySignal | None = None,
        elapsed_seconds: float = 0.0,
    ) -> QuoteIntent:
        del toxicity
        tick = self.exchange_config.tick_size
        lot = self.exchange_config.lot_size
        if not features.is_valid:
            return _stale_quote_intent(features, tick)

        horizon_T, current_t = self._remaining_horizon(elapsed_seconds)
        cont = compute_continuous_quotes(
            fair_price=features.mid_price,
            inventory=float(inventory),
            gamma=self.strategy_config.gamma,
            sigma=features.price_volatility,
            k=self.strategy_config.order_arrival_k,
            horizon_T=horizon_T,
            current_t=current_t,
            gamma_epsilon=self.strategy_config.gamma_epsilon,
        )
        rounded = round_quotes_to_ticks(
            reservation_px=cont.reservation_price,
            bid_half_spread=cont.half_spread,
            ask_half_spread=cont.half_spread,
            tick_size=tick,
            min_half_spread_ticks=self.strategy_config.min_half_spread_ticks,
            max_half_spread_ticks=self.strategy_config.max_half_spread_ticks,
        )
        bid_px, ask_px = _clamp_post_only(
            rounded.bid_price,
            rounded.ask_price,
            features.best_bid,
            features.best_ask,
            tick,
        )
        fair_dec = quantize_to_tick(
            Decimal(f"{features.mid_price:.10f}"), tick, rounding=ROUND_HALF_UP
        )
        qty = quantize_to_lot(self.strategy_config.base_order_qty, lot)
        return QuoteIntent(
            timestamp_ms=features.timestamp_ms,
            symbol=features.symbol,
            fair_price=fair_dec,
            reservation_price=rounded.reservation_price,
            half_spread=rounded.half_spread,
            bid_price=bid_px if qty > ZERO else None,
            bid_quantity=qty,
            ask_price=ask_px if qty > ZERO else None,
            ask_quantity=qty,
            cancel_bid=qty <= ZERO,
            cancel_ask=qty <= ZERO,
            reason="basic_avellaneda_stoikov",
        )


class AdaptiveQuoter(QuotingStrategy):
    """Agent C (AegisMM): Fair-value + Avellaneda–Stoikov + asymmetric toxicity adaptation."""

    name = "aegismm_adaptive"

    def __init__(
        self,
        strategy_config: StrategyConfig | None = None,
        exchange_config: ExchangeConfig | None = None,
    ) -> None:
        self.strategy_config = strategy_config or StrategyConfig()
        self.exchange_config = exchange_config or ExchangeConfig()
        self.fair_value_estimator = FairValueEstimator(self.strategy_config)

    def _remaining_horizon(self, elapsed_seconds: float) -> tuple[float, float]:
        horizon = self.strategy_config.horizon_seconds
        if self.strategy_config.use_rolling_horizon:
            return horizon, 0.0
        clamped_t = min(horizon, max(0.0, elapsed_seconds))
        return horizon, clamped_t

    def generate_quotes(
        self,
        features: MarketFeatures,
        inventory: Decimal,
        toxicity: ToxicitySignal | None = None,
        elapsed_seconds: float = 0.0,
    ) -> QuoteIntent:
        tick = self.exchange_config.tick_size
        lot = self.exchange_config.lot_size
        if not features.is_valid:
            return _stale_quote_intent(features, tick)

        fv = self.fair_value_estimator.estimate(features)
        horizon_T, current_t = self._remaining_horizon(elapsed_seconds)

        cont = compute_continuous_quotes(
            fair_price=fv.fair_price,
            inventory=float(inventory),
            gamma=self.strategy_config.gamma,
            sigma=features.price_volatility,
            k=self.strategy_config.order_arrival_k,
            horizon_T=horizon_T,
            current_t=current_t,
            gamma_epsilon=self.strategy_config.gamma_epsilon,
        )

        # Anchor baseline half-spread against observed market width when spreads blow out
        market_floor_hs = (
            0.5 * features.spread * self.strategy_config.market_half_spread_floor_ratio
        )
        base_hs = max(cont.half_spread, market_floor_hs)

        bid_hs = base_hs
        ask_hs = base_hs
        base_qty_f = float(self.strategy_config.base_order_qty)
        bid_qty_f = base_qty_f
        ask_qty_f = base_qty_f
        pause_bid = False
        pause_ask = False
        reason = "adaptive_normal"

        if toxicity is not None:
            bid_tox = toxicity.bid_toxicity
            ask_tox = toxicity.ask_toxicity
            bid_hs *= bid_tox.spread_multiplier
            ask_hs *= ask_tox.spread_multiplier
            bid_qty_f *= bid_tox.size_multiplier
            ask_qty_f *= ask_tox.size_multiplier
            pause_bid = bid_tox.pause_quoting
            pause_ask = ask_tox.pause_quoting
            reason = f"adaptive_tox_{toxicity.overall_level.value.lower()}"

        rounded = round_quotes_to_ticks(
            reservation_px=cont.reservation_price,
            bid_half_spread=bid_hs,
            ask_half_spread=ask_hs,
            tick_size=tick,
            min_half_spread_ticks=self.strategy_config.min_half_spread_ticks,
            max_half_spread_ticks=self.strategy_config.max_half_spread_ticks,
        )
        bid_px, ask_px = _clamp_post_only(
            rounded.bid_price,
            rounded.ask_price,
            features.best_bid,
            features.best_ask,
            tick,
        )

        bid_qty = (
            ZERO
            if pause_bid
            else quantize_to_lot(Decimal(f"{max(0.0, bid_qty_f):.8f}"), lot)
        )
        ask_qty = (
            ZERO
            if pause_ask
            else quantize_to_lot(Decimal(f"{max(0.0, ask_qty_f):.8f}"), lot)
        )

        cancel_bid = pause_bid or bid_qty <= ZERO
        cancel_ask = pause_ask or ask_qty <= ZERO
        fair_dec = quantize_to_tick(
            Decimal(f"{fv.fair_price:.10f}"), tick, rounding=ROUND_HALF_UP
        )

        return QuoteIntent(
            timestamp_ms=features.timestamp_ms,
            symbol=features.symbol,
            fair_price=fair_dec,
            reservation_price=rounded.reservation_price,
            half_spread=rounded.half_spread,
            bid_price=None if cancel_bid else bid_px,
            bid_quantity=ZERO if cancel_bid else bid_qty,
            ask_price=None if cancel_ask else ask_px,
            ask_quantity=ZERO if cancel_ask else ask_qty,
            cancel_bid=cancel_bid,
            cancel_ask=cancel_ask,
            reason=reason,
        )
