"""Deterministic stochastic market simulator supporting 10 adversarial regimes.

All stochastic transitions use an isolated ``numpy.random.Generator`` seeded from
``SimulatorConfig.seed`` for exact reproducibility without mutating global RNG state.
Emitted ``MarketEvent`` objects expose strictly causal, publicly observable market
data (order-book levels and trade prints) with no future-information leakage.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Iterable, Mapping
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from aegismm.config import SimulatorConfig
from aegismm.models import (
    MarketEvent,
    MarketEventType,
    PriceLevel,
    ScenarioType,
    Side,
    TradeTick,
    quantize_to_lot,
    quantize_to_tick,
)

CSV_COLUMNS = [
    "event_id",
    "sequence_id",
    "symbol",
    "event_type",
    "event_timestamp_ms",
    "received_timestamp_ms",
    "best_bid",
    "best_bid_qty",
    "best_ask",
    "best_ask_qty",
    "trade_price",
    "trade_qty",
    "trade_side",
    "last_trade_price",
    "regime",
]


class MarketSimulator:
    """Configurable stochastic market-data generator across 10 market regimes."""

    def __init__(self, config: SimulatorConfig | None = None) -> None:
        self.config = config or SimulatorConfig()
        self._rng = np.random.default_rng(self.config.seed)

    def generate_events(self) -> list[MarketEvent]:
        """Generate a complete deterministic sequence of market events."""
        cfg = self.config
        rng = np.random.default_rng(cfg.seed)
        dt_seconds = cfg.step_ms / 1_000.0
        sqrt_dt = math.sqrt(dt_seconds)
        tick_f = float(cfg.tick_size)

        latent_mid = float(cfg.initial_mid_price)
        public_mid = latent_mid
        min_valid_mid = max(tick_f * 10.0, 0.01)

        inst_vol = cfg.base_volatility_per_sqrt_s
        if cfg.scenario == ScenarioType.HIGH_VOLATILITY:
            inst_vol *= cfg.high_vol_multiplier

        shock_start = int(cfg.num_steps * cfg.shock_step_fraction)
        shock_end = min(cfg.num_steps - 1, shock_start + cfg.shock_duration_steps)
        per_step_shock_return = (
            math.log(1.0 + cfg.shock_magnitude_pct) / cfg.shock_duration_steps
            if cfg.scenario == ScenarioType.SUDDEN_SPIKE
            else math.log(1.0 - cfg.shock_magnitude_pct) / cfg.shock_duration_steps
        )

        disconnect_start = int(cfg.num_steps * cfg.disconnect_start_fraction)
        disconnect_end = min(
            cfg.num_steps - 2,
            disconnect_start + cfg.disconnect_duration_steps,
        )

        toxic_burst_remaining = 0
        toxic_direction = 0

        events: list[MarketEvent] = []
        seq_id = 0
        last_trade_price: Decimal | None = None

        for step in range(cfg.num_steps):
            ts_ms = cfg.start_timestamp_ms + step * cfg.step_ms

            # Handle exchange interruption window
            if cfg.scenario == ScenarioType.EXCHANGE_INTERRUPTION:
                if step == disconnect_start:
                    seq_id += 1
                    events.append(
                        MarketEvent(
                            event_id=f"evt-{cfg.seed}-{seq_id}",
                            sequence_id=seq_id,
                            symbol=cfg.symbol,
                            event_type=MarketEventType.DISCONNECT,
                            event_timestamp_ms=ts_ms,
                            received_timestamp_ms=ts_ms,
                            last_trade_price=last_trade_price,
                            regime=cfg.scenario,
                        )
                    )
                    continue
                if disconnect_start < step < disconnect_end:
                    # Underlying price continues moving during outage -> gap at reconnect
                    outage_shock = rng.normal(
                        0.0, cfg.base_volatility_per_sqrt_s * 1.8 * sqrt_dt
                    )
                    latent_mid = max(min_valid_mid, latent_mid * math.exp(outage_shock))
                    public_mid = latent_mid
                    continue
                if step == disconnect_end:
                    seq_id += 1
                    events.append(
                        MarketEvent(
                            event_id=f"evt-{cfg.seed}-{seq_id}",
                            sequence_id=seq_id,
                            symbol=cfg.symbol,
                            event_type=MarketEventType.RECONNECT,
                            event_timestamp_ms=ts_ms,
                            received_timestamp_ms=ts_ms,
                            last_trade_price=last_trade_price,
                            regime=cfg.scenario,
                        )
                    )

            # Determine step drift, volatility, spread multiplier, depth scale, and flow bias
            drift_per_s = cfg.base_drift_per_s
            step_vol = cfg.base_volatility_per_sqrt_s
            spread_mult = 1.0
            bid_qty_bias = 1.0
            ask_qty_bias = 1.0
            qty_scale = 1.0
            buy_prob = 0.50
            trade_prob = cfg.trade_probability

            if cfg.scenario == ScenarioType.BULLISH:
                drift_per_s = cfg.trend_drift_per_s
                buy_prob = 0.68
                bid_qty_bias = 1.35
                ask_qty_bias = 0.80
            elif cfg.scenario == ScenarioType.BEARISH:
                drift_per_s = -cfg.trend_drift_per_s
                buy_prob = 0.32
                bid_qty_bias = 0.80
                ask_qty_bias = 1.35
            elif cfg.scenario == ScenarioType.HIGH_VOLATILITY:
                # Mean-reverting stochastic volatility clustering
                vol_shock = abs(rng.normal(0.0, 0.35))
                target_vol = cfg.base_volatility_per_sqrt_s * cfg.high_vol_multiplier
                inst_vol = 0.75 * inst_vol + 0.25 * target_vol * (0.7 + vol_shock)
                step_vol = inst_vol
                spread_mult = 1.8 + min(2.0, inst_vol / cfg.base_volatility_per_sqrt_s * 0.4)
                trade_prob = min(0.90, cfg.trade_probability * 1.3)
            elif cfg.scenario == ScenarioType.THIN_LIQUIDITY:
                qty_scale = cfg.thin_liquidity_qty_scale
                spread_mult = float(cfg.thin_liquidity_spread_multiplier)
                step_vol = cfg.base_volatility_per_sqrt_s * 1.35
            elif cfg.scenario in (ScenarioType.SUDDEN_CRASH, ScenarioType.SUDDEN_SPIKE):
                if shock_start <= step < shock_end:
                    step_vol = cfg.base_volatility_per_sqrt_s * 3.0
                    spread_mult = 2.8
                    qty_scale = 0.45
                    trade_prob = 0.92
                    if cfg.scenario == ScenarioType.SUDDEN_CRASH:
                        buy_prob = 0.12
                        bid_qty_bias = 0.40
                        ask_qty_bias = 1.80
                    else:
                        buy_prob = 0.88
                        bid_qty_bias = 1.80
                        ask_qty_bias = 0.40
                elif step >= shock_end:
                    # Elevated residual volatility after shock
                    decay = math.exp(-(step - shock_end) / 40.0)
                    step_vol = cfg.base_volatility_per_sqrt_s * (1.0 + 1.5 * decay)
                    spread_mult = 1.0 + 1.2 * decay
            elif cfg.scenario == ScenarioType.TOXIC_ORDER_FLOW:
                if toxic_burst_remaining <= 0:
                    if rng.random() < cfg.toxic_burst_probability:
                        toxic_burst_remaining = cfg.toxic_burst_length
                        toxic_direction = 1 if rng.random() < 0.5 else -1
                if toxic_burst_remaining > 0:
                    toxic_burst_remaining -= 1
                    # Informed traders know latent value is shifting before public book adjusts
                    informed_step_ret = toxic_direction * (cfg.toxic_jump_bps_per_step / 10_000.0)
                    latent_mid = max(min_valid_mid, latent_mid * math.exp(informed_step_ret))
                    # Public mid lags latent_mid, creating adverse selection for passive quotes
                    public_mid = 0.55 * public_mid + 0.45 * latent_mid
                    buy_prob = 0.88 if toxic_direction > 0 else 0.12
                    bid_qty_bias = 1.75 if toxic_direction > 0 else 0.35
                    ask_qty_bias = 0.35 if toxic_direction > 0 else 1.75
                    trade_prob = 0.90
                    step_vol = cfg.base_volatility_per_sqrt_s * 1.5
                else:
                    # Public mid catches up to latent mid between toxic bursts
                    public_mid = 0.30 * public_mid + 0.70 * latent_mid

            # Evolve latent price (and public mid unless lagged in active toxic burst)
            noise = rng.normal(0.0, step_vol * sqrt_dt)
            step_return = drift_per_s * dt_seconds + noise
            if cfg.scenario in (ScenarioType.SUDDEN_CRASH, ScenarioType.SUDDEN_SPIKE):
                if shock_start <= step < shock_end:
                    step_return += per_step_shock_return

            latent_mid = max(min_valid_mid, latent_mid * math.exp(step_return))
            if cfg.scenario != ScenarioType.TOXIC_ORDER_FLOW or toxic_burst_remaining == 0:
                public_mid = latent_mid

            # Build tick-aligned L2 bids and asks around public_mid
            bids, asks = self._build_order_book(
                rng=rng,
                mid_price=public_mid,
                spread_mult=spread_mult,
                qty_scale=qty_scale,
                bid_qty_bias=bid_qty_bias,
                ask_qty_bias=ask_qty_bias,
            )

            # Determine receipt timestamp (normal vs delayed market data)
            recv_ts_ms = ts_ms
            if cfg.scenario == ScenarioType.DELAYED_MARKET_DATA:
                if rng.random() < cfg.delay_stale_probability:
                    stale_delay = int(rng.integers(2_200, cfg.delay_max_stale_ms + 1))
                    recv_ts_ms = ts_ms + stale_delay
                else:
                    recv_ts_ms = ts_ms + int(rng.integers(1, 50))

            seq_id += 1
            event_type = (
                MarketEventType.SNAPSHOT
                if step == 0 or (
                    cfg.scenario == ScenarioType.EXCHANGE_INTERRUPTION
                    and step == disconnect_end
                )
                else MarketEventType.BOOK_UPDATE
            )
            book_event = MarketEvent(
                event_id=f"evt-{cfg.seed}-{seq_id}",
                sequence_id=seq_id,
                symbol=cfg.symbol,
                event_type=event_type,
                event_timestamp_ms=ts_ms,
                received_timestamp_ms=recv_ts_ms,
                bids=bids,
                asks=asks,
                last_trade_price=last_trade_price,
                regime=cfg.scenario,
            )
            events.append(book_event)

            # Optionally emit an aggressive trade print
            if rng.random() < trade_prob:
                aggressor = Side.BUY if rng.random() < buy_prob else Side.SELL
                raw_trade_qty = max(
                    float(cfg.lot_size),
                    float(rng.exponential(scale=max(1.0, cfg.base_level_qty * 0.22 * qty_scale))),
                )
                if cfg.scenario == ScenarioType.TOXIC_ORDER_FLOW and toxic_burst_remaining > 0:
                    raw_trade_qty *= 1.8
                trade_qty = quantize_to_lot(Decimal(str(raw_trade_qty)), cfg.lot_size)
                if trade_qty <= Decimal("0"):
                    trade_qty = cfg.lot_size

                trade_price = asks[0].price if aggressor == Side.BUY else bids[0].price
                last_trade_price = trade_price

                # Price impact feedback in thin liquidity
                if cfg.scenario == ScenarioType.THIN_LIQUIDITY:
                    impact_sign = 1.0 if aggressor == Side.BUY else -1.0
                    impact_return = impact_sign * 0.0004 * min(5.0, float(trade_qty) / 5.0)
                    latent_mid = max(min_valid_mid, latent_mid * math.exp(impact_return))
                    public_mid = latent_mid

                seq_id += 1
                trade_ts = ts_ms + max(1, cfg.step_ms // 4)
                trade_recv_ts = trade_ts + (recv_ts_ms - ts_ms)
                trade_event = MarketEvent(
                    event_id=f"evt-{cfg.seed}-{seq_id}",
                    sequence_id=seq_id,
                    symbol=cfg.symbol,
                    event_type=MarketEventType.TRADE,
                    event_timestamp_ms=trade_ts,
                    received_timestamp_ms=trade_recv_ts,
                    bids=bids,
                    asks=asks,
                    trade=TradeTick(
                        price=trade_price,
                        quantity=trade_qty,
                        aggressor_side=aggressor,
                    ),
                    last_trade_price=last_trade_price,
                    regime=cfg.scenario,
                )
                events.append(trade_event)

        # Inject duplicate and out-of-order deliveries for DELAYED_MARKET_DATA scenario
        if cfg.scenario == ScenarioType.DELAYED_MARKET_DATA:
            events = self._apply_network_anomalies(events, rng)

        return events

    def _build_order_book(
        self,
        rng: np.random.Generator,
        mid_price: float,
        spread_mult: float,
        qty_scale: float,
        bid_qty_bias: float,
        ask_qty_bias: float,
    ) -> tuple[tuple[PriceLevel, ...], tuple[PriceLevel, ...]]:
        """Construct strictly ordered, uncrossed L2 bid and ask levels snapped to tick_size."""
        cfg = self.config
        tick = cfg.tick_size
        lot = cfg.lot_size

        jitter_ticks = int(rng.integers(0, 2))
        base_ticks = int(round(cfg.base_half_spread_ticks * spread_mult))
        half_spread_ticks = max(1, base_ticks + jitter_ticks)
        half_spread = Decimal(half_spread_ticks) * tick

        mid_dec = quantize_to_tick(Decimal(f"{mid_price:.8f}"), tick, rounding=ROUND_HALF_UP)
        best_bid = quantize_to_tick(mid_dec - half_spread, tick, rounding=ROUND_FLOOR)
        best_ask = quantize_to_tick(mid_dec + half_spread, tick, rounding=ROUND_CEILING)

        if best_bid <= Decimal("0"):
            best_bid = tick
        if best_ask <= best_bid:
            best_ask = best_bid + tick

        bids: list[PriceLevel] = []
        asks: list[PriceLevel] = []
        for level in range(cfg.book_depth_levels):
            level_offset = Decimal(level) * tick
            bid_px = best_bid - level_offset
            ask_px = best_ask + level_offset

            depth_factor = 1.0 + 0.35 * level
            bid_mean_qty = max(1.0, cfg.base_level_qty * qty_scale * bid_qty_bias * depth_factor)
            ask_mean_qty = max(1.0, cfg.base_level_qty * qty_scale * ask_qty_bias * depth_factor)
            raw_bid_qty = max(
                float(lot),
                float(rng.lognormal(mean=math.log(bid_mean_qty), sigma=0.35)),
            )
            raw_ask_qty = max(
                float(lot),
                float(rng.lognormal(mean=math.log(ask_mean_qty), sigma=0.35)),
            )

            bid_qty = max(lot, quantize_to_lot(Decimal(f"{raw_bid_qty:.6f}"), lot))
            ask_qty = max(lot, quantize_to_lot(Decimal(f"{raw_ask_qty:.6f}"), lot))

            if bid_px > Decimal("0"):
                bids.append(PriceLevel(price=bid_px, quantity=bid_qty))
            asks.append(PriceLevel(price=ask_px, quantity=ask_qty))

        return tuple(bids), tuple(asks)

    def _apply_network_anomalies(
        self,
        events: list[MarketEvent],
        rng: np.random.Generator,
    ) -> list[MarketEvent]:
        """Inject out-of-order deliveries and duplicate event IDs deterministically."""
        cfg = self.config
        result = list(events)

        # Out-of-order swaps (skip index 0 so initial snapshot stays first)
        i = 1
        while i < len(result) - 1:
            if rng.random() < cfg.delay_out_of_order_probability:
                result[i], result[i + 1] = result[i + 1], result[i]
                i += 2
            else:
                i += 1

        # Duplicate event injection
        with_dups: list[MarketEvent] = []
        for event in result:
            with_dups.append(event)
            if rng.random() < cfg.delay_duplicate_probability:
                with_dups.append(event)
        return with_dups


def events_to_dataframe(events: Iterable[MarketEvent]) -> pd.DataFrame:
    """Convert MarketEvent sequence into a flat tabular DataFrame for CSV/analytics."""
    rows: list[dict[str, object]] = []
    for ev in events:
        rows.append(
            {
                "event_id": ev.event_id,
                "sequence_id": ev.sequence_id,
                "symbol": ev.symbol,
                "event_type": ev.event_type.value,
                "event_timestamp_ms": ev.event_timestamp_ms,
                "received_timestamp_ms": ev.received_timestamp_ms,
                "best_bid": str(ev.best_bid) if ev.best_bid is not None else "",
                "best_bid_qty": str(ev.best_bid_qty) if ev.bids else "",
                "best_ask": str(ev.best_ask) if ev.best_ask is not None else "",
                "best_ask_qty": str(ev.best_ask_qty) if ev.asks else "",
                "trade_price": str(ev.trade.price) if ev.trade is not None else "",
                "trade_qty": str(ev.trade.quantity) if ev.trade is not None else "",
                "trade_side": ev.trade.aggressor_side.value if ev.trade is not None else "",
                "last_trade_price": (
                    str(ev.last_trade_price) if ev.last_trade_price is not None else ""
                ),
                "regime": ev.regime.value if ev.regime is not None else "",
            }
        )
    return pd.DataFrame(rows, columns=CSV_COLUMNS)


def save_events_csv(events: Iterable[MarketEvent], path: Path | str) -> Path:
    """Persist simulated market events to CSV."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = events_to_dataframe(events)
    df.to_csv(output_path, index=False)
    return output_path


def csv_row_to_payload(row: Mapping[str, str | None]) -> dict[str, Any]:
    """Map one CSV row to the documented JSON wire payload (no type coercion).

    Values stay as strings, so that schema validation happens in exactly one
    place: ``MarketEvent.model_validate`` inside the ingestion gate. A partially
    filled level or trade (for example a price without a quantity) produces an
    invalid payload, which is rejected for that row only.
    """

    def get(key: str) -> str | None:
        value = row.get(key)
        if value is None:
            return None
        value = value.strip()
        return value or None

    payload: dict[str, Any] = {
        "event_id": get("event_id"),
        "sequence_id": get("sequence_id"),
        "symbol": get("symbol"),
        "event_type": get("event_type"),
        "event_timestamp_ms": get("event_timestamp_ms"),
        "received_timestamp_ms": get("received_timestamp_ms"),
    }
    if get("best_bid") is not None or get("best_bid_qty") is not None:
        payload["bids"] = [{"price": get("best_bid"), "quantity": get("best_bid_qty")}]
    if get("best_ask") is not None or get("best_ask_qty") is not None:
        payload["asks"] = [{"price": get("best_ask"), "quantity": get("best_ask_qty")}]
    if any(get(k) is not None for k in ("trade_price", "trade_qty", "trade_side")):
        payload["trade"] = {
            "price": get("trade_price"),
            "quantity": get("trade_qty"),
            "aggressor_side": get("trade_side"),
        }
    if get("last_trade_price") is not None:
        payload["last_trade_price"] = get("last_trade_price")
    if get("regime") is not None:
        payload["regime"] = get("regime")
    return payload


def load_events_csv(path: Path | str) -> list[MarketEvent]:
    """Strictly load a CSV produced by ``save_events_csv`` (raises on any bad row).

    CSV files store top-of-book (L1) only. For tolerant, row-by-row replay through
    the ingestion gate, use ``aegismm.market_data.sources.CsvReplaySource``.
    """
    with Path(path).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return [MarketEvent.model_validate(csv_row_to_payload(row)) for row in rows]


def generate_sample_dataset(output_path: Path | str, seed: int = 42, num_steps: int = 400) -> Path:
    """Generate the repository's deterministic sample market dataset CSV."""
    cfg = SimulatorConfig(
        scenario=ScenarioType.NORMAL,
        seed=seed,
        num_steps=num_steps,
    )
    simulator = MarketSimulator(cfg)
    events = simulator.generate_events()
    return save_events_csv(events, output_path)
