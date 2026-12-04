"""Live trading runtime driving REST snapshots, WebSocket broadcast, and WS ingest.

Runs ``AdaptiveQuoter`` (AegisMM) as the primary live agent alongside synchronized
shadow instances of ``FixedSpreadQuoter`` and ``BasicASQuoter`` on the exact same
incoming market-event stream so ``GET /comparison`` and ``WS /ws/live`` report
genuine real-time strategy comparisons with zero fabricated data.
"""

from __future__ import annotations

import asyncio
import logging
import math
import threading
from collections import deque
from decimal import Decimal
from typing import Any

import numpy as np

from aegismm.analytics.backtest import AgentRunner
from aegismm.config import AegisMMConfig
from aegismm.market_data.feed import FeedDecision, IngestItem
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
from aegismm.strategy.quoting import (
    AdaptiveQuoter,
    BasicASQuoter,
    FixedSpreadQuoter,
)

LOGGER = logging.getLogger(__name__)


class LiveMarketStreamGenerator:
    """Incremental stochastic market-event generator supporting live regime switching."""

    def __init__(self, config: AegisMMConfig) -> None:
        self.config = config
        self.scenario: ScenarioType = config.simulator.scenario
        self._rng = np.random.default_rng(config.simulator.seed)
        self._step: int = 0
        self._seq_id: int = 0
        self._ts_ms: int = config.simulator.start_timestamp_ms
        self._latent_mid: float = float(config.simulator.initial_mid_price)
        self._public_mid: float = self._latent_mid
        self._inst_vol: float = config.simulator.base_volatility_per_sqrt_s
        self._last_trade_price: Decimal | None = None
        self._toxic_rem: int = 0
        self._toxic_dir: int = 1
        self._shock_rem: int = 0
        self._disconnect_rem: int = 0
        self._needs_snapshot: bool = True

    def set_scenario(self, scenario: ScenarioType) -> None:
        self.scenario = scenario
        if scenario in (ScenarioType.SUDDEN_CRASH, ScenarioType.SUDDEN_SPIKE):
            self._shock_rem = self.config.simulator.shock_duration_steps
        elif scenario == ScenarioType.EXCHANGE_INTERRUPTION:
            self._disconnect_rem = 6

    def next_events(self) -> list[MarketEvent]:
        """Advance one simulation step and return 1–2 causal ``MarketEvent`` objects."""
        sim = self.config.simulator
        tick = self.config.exchange.tick_size
        lot = self.config.exchange.lot_size
        dt_s = sim.step_ms / 1_000.0
        sqrt_dt = math.sqrt(dt_s)
        min_mid = max(float(tick) * 10.0, 0.01)

        self._step += 1
        self._ts_ms += sim.step_ms
        ts = self._ts_ms

        # Handle live simulated exchange interruption burst
        if self._disconnect_rem > 0:
            self._disconnect_rem -= 1
            if self._disconnect_rem == 5:
                self._seq_id += 1
                return [
                    MarketEvent(
                        event_id=f"live-{self._seq_id}",
                        sequence_id=self._seq_id,
                        symbol=self.config.exchange.symbol,
                        event_type=MarketEventType.DISCONNECT,
                        event_timestamp_ms=ts,
                        received_timestamp_ms=ts,
                        last_trade_price=self._last_trade_price,
                        regime=self.scenario,
                    )
                ]
            if self._disconnect_rem > 0:
                shock = float(self._rng.normal(0.0, sim.base_volatility_per_sqrt_s * 1.5 * sqrt_dt))
                self._latent_mid = max(min_mid, self._latent_mid * math.exp(shock))
                self._public_mid = self._latent_mid
                return []
            self._seq_id += 1
            self._needs_snapshot = True
            reconn = MarketEvent(
                event_id=f"live-{self._seq_id}",
                sequence_id=self._seq_id,
                symbol=self.config.exchange.symbol,
                event_type=MarketEventType.RECONNECT,
                event_timestamp_ms=ts,
                received_timestamp_ms=ts,
                last_trade_price=self._last_trade_price,
                regime=self.scenario,
            )
            tail = self._emit_book_and_trade(
                ts, 1.0, 1.0, 1.0, 1.0, 0.5, sim.trade_probability
            )
            return [reconn, *tail]

        drift = sim.base_drift_per_s
        step_vol = sim.base_volatility_per_sqrt_s
        spread_mult = 1.0
        qty_scale = 1.0
        bid_bias = 1.0
        ask_bias = 1.0
        buy_prob = 0.50
        trade_prob = sim.trade_probability

        if self.scenario == ScenarioType.BULLISH:
            drift = sim.trend_drift_per_s
            buy_prob = 0.68
            bid_bias, ask_bias = 1.35, 0.80
        elif self.scenario == ScenarioType.BEARISH:
            drift = -sim.trend_drift_per_s
            buy_prob = 0.32
            bid_bias, ask_bias = 0.80, 1.35
        elif self.scenario == ScenarioType.HIGH_VOLATILITY:
            vol_shock = abs(float(self._rng.normal(0.0, 0.35)))
            target_vol = sim.base_volatility_per_sqrt_s * sim.high_vol_multiplier
            self._inst_vol = 0.75 * self._inst_vol + 0.25 * target_vol * (0.7 + vol_shock)
            step_vol = self._inst_vol
            spread_mult = 2.2
            trade_prob = min(0.90, sim.trade_probability * 1.3)
        elif self.scenario == ScenarioType.THIN_LIQUIDITY:
            qty_scale = sim.thin_liquidity_qty_scale
            spread_mult = float(sim.thin_liquidity_spread_multiplier)
            step_vol = sim.base_volatility_per_sqrt_s * 1.35
        elif self.scenario in (ScenarioType.SUDDEN_CRASH, ScenarioType.SUDDEN_SPIKE):
            if self._shock_rem > 0:
                self._shock_rem -= 1
                sign = -1.0 if self.scenario == ScenarioType.SUDDEN_CRASH else 1.0
                shock_ret = sign * (sim.shock_magnitude_pct / sim.shock_duration_steps)
                self._latent_mid = max(min_mid, self._latent_mid * math.exp(shock_ret))
                step_vol = sim.base_volatility_per_sqrt_s * 3.0
                spread_mult = 2.6
                buy_prob = 0.12 if sign < 0 else 0.88
                bid_bias = 0.40 if sign < 0 else 1.80
                ask_bias = 1.80 if sign < 0 else 0.40
                trade_prob = 0.90
        elif self.scenario == ScenarioType.TOXIC_ORDER_FLOW:
            if self._toxic_rem <= 0 and float(self._rng.random()) < sim.toxic_burst_probability:
                self._toxic_rem = sim.toxic_burst_length
                self._toxic_dir = 1 if float(self._rng.random()) < 0.5 else -1
            if self._toxic_rem > 0:
                self._toxic_rem -= 1
                inf_ret = self._toxic_dir * (sim.toxic_jump_bps_per_step / 10_000.0)
                self._latent_mid = max(min_mid, self._latent_mid * math.exp(inf_ret))
                self._public_mid = 0.55 * self._public_mid + 0.45 * self._latent_mid
                buy_prob = 0.88 if self._toxic_dir > 0 else 0.12
                bid_bias = 1.75 if self._toxic_dir > 0 else 0.35
                ask_bias = 0.35 if self._toxic_dir > 0 else 1.75
                trade_prob = 0.90
            else:
                self._public_mid = 0.30 * self._public_mid + 0.70 * self._latent_mid

        noise = float(self._rng.normal(0.0, step_vol * sqrt_dt))
        self._latent_mid = max(min_mid, self._latent_mid * math.exp(drift * dt_s + noise))
        if self.scenario != ScenarioType.TOXIC_ORDER_FLOW or self._toxic_rem == 0:
            self._public_mid = self._latent_mid

        del lot
        return self._emit_book_and_trade(
            ts, spread_mult, qty_scale, bid_bias, ask_bias, buy_prob, trade_prob
        )

    def _emit_book_and_trade(
        self,
        ts: int,
        spread_mult: float,
        qty_scale: float,
        bid_bias: float,
        ask_bias: float,
        buy_prob: float,
        trade_prob: float,
    ) -> list[MarketEvent]:
        sim = self.config.simulator
        tick = self.config.exchange.tick_size
        lot = self.config.exchange.lot_size
        depth = self.config.exchange.book_depth_levels

        hs_ticks = max(1, int(round(sim.base_half_spread_ticks * spread_mult)))
        mid_dec = quantize_to_tick(Decimal(f"{self._public_mid:.8f}"), tick)
        best_bid = max(tick, mid_dec - Decimal(hs_ticks) * tick)
        best_ask = max(best_bid + tick, mid_dec + Decimal(hs_ticks) * tick)

        bids: list[PriceLevel] = []
        asks: list[PriceLevel] = []
        for lvl in range(depth):
            offset = Decimal(lvl) * tick
            b_px = best_bid - offset
            a_px = best_ask + offset
            factor = 1.0 + 0.3 * lvl
            b_mean = max(1.0, sim.base_level_qty * qty_scale * bid_bias * factor)
            a_mean = max(1.0, sim.base_level_qty * qty_scale * ask_bias * factor)
            b_draw = self._rng.lognormal(math.log(b_mean), 0.3)
            a_draw = self._rng.lognormal(math.log(a_mean), 0.3)
            b_q = max(lot, quantize_to_lot(Decimal(f"{b_draw:.4f}"), lot))
            a_q = max(lot, quantize_to_lot(Decimal(f"{a_draw:.4f}"), lot))
            if b_px > Decimal("0"):
                bids.append(PriceLevel(price=b_px, quantity=b_q))
            asks.append(PriceLevel(price=a_px, quantity=a_q))

        recv_ts = ts
        if self.scenario == ScenarioType.DELAYED_MARKET_DATA and float(self._rng.random()) < 0.25:
            recv_ts = ts + int(self._rng.integers(2_300, 4_500))

        self._seq_id += 1
        ev_type = MarketEventType.SNAPSHOT if self._needs_snapshot else MarketEventType.BOOK_UPDATE
        self._needs_snapshot = False
        out: list[MarketEvent] = [
            MarketEvent(
                event_id=f"live-{self._seq_id}",
                sequence_id=self._seq_id,
                symbol=self.config.exchange.symbol,
                event_type=ev_type,
                event_timestamp_ms=ts,
                received_timestamp_ms=recv_ts,
                bids=tuple(bids),
                asks=tuple(asks),
                last_trade_price=self._last_trade_price,
                regime=self.scenario,
            )
        ]

        if float(self._rng.random()) < trade_prob and bids and asks:
            aggr = Side.BUY if float(self._rng.random()) < buy_prob else Side.SELL
            exp_scale = max(1.0, sim.base_level_qty * 0.2 * qty_scale)
            raw_q = max(float(lot), float(self._rng.exponential(exp_scale)))
            t_qty = max(lot, quantize_to_lot(Decimal(f"{raw_q:.4f}"), lot))
            t_px = asks[0].price if aggr == Side.BUY else bids[0].price
            self._last_trade_price = t_px
            self._seq_id += 1
            t_ts = ts + max(1, sim.step_ms // 4)
            out.append(
                MarketEvent(
                    event_id=f"live-{self._seq_id}",
                    sequence_id=self._seq_id,
                    symbol=self.config.exchange.symbol,
                    event_type=MarketEventType.TRADE,
                    event_timestamp_ms=t_ts,
                    received_timestamp_ms=t_ts + (recv_ts - ts),
                    bids=tuple(bids),
                    asks=tuple(asks),
                    trade=TradeTick(price=t_px, quantity=t_qty, aggressor_side=aggr),
                    last_trade_price=self._last_trade_price,
                    regime=self.scenario,
                )
            )
        return out


class LiveTradingRuntime:
    """Thread-safe single-writer coordinator for primary AegisMM and shadow baselines."""

    def __init__(self, config: AegisMMConfig | None = None, history_len: int = 120) -> None:
        self.config = config or AegisMMConfig()
        self.history_len = history_len
        self._lock = threading.RLock()
        self.simulator_paused: bool = False
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self._reset_locked()

    def _reset_locked(self) -> None:
        self.simulator_paused = False
        cfg = self.config
        self.stream_generator = LiveMarketStreamGenerator(cfg)
        self.primary = AgentRunner(
            AdaptiveQuoter(cfg.strategy, cfg.exchange),
            cfg,
            scenario_label=self.stream_generator.scenario.value,
        )
        self.baseline_fixed = AgentRunner(
            FixedSpreadQuoter(cfg.strategy, cfg.exchange),
            cfg,
            scenario_label=self.stream_generator.scenario.value,
        )
        self.baseline_as = AgentRunner(
            BasicASQuoter(cfg.strategy, cfg.exchange),
            cfg,
            scenario_label=self.stream_generator.scenario.value,
        )
        self._price_history: deque[dict[str, Any]] = deque(maxlen=self.history_len)
        self._pnl_history: deque[dict[str, Any]] = deque(maxlen=self.history_len)

    def reset(self) -> None:
        with self._lock:
            self._reset_locked()

    def set_scenario(self, scenario: ScenarioType) -> None:
        with self._lock:
            self.stream_generator.set_scenario(scenario)
            self.primary.scenario_label = scenario.value
            self.baseline_fixed.scenario_label = scenario.value
            self.baseline_as.scenario_label = scenario.value

    def ingest_item(self, item: IngestItem) -> FeedDecision:
        """Process one ``IngestItem`` across primary AegisMM and comparison baselines."""
        with self._lock:
            upd = self.primary.step(item)
            self.baseline_fixed.step(item)
            self.baseline_as.step(item)

            if upd.decision.accepted and upd.features is not None:
                f = upd.features
                q = self.primary.latest_quote_intent
                self._price_history.append(
                    {
                        "timestamp_ms": f.timestamp_ms,
                        "mid_price": f.mid_price,
                        "microprice": f.microprice,
                        "best_bid": float(f.best_bid),
                        "best_ask": float(f.best_ask),
                        "agent_bid": float(q.bid_price) if q and q.bid_price is not None else None,
                        "agent_ask": float(q.ask_price) if q and q.ask_price is not None else None,
                    }
                )
                p_aegis = self.primary.pnl_recorder.latest
                p_as = self.baseline_as.pnl_recorder.latest
                p_fix = self.baseline_fixed.pnl_recorder.latest
                if p_aegis is not None:
                    self._pnl_history.append(
                        {
                            "timestamp_ms": f.timestamp_ms,
                            "aegismm_net_pnl": float(p_aegis.net_pnl),
                            "basic_as_net_pnl": float(p_as.net_pnl) if p_as else 0.0,
                            "fixed_net_pnl": float(p_fix.net_pnl) if p_fix else 0.0,
                        }
                    )
            snapshot = self.full_state_snapshot()

        self._broadcast(snapshot)
        return upd.decision

    def step_simulator_once(self) -> int:
        with self._lock:
            events = self.stream_generator.next_events()
        for ev in events:
            self.ingest_item(IngestItem(payload=ev, source="simulator"))
        return len(events)

    # ------------------------------------------------- structured REST payloads
    def market_snapshot(self) -> dict[str, Any]:
        with self._lock:
            book = self.primary.processor.book
            f = self.primary.processor.latest_features
            return {
                "symbol": self.config.exchange.symbol,
                "scenario": self.stream_generator.scenario.value,
                "simulator_paused": self.simulator_paused,
                "feed_state": self.primary.processor.feed.state.value,
                "exchange_connected": self.primary.exchange.is_connected,
                "best_bid": float(book.best_bid) if book.best_bid is not None else None,
                "best_ask": float(book.best_ask) if book.best_ask is not None else None,
                "best_bid_qty": float(book.best_bid_qty),
                "best_ask_qty": float(book.best_ask_qty),
                "mid_price": float(book.mid_price) if book.mid_price is not None else None,
                "spread": float(book.spread) if book.spread is not None else None,
                "spread_bps": f.spread_bps if f else 0.0,
                "microprice": f.microprice if f else None,
                "order_book_imbalance": f.order_book_imbalance if f else 0.0,
                "momentum": f.momentum if f else 0.0,
                "realized_volatility": f.realized_volatility if f else 0.0,
                "price_volatility": f.price_volatility if f else 0.0,
                "trade_flow_imbalance": f.trade_flow_imbalance if f else 0.0,
                "order_flow_imbalance": f.order_flow_imbalance if f else 0.0,
                "normalized_ofi": f.normalized_ofi if f else 0.0,
                "data_age_ms": f.data_age_ms if f else 0,
                "bids": [
                    {"price": float(lvl.price), "quantity": float(lvl.quantity)}
                    for lvl in book.bids()
                ],
                "asks": [
                    {"price": float(lvl.price), "quantity": float(lvl.quantity)}
                    for lvl in book.asks()
                ],
                "price_history": list(self._price_history),
            }

    def quotes_snapshot(self) -> dict[str, Any]:
        with self._lock:
            q = self.primary.latest_quote_intent
            if q is None:
                return {
                    "symbol": self.config.exchange.symbol,
                    "fair_price": None,
                    "reservation_price": None,
                    "half_spread": None,
                    "bid_price": None,
                    "bid_quantity": 0.0,
                    "ask_price": None,
                    "ask_quantity": 0.0,
                    "quote_spread": None,
                    "cancel_bid": False,
                    "cancel_ask": False,
                    "reason": "warming_up",
                }
            q_spread = (
                float(q.ask_price - q.bid_price)
                if q.bid_price is not None and q.ask_price is not None
                else None
            )
            return {
                "timestamp_ms": q.timestamp_ms,
                "symbol": q.symbol,
                "fair_price": float(q.fair_price),
                "reservation_price": float(q.reservation_price),
                "half_spread": float(q.half_spread),
                "bid_price": float(q.bid_price) if q.bid_price is not None else None,
                "bid_quantity": float(q.bid_quantity),
                "ask_price": float(q.ask_price) if q.ask_price is not None else None,
                "ask_quantity": float(q.ask_quantity),
                "quote_spread": q_spread,
                "cancel_bid": q.cancel_bid,
                "cancel_ask": q.cancel_ask,
                "reason": q.reason,
            }

    def inventory_snapshot(self) -> dict[str, Any]:
        with self._lock:
            st = self.primary.inventory.state()
            return {
                "symbol": st.symbol,
                "inventory": float(st.inventory),
                "cash": float(st.cash),
                "avg_entry_price": float(st.avg_entry_price),
                "realized_pnl": float(st.realized_pnl),
                "total_fees": float(st.total_fees),
                "outstanding_buy_qty": float(st.outstanding_buy_qty),
                "outstanding_sell_qty": float(st.outstanding_sell_qty),
                "max_long_exposure": float(st.max_long_exposure),
                "max_short_exposure": float(st.max_short_exposure),
                "open_order_count": st.open_order_count,
                "processed_execution_count": st.processed_execution_count,
            }

    def orders_snapshot(self) -> dict[str, Any]:
        with self._lock:
            om = self.primary.order_manager
            open_ords = om.open_orders()
            return {
                "open_orders": [
                    {
                        "order_id": o.order_id,
                        "client_order_id": o.client_order_id,
                        "side": o.side.value,
                        "price": float(o.price),
                        "quantity": float(o.quantity),
                        "filled_quantity": float(o.filled_quantity),
                        "remaining_quantity": float(o.remaining_quantity),
                        "status": o.status.value,
                        "updated_timestamp_ms": o.updated_timestamp_ms,
                    }
                    for o in open_ords
                ],
                "orders_submitted": om.orders_submitted,
                "orders_rejected": om.orders_rejected,
                "orders_cancelled": om.orders_cancelled,
                "risk_vetoes": om.risk_vetoes,
            }

    def trades_snapshot(self, limit: int = 30) -> dict[str, Any]:
        with self._lock:
            fills = self.primary.order_manager.recent_fills(limit=limit)
            return {
                "count": len(self.primary.order_manager.recent_fills()),
                "recent_trades": [
                    {
                        "execution_id": f.execution_id,
                        "order_id": f.order_id,
                        "side": f.side.value,
                        "fill_price": float(f.fill_price),
                        "fill_quantity": float(f.fill_quantity),
                        "fee": float(f.fee),
                        "is_maker": f.is_maker,
                        "timestamp_ms": f.timestamp_ms,
                    }
                    for f in reversed(fills)
                ],
            }

    def performance_snapshot(self) -> dict[str, Any]:
        with self._lock:
            m = self.primary.compute_metrics()
            data = m.model_dump()
            data["pnl_history"] = list(self._pnl_history)
            return data

    def risk_snapshot(self) -> dict[str, Any]:
        with self._lock:
            rm = self.primary.risk_manager
            st = self.primary.inventory.state()
            mid = self.primary.processor.book.mid_price or Decimal("0")
            util = rm.utilization_summary(st, mid)
            recent_audit = rm.audit_log[-15:]
            return {
                "emergency_stopped": rm.is_emergency_stopped,
                "emergency_reason": rm.emergency_reason,
                "limits": {
                    "max_long_inventory": float(self.config.risk.max_long_inventory),
                    "max_short_inventory": float(self.config.risk.max_short_inventory),
                    "max_order_qty": float(self.config.risk.max_order_qty),
                    "max_outstanding_order_qty": float(self.config.risk.max_outstanding_order_qty),
                    "max_notional_exposure": float(self.config.risk.max_notional_exposure),
                    "max_daily_loss": float(self.config.risk.max_daily_loss),
                    "max_open_orders": self.config.risk.max_open_orders,
                },
                "utilization": util,
                "recent_audit": [a.model_dump(mode="json") for a in reversed(recent_audit)],
            }

    def toxicity_snapshot(self) -> dict[str, Any]:
        with self._lock:
            tox = self.primary.latest_toxicity
            markouts = self.primary.markout_tracker.summary_by_horizon()
            if tox is None:
                return {
                    "overall_score": 0.0,
                    "overall_level": "LOW",
                    "bid_toxicity": {
                        "score": 0.0,
                        "level": "LOW",
                        "spread_multiplier": 1.0,
                        "size_multiplier": 1.0,
                        "pause_quoting": False,
                    },
                    "ask_toxicity": {
                        "score": 0.0,
                        "level": "LOW",
                        "spread_multiplier": 1.0,
                        "size_multiplier": 1.0,
                        "pause_quoting": False,
                    },
                    "components": {},
                    "markouts_by_horizon_ms": markouts,
                }
            out = tox.model_dump(mode="json")
            out["markouts_by_horizon_ms"] = markouts
            return out

    def comparison_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "scenario": self.stream_generator.scenario.value,
                "strategies": [
                    self.baseline_fixed.compute_metrics().model_dump(),
                    self.baseline_as.compute_metrics().model_dump(),
                    self.primary.compute_metrics().model_dump(),
                ],
            }

    def full_state_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "type": "state_snapshot",
                "market": self.market_snapshot(),
                "quotes": self.quotes_snapshot(),
                "inventory": self.inventory_snapshot(),
                "orders": self.orders_snapshot(),
                "trades": self.trades_snapshot(limit=20),
                "performance": self.performance_snapshot(),
                "risk": self.risk_snapshot(),
                "toxicity": self.toxicity_snapshot(),
                "comparison": self.comparison_snapshot(),
            }

    # ------------------------------------------------- WebSocket pub/sub
    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=5)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        self._subscribers.discard(q)

    def broadcast_state(self) -> dict[str, Any]:
        """Capture and immediately push current full state to all WebSocket subscribers."""
        snapshot = self.full_state_snapshot()
        self._broadcast(snapshot)
        return snapshot

    def _broadcast(self, snapshot: dict[str, Any]) -> None:
        for q in list(self._subscribers):
            if q.full():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                q.put_nowait(snapshot)
            except asyncio.QueueFull:
                pass
