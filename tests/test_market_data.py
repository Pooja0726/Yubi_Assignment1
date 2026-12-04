"""Phase 1 tests: configuration, domain models, tick precision, and market simulator."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from aegismm.config import (
    AegisMMConfig,
    ExchangeConfig,
    RiskConfig,
    SimulatorConfig,
    StrategyConfig,
    ToxicityConfig,
)
from aegismm.market_data.simulator import (
    MarketSimulator,
    load_events_csv,
    save_events_csv,
)
from aegismm.models import (
    BookSnapshot,
    MarketEvent,
    MarketEventType,
    PriceLevel,
    QuoteIntent,
    ScenarioType,
    Side,
    TradeTick,
    price_to_ticks,
    quantize_to_lot,
    quantize_to_tick,
    ticks_to_price,
)

# ---------------------------------------------------------------------------
# Configuration tests
# ---------------------------------------------------------------------------


def test_default_config_and_json_roundtrip(tmp_path: Path) -> None:
    cfg = AegisMMConfig()
    out = tmp_path / "config.json"
    cfg.to_json_file(out)
    loaded = AegisMMConfig.from_json_file(out)
    assert loaded == cfg


def test_invalid_configs_rejected() -> None:
    with pytest.raises(ValidationError):
        ExchangeConfig(tick_size=Decimal("0"))

    with pytest.raises(ValidationError):
        ExchangeConfig(lot_size=Decimal("-1"))

    with pytest.raises(ValidationError):
        ToxicityConfig(low_threshold=0.7, high_threshold=0.5)

    with pytest.raises(ValidationError):
        StrategyConfig(min_half_spread_ticks=10, max_half_spread_ticks=5)

    with pytest.raises(ValidationError):
        RiskConfig(max_long_inventory=Decimal("10"), max_order_qty=Decimal("20"))


# ---------------------------------------------------------------------------
# Domain model & tick-precision tests
# ---------------------------------------------------------------------------


def test_price_level_and_book_snapshot_validation() -> None:
    with pytest.raises(ValidationError):
        PriceLevel(price=Decimal("0"), quantity=Decimal("10"))

    with pytest.raises(ValidationError):
        PriceLevel(price=Decimal("100.00"), quantity=Decimal("-1"))

    with pytest.raises(ValidationError):
        PriceLevel(price=Decimal("NaN"), quantity=Decimal("1"))

    # Crossed book must be rejected
    with pytest.raises(ValidationError):
        BookSnapshot(
            symbol="YUBI-PERP",
            timestamp_ms=1000,
            sequence_id=1,
            bids=(PriceLevel(price=Decimal("100.05"), quantity=Decimal("5")),),
            asks=(PriceLevel(price=Decimal("100.00"), quantity=Decimal("5")),),
        )

    # Non-monotonic bid levels must be rejected
    with pytest.raises(ValidationError):
        BookSnapshot(
            symbol="YUBI-PERP",
            timestamp_ms=1000,
            sequence_id=1,
            bids=(
                PriceLevel(price=Decimal("99.90"), quantity=Decimal("5")),
                PriceLevel(price=Decimal("99.95"), quantity=Decimal("5")),
            ),
            asks=(PriceLevel(price=Decimal("100.00"), quantity=Decimal("5")),),
        )

    snap = BookSnapshot(
        symbol="YUBI-PERP",
        timestamp_ms=1000,
        sequence_id=1,
        bids=(
            PriceLevel(price=Decimal("99.95"), quantity=Decimal("10")),
            PriceLevel(price=Decimal("99.90"), quantity=Decimal("15")),
        ),
        asks=(
            PriceLevel(price=Decimal("100.05"), quantity=Decimal("12")),
            PriceLevel(price=Decimal("100.10"), quantity=Decimal("20")),
        ),
    )
    assert snap.mid_price == Decimal("100.00")
    assert snap.spread == Decimal("0.10")


def test_market_event_and_quote_intent_validation() -> None:
    # Invalid TradeTick rejected
    with pytest.raises(ValidationError):
        TradeTick(price=Decimal("0"), quantity=Decimal("5"), aggressor_side=Side.BUY)
    with pytest.raises(ValidationError):
        TradeTick(price=Decimal("100.00"), quantity=Decimal("-2"), aggressor_side=Side.SELL)

    # TRADE event without TradeTick must fail
    with pytest.raises(ValidationError):
        MarketEvent(
            event_id="e1",
            sequence_id=1,
            symbol="YUBI-PERP",
            event_type=MarketEventType.TRADE,
            event_timestamp_ms=1000,
            received_timestamp_ms=1005,
        )

    # QuoteIntent with bid >= ask must fail
    with pytest.raises(ValidationError):
        QuoteIntent(
            timestamp_ms=1000,
            symbol="YUBI-PERP",
            fair_price=Decimal("100.00"),
            reservation_price=Decimal("100.00"),
            half_spread=Decimal("0.05"),
            bid_price=Decimal("100.05"),
            bid_quantity=Decimal("5"),
            ask_price=Decimal("100.05"),
            ask_quantity=Decimal("5"),
        )


@given(
    raw_price=st.decimals(
        min_value=Decimal("0.01"),
        max_value=Decimal("100000.00"),
        allow_nan=False,
        allow_infinity=False,
        places=5,
    ),
    tick_size=st.sampled_from([Decimal("0.01"), Decimal("0.05"), Decimal("0.1"), Decimal("0.25")]),
)
def test_quantize_to_tick_exact_multiple(raw_price: Decimal, tick_size: Decimal) -> None:
    snapped = quantize_to_tick(raw_price, tick_size)
    assert snapped % tick_size == Decimal("0")
    ticks = price_to_ticks(snapped, tick_size)
    assert ticks_to_price(ticks, tick_size) == snapped


@given(
    raw_qty=st.decimals(
        min_value=Decimal("0"),
        max_value=Decimal("10000"),
        allow_nan=False,
        allow_infinity=False,
        places=4,
    ),
    lot_size=st.sampled_from([Decimal("1"), Decimal("0.1"), Decimal("0.5"), Decimal("5")]),
)
def test_quantize_to_lot_never_exceeds_raw(raw_qty: Decimal, lot_size: Decimal) -> None:
    snapped = quantize_to_lot(raw_qty, lot_size)
    assert snapped <= raw_qty
    assert snapped >= Decimal("0")
    assert snapped % lot_size == Decimal("0")


# ---------------------------------------------------------------------------
# Market simulator tests (all 10 regimes)
# ---------------------------------------------------------------------------


def test_simulator_determinism_and_seed_sensitivity() -> None:
    cfg_a = SimulatorConfig(scenario=ScenarioType.NORMAL, seed=101, num_steps=120)
    cfg_b = SimulatorConfig(scenario=ScenarioType.NORMAL, seed=101, num_steps=120)
    cfg_c = SimulatorConfig(scenario=ScenarioType.NORMAL, seed=202, num_steps=120)

    ev_a = MarketSimulator(cfg_a).generate_events()
    ev_b = MarketSimulator(cfg_b).generate_events()
    ev_c = MarketSimulator(cfg_c).generate_events()

    assert ev_a == ev_b
    assert ev_a != ev_c


@pytest.mark.parametrize("scenario", list(ScenarioType))
def test_all_ten_scenarios_emit_valid_events(scenario: ScenarioType) -> None:
    cfg = SimulatorConfig(scenario=scenario, seed=42, num_steps=150)
    events = MarketSimulator(cfg).generate_events()
    assert len(events) > 50

    book_events = [e for e in events if e.bids and e.asks]
    assert len(book_events) > 20

    for ev in book_events:
        assert ev.best_bid is not None and ev.best_ask is not None
        assert ev.best_bid > Decimal("0")
        assert ev.best_bid < ev.best_ask
        assert ev.best_bid % cfg.tick_size == Decimal("0")
        assert ev.best_ask % cfg.tick_size == Decimal("0")
        for i in range(1, len(ev.bids)):
            assert ev.bids[i].price < ev.bids[i - 1].price
        for i in range(1, len(ev.asks)):
            assert ev.asks[i].price > ev.asks[i - 1].price


def _extract_mid_series(events: list[MarketEvent]) -> np.ndarray:
    mids = [
        float((ev.best_bid + ev.best_ask) / Decimal("2"))
        for ev in events
        if ev.event_type in (MarketEventType.SNAPSHOT, MarketEventType.BOOK_UPDATE)
        and ev.best_bid is not None
        and ev.best_ask is not None
    ]
    return np.asarray(mids, dtype=float)


def test_sudden_crash_and_sudden_spike_directions() -> None:
    crash_events = MarketSimulator(
        SimulatorConfig(scenario=ScenarioType.SUDDEN_CRASH, seed=7, num_steps=200)
    ).generate_events()
    spike_events = MarketSimulator(
        SimulatorConfig(scenario=ScenarioType.SUDDEN_SPIKE, seed=7, num_steps=200)
    ).generate_events()

    crash_mids = _extract_mid_series(crash_events)
    spike_mids = _extract_mid_series(spike_events)

    # Crash drops meaningfully below initial mid; spike rises meaningfully above initial mid
    assert crash_mids.min() < 96.0
    assert spike_mids.max() > 104.0


def test_high_volatility_exceeds_normal_volatility() -> None:
    normal_mids = _extract_mid_series(
        MarketSimulator(
            SimulatorConfig(scenario=ScenarioType.NORMAL, seed=19, num_steps=300)
        ).generate_events()
    )
    high_vol_mids = _extract_mid_series(
        MarketSimulator(
            SimulatorConfig(scenario=ScenarioType.HIGH_VOLATILITY, seed=19, num_steps=300)
        ).generate_events()
    )

    normal_std = float(np.std(np.diff(np.log(normal_mids))))
    high_vol_std = float(np.std(np.diff(np.log(high_vol_mids))))
    assert high_vol_std > normal_std * 2.0


def test_thin_liquidity_has_wider_spread_and_lower_depth() -> None:
    normal_ev = MarketSimulator(
        SimulatorConfig(scenario=ScenarioType.NORMAL, seed=33, num_steps=200)
    ).generate_events()
    thin_ev = MarketSimulator(
        SimulatorConfig(scenario=ScenarioType.THIN_LIQUIDITY, seed=33, num_steps=200)
    ).generate_events()

    def stats(ev_list: list[MarketEvent]) -> tuple[float, float]:
        book = [e for e in ev_list if e.bids and e.asks]
        mean_spread = float(np.mean([float(e.best_ask - e.best_bid) for e in book]))
        mean_qty = float(np.mean([float(e.best_bid_qty + e.best_ask_qty) for e in book]))
        return mean_spread, mean_qty

    norm_spread, norm_qty = stats(normal_ev)
    thin_spread, thin_qty = stats(thin_ev)
    assert thin_spread > norm_spread * 2.0
    assert thin_qty < norm_qty * 0.5


def test_delayed_market_data_contains_stale_duplicate_and_out_of_order() -> None:
    events = MarketSimulator(
        SimulatorConfig(scenario=ScenarioType.DELAYED_MARKET_DATA, seed=55, num_steps=250)
    ).generate_events()

    stale_count = sum(1 for e in events if e.data_age_ms > 2_000)
    unique_ids = {e.event_id for e in events}
    duplicate_count = len(events) - len(unique_ids)
    out_of_order_count = sum(
        1 for i in range(1, len(events)) if events[i].sequence_id < events[i - 1].sequence_id
    )

    assert stale_count > 0
    assert duplicate_count > 0
    assert out_of_order_count > 0


def test_exchange_interruption_emits_disconnect_and_reconnect_snapshot() -> None:
    events = MarketSimulator(
        SimulatorConfig(scenario=ScenarioType.EXCHANGE_INTERRUPTION, seed=11, num_steps=150)
    ).generate_events()
    types = [e.event_type for e in events]
    assert MarketEventType.DISCONNECT in types
    assert MarketEventType.RECONNECT in types

    disc_idx = types.index(MarketEventType.DISCONNECT)
    reconn_idx = types.index(MarketEventType.RECONNECT)
    assert reconn_idx == disc_idx + 1
    assert types[reconn_idx + 1] == MarketEventType.SNAPSHOT


def test_toxic_order_flow_exhibits_directional_trade_clustering() -> None:
    normal_ev = MarketSimulator(
        SimulatorConfig(scenario=ScenarioType.NORMAL, seed=77, num_steps=400)
    ).generate_events()
    toxic_ev = MarketSimulator(
        SimulatorConfig(scenario=ScenarioType.TOXIC_ORDER_FLOW, seed=77, num_steps=400)
    ).generate_events()

    def same_side_streak_rate(ev_list: list[MarketEvent]) -> float:
        sides = [e.trade.aggressor_side for e in ev_list if e.trade is not None]
        if len(sides) < 2:
            return 0.0
        same = sum(1 for i in range(1, len(sides)) if sides[i] == sides[i - 1])
        return same / (len(sides) - 1)

    assert same_side_streak_rate(toxic_ev) > same_side_streak_rate(normal_ev) + 0.10


def test_csv_roundtrip_preserves_decimal_precision(tmp_path: Path) -> None:
    events = MarketSimulator(
        SimulatorConfig(scenario=ScenarioType.TOXIC_ORDER_FLOW, seed=42, num_steps=80)
    ).generate_events()
    csv_path = tmp_path / "sample.csv"
    save_events_csv(events, csv_path)
    loaded = load_events_csv(csv_path)

    assert len(loaded) == len(events)
    for orig, rec in zip(events, loaded, strict=True):
        assert rec.event_id == orig.event_id
        assert rec.sequence_id == orig.sequence_id
        assert rec.event_type == orig.event_type
        assert rec.event_timestamp_ms == orig.event_timestamp_ms
        assert rec.received_timestamp_ms == orig.received_timestamp_ms
        assert rec.best_bid == orig.best_bid
        assert rec.best_ask == orig.best_ask
        assert rec.best_bid_qty == orig.best_bid_qty
        assert rec.best_ask_qty == orig.best_ask_qty
        assert rec.trade == orig.trade
        assert rec.last_trade_price == orig.last_trade_price
        assert rec.regime == orig.regime


# ---------------------------------------------------------------------------
# Phase 2: Unified validation gate, CSV replay, and WebSocket ingest tests
# ---------------------------------------------------------------------------


def test_feed_validation_gate_rejections_and_stale_handling() -> None:
    from aegismm.config import ExchangeConfig, FeedConfig
    from aegismm.market_data.feed import (
        FeedState,
        FeedStatus,
        IngestItem,
        MarketDataFeed,
        RejectReason,
    )

    feed = MarketDataFeed(
        FeedConfig(max_market_data_age_ms=500, max_clock_skew_ms=100, max_price_jump_pct=0.10),
        ExchangeConfig(symbol="YUBI-PERP", tick_size=Decimal("0.01"), lot_size=Decimal("1")),
    )
    assert feed.state == FeedState.AWAITING_SNAPSHOT

    # 1. Pre-snapshot BOOK_UPDATE must be rejected with FEED_NOT_SYNCED
    pre_sync = {
        "event_id": "pre-1",
        "sequence_id": 1,
        "symbol": "YUBI-PERP",
        "event_type": "BOOK_UPDATE",
        "event_timestamp_ms": 1000,
        "received_timestamp_ms": 1000,
        "bids": [{"price": "99.98", "quantity": "10"}],
        "asks": [{"price": "100.02", "quantity": "10"}],
    }
    res = feed.process(IngestItem(payload=pre_sync, source="test"))
    assert res.reason == RejectReason.FEED_NOT_SYNCED

    # 2. Unknown extra wire field rejected (extra="forbid")
    bad_schema = {**pre_sync, "event_id": "bad-1", "event_type": "SNAPSHOT", "unknown_field": 123}
    assert feed.process(IngestItem(payload=bad_schema, source="test")).reason == (
        RejectReason.SCHEMA_INVALID
    )

    # 3. Valid SNAPSHOT syncs feed to LIVE
    snap = {**pre_sync, "event_id": "snap-1", "event_type": "SNAPSHOT"}
    res_snap = feed.process(IngestItem(payload=snap, source="test"))
    assert res_snap.status == FeedStatus.ACCEPTED
    assert feed.state == FeedState.LIVE

    # 4. Duplicate event_id rejected
    assert feed.process(IngestItem(payload=snap, source="test")).reason == (
        RejectReason.DUPLICATE_EVENT
    )

    # 5. Wrong symbol rejected
    wrong_sym = {**pre_sync, "event_id": "sym-2", "sequence_id": 2, "symbol": "BTC-PERP"}
    assert feed.process(IngestItem(payload=wrong_sym, source="test")).reason == (
        RejectReason.WRONG_SYMBOL
    )

    # 6. Future clock-skewed timestamp rejected
    future_ev = {
        **pre_sync,
        "event_id": "fut-2",
        "sequence_id": 2,
        "event_timestamp_ms": 2000,
        "received_timestamp_ms": 1500,
    }
    assert feed.process(IngestItem(payload=future_ev, source="test")).reason == (
        RejectReason.FUTURE_TIMESTAMP
    )

    # 7. Non-tick-aligned price and non-lot-aligned quantity rejected
    bad_tick = {
        **pre_sync,
        "event_id": "tick-2",
        "sequence_id": 2,
        "event_timestamp_ms": 1100,
        "received_timestamp_ms": 1100,
        "bids": [{"price": "99.985", "quantity": "10"}],
    }
    assert feed.process(IngestItem(payload=bad_tick, source="test")).reason == (
        RejectReason.NOT_TICK_ALIGNED
    )

    bad_lot = {
        **pre_sync,
        "event_id": "lot-2",
        "sequence_id": 2,
        "event_timestamp_ms": 1100,
        "received_timestamp_ms": 1100,
        "bids": [{"price": "99.98", "quantity": "10.5"}],
    }
    assert feed.process(IngestItem(payload=bad_lot, source="test")).reason == (
        RejectReason.NOT_LOT_ALIGNED
    )

    # 8. Out-of-order sequence_id rejected
    ooo = {**pre_sync, "event_id": "ooo-1", "sequence_id": 1, "event_timestamp_ms": 1100}
    assert feed.process(IngestItem(payload=ooo, source="test")).reason == RejectReason.OUT_OF_ORDER

    # 9. Fat-finger price jump rejected
    jump = {
        **pre_sync,
        "event_id": "jmp-2",
        "sequence_id": 2,
        "event_timestamp_ms": 1200,
        "received_timestamp_ms": 1200,
        "bids": [{"price": "150.00", "quantity": "10"}],
        "asks": [{"price": "150.10", "quantity": "10"}],
    }
    assert feed.process(IngestItem(payload=jump, source="test")).reason == RejectReason.PRICE_JUMP

    # 10. Stale event accepted as ACCEPTED_STALE
    stale = {
        **pre_sync,
        "event_id": "stale-2",
        "sequence_id": 2,
        "event_timestamp_ms": 1200,
        "received_timestamp_ms": 2000,
    }
    res_stale = feed.process(IngestItem(payload=stale, source="test"))
    assert res_stale.status == FeedStatus.ACCEPTED_STALE


def test_all_three_sources_produce_identical_pipeline_state(tmp_path: Path) -> None:
    import json

    from fastapi.testclient import TestClient

    from aegismm.market_data.feed import IngestItem
    from aegismm.market_data.pipeline import MarketDataProcessor
    from aegismm.market_data.sources import CsvReplaySource
    from aegismm.market_data.ws_ingest import INGEST_PATH, create_ingest_app

    sim_cfg = SimulatorConfig(
        scenario=ScenarioType.NORMAL,
        seed=99,
        num_steps=60,
        book_depth_levels=1,  # L1 so simulator, CSV, and WS carry identical depth
    )
    events = MarketSimulator(sim_cfg).generate_events()
    csv_path = save_events_csv(events, tmp_path / "l1_events.csv")

    cfg = AegisMMConfig()

    # Source 1: Simulator events
    proc_sim = MarketDataProcessor(cfg)
    for ev in events:
        proc_sim.process(IngestItem(payload=ev, source="simulator"))

    # Source 2: CSV Replay
    proc_csv = MarketDataProcessor(cfg)
    for item in CsvReplaySource(csv_path).iter_items():
        proc_csv.process(item)

    # Source 3: Live WebSocket Ingest endpoint with deterministic server clock
    current_clock = [0]
    app = create_ingest_app(cfg, clock=lambda: current_clock[0])
    with TestClient(app) as client:
        with client.websocket_connect(INGEST_PATH) as ws:
            for ev in events:
                current_clock[0] = ev.received_timestamp_ms
                payload = ev.model_dump(mode="json", exclude_none=True)
                payload.pop("received_timestamp_ms", None)
                ws.send_text(json.dumps(payload))
                ack = ws.receive_json()
                assert ack["status"] == "ACCEPTED"
                assert ack["event_id"] == ev.event_id

            proc_ws: MarketDataProcessor = app.state.processor
            assert proc_sim.book.snapshot() == proc_csv.book.snapshot() == proc_ws.book.snapshot()
            assert proc_sim.latest_features == proc_csv.latest_features == proc_ws.latest_features

        status = client.get("/feed/status").json()
        assert status["stats"]["accepted"] >= len(events)
        assert not proc_ws.book.is_synced


def test_websocket_disconnect_reconnect_and_oversized_frame() -> None:
    import json

    from fastapi.testclient import TestClient

    from aegismm.config import FeedConfig
    from aegismm.market_data.ws_ingest import INGEST_PATH, create_ingest_app

    cfg = AegisMMConfig(feed=FeedConfig(ws_max_message_bytes=512))
    clock_ms = [1_700_000_000_000]
    app = create_ingest_app(cfg, clock=lambda: clock_ms[0])

    snap1 = {
        "event_id": "ws-1",
        "sequence_id": 1,
        "symbol": "YUBI-PERP",
        "event_type": "SNAPSHOT",
        "event_timestamp_ms": clock_ms[0],
        "bids": [{"price": "99.98", "quantity": "10"}],
        "asks": [{"price": "100.02", "quantity": "10"}],
    }

    with TestClient(app) as client:
        with client.websocket_connect(INGEST_PATH) as ws1:
            # Oversized frame rejected at transport layer
            ws1.send_text("x" * 600)
            ack_big = ws1.receive_json()
            assert ack_big["status"] == "REJECTED"
            assert ack_big["reason"] == "MESSAGE_TOO_LARGE"

            # Valid snapshot transitions feed to LIVE
            ws1.send_text(json.dumps(snap1))
            ack1 = ws1.receive_json()
            assert ack1["status"] == "ACCEPTED"
            assert ack1["feed_state"] == "LIVE"

        # After ws1 disconnects and ws2 reconnects, BOOK_UPDATE before SNAPSHOT is rejected!
        clock_ms[0] += 500
        with client.websocket_connect(INGEST_PATH) as ws2:
            upd = {
                **snap1,
                "event_id": "ws-2",
                "sequence_id": 2,
                "event_type": "BOOK_UPDATE",
                "event_timestamp_ms": clock_ms[0],
            }
            ws2.send_text(json.dumps(upd))
            ack_unsynced = ws2.receive_json()
            assert ack_unsynced["status"] == "REJECTED"
            assert ack_unsynced["reason"] == "FEED_NOT_SYNCED"

            # Sending a fresh SNAPSHOT resyncs the feed
            clock_ms[0] += 100
            resnap = {
                **snap1,
                "event_id": "ws-3",
                "sequence_id": 1,
                "event_timestamp_ms": clock_ms[0],
            }
            ws2.send_text(json.dumps(resnap))
            ack_resync = ws2.receive_json()
            assert ack_resync["status"] == "ACCEPTED"
            assert ack_resync["feed_state"] == "LIVE"

        status = client.get("/feed/status").json()
        assert status["stats"]["resyncs"] == 1
