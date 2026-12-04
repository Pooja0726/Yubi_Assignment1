"""Phase 7 API & WebSocket tests verifying REST endpoints, controls, and live streaming."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from aegismm.api.routes import create_app
from aegismm.config import AegisMMConfig


def test_all_rest_endpoints_controls_and_standalone_operation(tmp_path: Path) -> None:
    # Pass a non-existent dashboard_dist to verify backend works independently without UI
    app = create_app(
        AegisMMConfig(),
        autostart_simulator=False,
        warmup_steps=30,
        dashboard_dist=tmp_path / "missing_dist",
    )

    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["status"] == "ok"
        assert health["feed_state"] == "LIVE"
        assert health["emergency_stopped"] is False

        market = client.get("/market").json()
        assert market["mid_price"] is not None and market["mid_price"] > 0.0
        assert market["best_bid"] < market["best_ask"]
        assert len(market["price_history"]) > 0

        quotes = client.get("/quotes").json()
        assert quotes["reservation_price"] is not None

        inv = client.get("/inventory").json()
        assert "inventory" in inv and "max_long_exposure" in inv

        orders = client.get("/orders").json()
        assert orders["orders_submitted"] > 0

        trades = client.get("/trades").json()
        assert "recent_trades" in trades

        perf = client.get("/performance").json()
        assert perf["agent_name"] == "aegismm_adaptive"
        assert perf["events_processed"] >= 30

        tox = client.get("/toxicity").json()
        assert 0.0 <= tox["overall_score"] <= 1.0
        assert "bid_toxicity" in tox and "ask_toxicity" in tox

        comp = client.get("/comparison").json()
        names = [s["agent_name"] for s in comp["strategies"]]
        assert names == ["fixed_spread", "basic_avellaneda_stoikov", "aegismm_adaptive"]

        # Switch scenario dynamically
        ctrl = client.post(
            "/control/scenario", json={"scenario": "toxic_order_flow", "paused": True}
        ).json()
        assert ctrl["scenario"] == "toxic_order_flow"
        assert ctrl["simulator_paused"] is True

        # Trigger and clear emergency stop
        stop_res = client.post(
            "/control/emergency-stop", json={"active": True, "reason": "test_kill_switch"}
        ).json()
        assert stop_res["emergency_stopped"] is True
        assert client.get("/orders").json()["open_orders"] == []

        clear_res = client.post("/control/emergency-stop", json={"active": False}).json()
        assert clear_res["emergency_stopped"] is False


def test_websocket_live_broadcast_and_ingest_integration(tmp_path: Path) -> None:
    clock = [1_700_000_000_000]
    app = create_app(
        AegisMMConfig(),
        autostart_simulator=False,
        warmup_steps=0,
        clock=lambda: clock[0],
        dashboard_dist=tmp_path / "no_ui",
    )

    with TestClient(app) as client:
        with client.websocket_connect("/ws/live") as ws_live:
            initial = ws_live.receive_json()
            assert initial["type"] == "state_snapshot"
            assert initial["market"]["feed_state"] == "AWAITING_SNAPSHOT"

            # Push a live market SNAPSHOT over /ws/market-data and verify /ws/live receives update!
            with client.websocket_connect("/ws/market-data") as ws_in:
                snap = {
                    "event_id": "api-ws-1",
                    "sequence_id": 1,
                    "symbol": "YUBI-PERP",
                    "event_type": "SNAPSHOT",
                    "event_timestamp_ms": clock[0],
                    "bids": [{"price": "99.98", "quantity": "25"}],
                    "asks": [{"price": "100.02", "quantity": "25"}],
                }
                ws_in.send_text(json.dumps(snap))
                ack = ws_in.receive_json()
                assert ack["status"] == "ACCEPTED"

                # Receive broadcast(s) on /ws/live until LIVE snapshot arrives
                live_msg = ws_live.receive_json()
                while live_msg["market"]["feed_state"] != "LIVE":
                    live_msg = ws_live.receive_json()

                assert live_msg["market"]["mid_price"] == 100.0
                assert live_msg["quotes"]["bid_price"] is not None
                assert live_msg["quotes"]["ask_price"] is not None


def test_built_dashboard_served_when_dist_exists() -> None:
    dist_dir = Path(__file__).resolve().parents[1] / "src" / "dashboard" / "dist"
    app = create_app(
        AegisMMConfig(), autostart_simulator=False, warmup_steps=5, dashboard_dist=dist_dir
    )
    with TestClient(app) as client:
        resp = client.get("/")
        assert resp.status_code == 200
        assert "AegisMM" in resp.text
        assert client.get("/health").json()["status"] == "ok"
