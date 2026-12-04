"""FastAPI REST endpoints, live telemetry WebSocket, and market-data ingest router."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict

from aegismm.api.runtime import LiveTradingRuntime
from aegismm.config import AegisMMConfig
from aegismm.market_data.sources import WebSocketIngestSource
from aegismm.market_data.ws_ingest import create_ingest_router, wall_clock_ms
from aegismm.models import ScenarioType

LOGGER = logging.getLogger(__name__)


class ScenarioControlRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scenario: ScenarioType | None = None
    paused: bool | None = None


class EmergencyStopRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    active: bool
    reason: str = "operator_emergency_stop"


async def _consume_ws_into_runtime(
    source: WebSocketIngestSource,
    runtime: LiveTradingRuntime,
) -> None:
    async for item in source.stream():
        try:
            decision = runtime.ingest_item(item)
            if item.reply is not None and not item.reply.done():
                item.reply.set_result(decision)
        except Exception as exc:
            LOGGER.exception("Unhandled error in WS ingest runtime consumer")
            if item.reply is not None and not item.reply.done():
                item.reply.set_exception(exc)


async def _background_simulator_loop(
    runtime: LiveTradingRuntime,
    stop_event: asyncio.Event,
    interval_s: float,
) -> None:
    while not stop_event.is_set():
        if not runtime.simulator_paused:
            runtime.step_simulator_once()
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval_s)
        except TimeoutError:
            pass


def create_app(
    config: AegisMMConfig | None = None,
    autostart_simulator: bool = True,
    warmup_steps: int = 25,
    clock: Callable[[], int] = wall_clock_ms,
    dashboard_dist: Path | None = None,
) -> FastAPI:
    """Create the full AegisMM FastAPI + WebSocket application."""
    cfg = config or AegisMMConfig()
    runtime = LiveTradingRuntime(cfg)
    ws_source = WebSocketIngestSource(maxsize=cfg.feed.ws_queue_maxsize)

    for _ in range(max(0, warmup_steps)):
        runtime.step_simulator_once()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        ws_source.bind()
        ws_consumer = asyncio.create_task(
            _consume_ws_into_runtime(ws_source, runtime),
            name="aegismm-ws-runtime-consumer",
        )
        stop_sim = asyncio.Event()
        sim_task: asyncio.Task[None] | None = None
        if autostart_simulator:
            interval_s = max(0.05, cfg.simulator.step_ms / 1_000.0)
            sim_task = asyncio.create_task(
                _background_simulator_loop(runtime, stop_sim, interval_s),
                name="aegismm-live-simulator",
            )
        try:
            yield
        finally:
            stop_sim.set()
            if sim_task is not None:
                await sim_task
            await ws_source.close()
            await ws_consumer

    app = FastAPI(
        title="AegisMM – Adversarial Market-Making Engine API",
        version="0.7.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.runtime = runtime
    app.state.ws_source = ws_source
    app.include_router(create_ingest_router(ws_source, cfg.feed, clock))

    @app.get("/health")
    async def get_health() -> dict[str, Any]:
        return {
            "status": "ok",
            "symbol": cfg.exchange.symbol,
            "feed_state": runtime.primary.processor.feed.state.value,
            "exchange_connected": runtime.primary.exchange.is_connected,
            "emergency_stopped": runtime.primary.risk_manager.is_emergency_stopped,
            "scenario": runtime.stream_generator.scenario.value,
            "simulator_paused": runtime.simulator_paused,
        }

    @app.get("/market")
    async def get_market() -> dict[str, Any]:
        return runtime.market_snapshot()

    @app.get("/quotes")
    async def get_quotes() -> dict[str, Any]:
        return runtime.quotes_snapshot()

    @app.get("/inventory")
    async def get_inventory() -> dict[str, Any]:
        return runtime.inventory_snapshot()

    @app.get("/orders")
    async def get_orders() -> dict[str, Any]:
        return runtime.orders_snapshot()

    @app.get("/trades")
    async def get_trades() -> dict[str, Any]:
        return runtime.trades_snapshot()

    @app.get("/performance")
    async def get_performance() -> dict[str, Any]:
        return runtime.performance_snapshot()

    @app.get("/risk")
    async def get_risk() -> dict[str, Any]:
        return runtime.risk_snapshot()

    @app.get("/toxicity")
    async def get_toxicity() -> dict[str, Any]:
        return runtime.toxicity_snapshot()

    @app.get("/comparison")
    async def get_comparison() -> dict[str, Any]:
        return runtime.comparison_snapshot()

    @app.post("/control/scenario")
    async def post_control_scenario(req: ScenarioControlRequest) -> dict[str, Any]:
        if req.scenario is not None:
            runtime.set_scenario(req.scenario)
        if req.paused is not None:
            runtime.simulator_paused = req.paused
        if req.scenario is not None and not runtime.simulator_paused:
            runtime.step_simulator_once()
            snapshot = runtime.full_state_snapshot()
        else:
            snapshot = runtime.broadcast_state()
        return {
            "scenario": runtime.stream_generator.scenario.value,
            "simulator_paused": runtime.simulator_paused,
            "state": snapshot,
        }

    @app.post("/control/emergency-stop")
    async def post_emergency_stop(req: EmergencyStopRequest) -> dict[str, Any]:
        now_ts = clock()
        if req.active:
            runtime.primary.risk_manager.trigger_emergency_stop(
                reason=req.reason,
                timestamp_ms=now_ts,
                state=runtime.primary.inventory.state(),
            )
            runtime.primary.order_manager.cancel_all_orders(
                timestamp_ms=now_ts, reason=req.reason
            )
        else:
            runtime.primary.risk_manager.reset_emergency_stop(timestamp_ms=now_ts)
        snapshot = runtime.broadcast_state()
        out = runtime.risk_snapshot()
        out["state"] = snapshot
        return out

    @app.post("/control/reset")
    async def post_reset() -> dict[str, Any]:
        runtime.reset()
        for _ in range(max(0, warmup_steps)):
            runtime.step_simulator_once()
        snapshot = runtime.broadcast_state()
        return {
            "status": "reset",
            "scenario": runtime.stream_generator.scenario.value,
            "state": snapshot,
        }

    @app.websocket("/ws/live")
    async def websocket_live_state(websocket: WebSocket) -> None:
        await websocket.accept()
        sub_queue = runtime.subscribe()
        recv_task: asyncio.Task[Any] | None = None
        push_task: asyncio.Task[dict[str, Any]] | None = None
        try:
            await websocket.send_json(runtime.full_state_snapshot())
            recv_task = asyncio.create_task(websocket.receive())
            while True:
                push_task = asyncio.create_task(sub_queue.get())
                done, _ = await asyncio.wait(
                    {recv_task, push_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if recv_task in done:
                    if not push_task.done():
                        push_task.cancel()
                    msg = recv_task.result()
                    if msg["type"] == "websocket.disconnect":
                        break
                    recv_task = asyncio.create_task(websocket.receive())
                elif push_task in done:
                    await websocket.send_json(push_task.result())
        except WebSocketDisconnect:
            pass
        finally:
            if recv_task is not None and not recv_task.done():
                recv_task.cancel()
            if push_task is not None and not push_task.done():
                push_task.cancel()
            runtime.unsubscribe(sub_queue)

    # Optionally mount built React dashboard if present (backend works standalone if absent)
    resolved_dist = dashboard_dist or (
        Path(__file__).resolve().parents[2] / "dashboard" / "dist"
    )
    if resolved_dist.is_dir() and (resolved_dist / "index.html").is_file():
        app.mount("/", StaticFiles(directory=str(resolved_dist), html=True), name="dashboard")

    return app
