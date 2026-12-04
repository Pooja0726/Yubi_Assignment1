"""WebSocket ingest endpoint (server) and a reference publisher (client).

Wire protocol:

* Endpoint: ``ws://<host>:<port>/ws/market-data``
* Each text frame is one JSON ``MarketEvent`` object.
* For every frame the server sends one ``ack`` JSON object, in order. The ack
  carries the ingestion gate's actual decision (ACCEPTED / ACCEPTED_STALE /
  REJECTED + reason), not just "received".
* ``received_timestamp_ms`` is always stamped by the server clock.

This is **our own** protocol for paper trading and simulation. It is not the
Yubi tournament protocol, which has not been published. That protocol (or a
public exchange) would be handled by an adapter that produces the same payloads.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator, Callable, Iterable, Mapping
from contextlib import asynccontextmanager
from typing import Any

from fastapi import APIRouter, FastAPI, WebSocket, WebSocketDisconnect
from starlette.websockets import WebSocketState

from aegismm.config import AegisMMConfig, FeedConfig
from aegismm.market_data.feed import FeedDecision, RejectReason
from aegismm.market_data.pipeline import MarketDataProcessor, consume
from aegismm.market_data.sources import WebSocketIngestSource

LOGGER = logging.getLogger(__name__)

INGEST_PATH = "/ws/market-data"


def wall_clock_ms() -> int:
    """Current UNIX time in milliseconds."""
    return time.time_ns() // 1_000_000


def _transport_reject(
    reason: RejectReason, event_id: str | None = None, detail: str = ""
) -> dict[str, Any]:
    return {
        "type": "ack",
        "event_id": event_id,
        "sequence_id": None,
        "status": "REJECTED",
        "reason": reason.value,
        "detail": detail,
        "feed_state": None,
        "data_age_ms": None,
        "sequence_gap": 0,
    }


def create_ingest_router(
    source: WebSocketIngestSource,
    feed_config: FeedConfig,
    clock: Callable[[], int] = wall_clock_ms,
    path: str = INGEST_PATH,
) -> APIRouter:
    """Build the ``/ws/market-data`` router bound to ``source``."""
    router = APIRouter()

    @router.websocket(path)
    async def market_data_ingest(websocket: WebSocket) -> None:
        await websocket.accept()
        conn_id = source.new_connection_id()
        await source.connection_opened(conn_id, clock())
        LOGGER.info("ingest connection opened conn=%s", conn_id)
        try:
            while True:
                message = await websocket.receive()
                if message["type"] == "websocket.disconnect":
                    break
                raw: str | bytes | None = message.get("text")
                if raw is None:
                    raw = message.get("bytes")
                if raw is None:
                    await websocket.send_json(_transport_reject(RejectReason.UNSUPPORTED_FRAME))
                    continue
                size = len(raw.encode("utf-8")) if isinstance(raw, str) else len(raw)
                if size > feed_config.ws_max_message_bytes:
                    await websocket.send_json(
                        _transport_reject(
                            RejectReason.MESSAGE_TOO_LARGE,
                            detail=f"{size} > {feed_config.ws_max_message_bytes} bytes",
                        )
                    )
                    continue
                reply: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
                if not source.try_submit(raw, received_timestamp_ms=clock(), reply=reply):
                    await websocket.send_json(_transport_reject(RejectReason.BACKPRESSURE))
                    continue
                try:
                    decision: FeedDecision = await asyncio.wait_for(
                        reply, timeout=feed_config.ws_ack_timeout_s
                    )
                except TimeoutError:
                    await websocket.send_json(_transport_reject(RejectReason.TIMEOUT))
                    continue
                await websocket.send_json(decision.to_ack())
        except WebSocketDisconnect:
            pass
        finally:
            await source.connection_closed(conn_id, clock())
            LOGGER.info("ingest connection closed conn=%s", conn_id)
            if (
                websocket.client_state == WebSocketState.CONNECTED
                and websocket.application_state == WebSocketState.CONNECTED
            ):
                await websocket.close()

    return router


def create_ingest_app(
    config: AegisMMConfig | None = None,
    clock: Callable[[], int] = wall_clock_ms,
    processor: MarketDataProcessor | None = None,
) -> FastAPI:
    """FastAPI app exposing the WebSocket ingest endpoint and a feed status route."""
    cfg = config or AegisMMConfig()
    proc = processor or MarketDataProcessor(cfg)
    source = WebSocketIngestSource(maxsize=cfg.feed.ws_queue_maxsize)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        source.bind()
        consumer = asyncio.create_task(consume(source, proc), name="aegismm-feed-consumer")
        try:
            yield
        finally:
            await source.close()
            await consumer

    app = FastAPI(title="AegisMM Market-Data Ingest", version="0.2.0", lifespan=lifespan)
    app.state.processor = proc
    app.state.source = source
    app.include_router(create_ingest_router(source, cfg.feed, clock))

    @app.get("/feed/status")
    async def feed_status() -> dict[str, Any]:
        status = proc.status(clock())
        status["websocket"] = {
            "active_connections": source.active_connections,
            "queue_depth": source.queue_depth,
            "backpressure_rejections": source.backpressure_rejections,
        }
        return status

    return app


# --------------------------------------------------------------------------
# Reference publisher (client) - pushes events to an ingest endpoint
# --------------------------------------------------------------------------


def prepare_payload(
    payload: Mapping[str, Any],
    restamp_ms: int | None = None,
    id_prefix: str = "",
) -> dict[str, Any]:
    """Prepare one wire payload for publishing.

    ``received_timestamp_ms`` is dropped because the server stamps it. With
    ``restamp_ms``, ``event_timestamp_ms`` is set to the send time. This is what
    you want when replaying historical data into a live endpoint, because the
    original timestamps would otherwise all be flagged as stale.
    """
    out = {k: v for k, v in payload.items() if k != "received_timestamp_ms"}
    if restamp_ms is not None:
        out["event_timestamp_ms"] = restamp_ms
    if id_prefix and isinstance(out.get("event_id"), str):
        out["event_id"] = f"{id_prefix}{out['event_id']}"
    return out


async def publish_payloads(
    url: str,
    payloads: Iterable[Mapping[str, Any]],
    speed: float = 0.0,
    restamp: bool = True,
    id_prefix: str = "",
    clock: Callable[[], int] = wall_clock_ms,
) -> dict[str, int]:
    """Send payloads one at a time, wait for each ack, and return status counts."""
    from websockets.asyncio.client import connect  # local import: client-only dependency

    counts: dict[str, int] = {}
    prev_ts: int | None = None
    async with connect(url) as ws:
        for payload in payloads:
            try:
                original_ts = int(payload.get("event_timestamp_ms"))  # type: ignore[arg-type]
            except (TypeError, ValueError):
                original_ts = None
            if speed > 0 and original_ts is not None and prev_ts is not None:
                delay = (original_ts - prev_ts) / 1_000.0 / speed
                if delay > 0:
                    await asyncio.sleep(delay)
            if original_ts is not None and (prev_ts is None or original_ts > prev_ts):
                prev_ts = original_ts
            message = prepare_payload(payload, clock() if restamp else None, id_prefix)
            await ws.send(json.dumps(message, default=str))
            ack = json.loads(await ws.recv())
            key = ack["status"] if ack["reason"] is None else f"{ack['status']}:{ack['reason']}"
            counts[key] = counts.get(key, 0) + 1
    return counts


__all__ = [
    "INGEST_PATH",
    "create_ingest_app",
    "create_ingest_router",
    "prepare_payload",
    "publish_payloads",
    "wall_clock_ms",
]
