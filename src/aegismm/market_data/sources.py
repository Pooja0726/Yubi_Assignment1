"""Market-data sources behind one common interface.

Every source yields ``IngestItem`` envelopes and does **no** validation of its
own beyond transport framing. Schema, timestamp, deduplication and ordering
checks all happen in ``feed.MarketDataFeed``, so every source is treated the
same way.

Sources
-------
* ``SimulatorSource``      - internal stochastic simulator (10 regimes)
* ``CsvReplaySource``      - row-by-row replay of recorded / generated CSV data
* ``WebSocketIngestSource`` - real-time events pushed to our ingest endpoint

Adding a public exchange later means writing an adapter that maps the
exchange's messages to the documented JSON payload (or ``MarketEvent``) and
yields ``IngestItem`` objects. Nothing downstream changes.
"""

from __future__ import annotations

import asyncio
import csv
import itertools
import logging
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Iterator, Mapping
from pathlib import Path
from typing import Any

from aegismm.config import SimulatorConfig
from aegismm.market_data.feed import ConnectionSignal, ConnectionState, IngestItem
from aegismm.market_data.simulator import MarketSimulator, csv_row_to_payload
from aegismm.models import MarketEvent

LOGGER = logging.getLogger(__name__)


class MarketDataSource(ABC):
    """Common interface: an asynchronous stream of ``IngestItem`` envelopes."""

    name: str = "source"

    @abstractmethod
    def stream(self) -> AsyncIterator[IngestItem]:
        """Yield ingest items until the source is exhausted or closed."""


def _payload_timestamp(payload: Any) -> int | None:
    if isinstance(payload, MarketEvent):
        return payload.event_timestamp_ms
    if isinstance(payload, Mapping):
        try:
            return int(payload.get("event_timestamp_ms"))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return None
    return None


class ReplayableSource(MarketDataSource):
    """A finite, deterministic source that can also be consumed synchronously.

    ``speed == 0`` replays as fast as possible. ``speed == 1.0`` replays in real
    time, following the event timestamps. ``speed == 10`` replays ten times
    faster than real time.
    """

    def __init__(self, speed: float = 0.0) -> None:
        if speed < 0:
            raise ValueError("speed must be >= 0")
        self.speed = speed

    @abstractmethod
    def iter_items(self) -> Iterator[IngestItem]:
        """Synchronous deterministic iteration (used by backtests)."""

    async def stream(self) -> AsyncIterator[IngestItem]:
        prev_ts: int | None = None
        for item in self.iter_items():
            ts = _payload_timestamp(item.payload)
            delay = 0.0
            if self.speed > 0 and ts is not None and prev_ts is not None and ts > prev_ts:
                delay = (ts - prev_ts) / 1_000.0 / self.speed
            if ts is not None and (prev_ts is None or ts > prev_ts):
                prev_ts = ts
            # Always yield control so a fast replay cannot starve the event loop.
            await asyncio.sleep(delay)
            yield item


class SimulatorSource(ReplayableSource):
    """Internal stochastic market simulator as a market-data source."""

    name = "simulator"

    def __init__(self, config: SimulatorConfig | None = None, speed: float = 0.0) -> None:
        super().__init__(speed)
        self.config = config or SimulatorConfig()

    def iter_items(self) -> Iterator[IngestItem]:
        for event in MarketSimulator(self.config).generate_events():
            yield IngestItem(payload=event, source=self.name)


class CsvReplaySource(ReplayableSource):
    """Streams CSV rows as raw payloads. Invalid rows are rejected by the gate, one by one."""

    name = "csv"

    def __init__(self, path: Path | str, speed: float = 0.0) -> None:
        super().__init__(speed)
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"CSV replay file not found: {self.path}")

    def iter_items(self) -> Iterator[IngestItem]:
        with self.path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                yield IngestItem(payload=csv_row_to_payload(row), source=self.name)


_CLOSE = object()


class WebSocketIngestSource(MarketDataSource):
    """Bridges WebSocket connections into the single-writer consumer queue.

    * Frames are queued **raw**. Parsing happens in the gate, so WebSocket
      payloads are validated exactly like simulator and CSV events.
    * The receiver stamps ``received_timestamp_ms`` with its own clock. A value
      sent by the publisher is never trusted.
    * Data frames use a bounded queue. When it is full, ``try_submit`` returns
      False and the endpoint answers ``BACKPRESSURE`` instead of buffering
      without limit.
    * Connection transitions (0 -> 1 active publishers, 1 -> 0) become
      ``ConnectionSignal`` items. They are enqueued with ``await put`` so they
      are never dropped.
    """

    name = "websocket"

    def __init__(self, maxsize: int = 10_000) -> None:
        if maxsize < 1:
            raise ValueError("maxsize must be >= 1")
        self.maxsize = maxsize
        self._queue: asyncio.Queue[Any] | None = None
        self._active: set[str] = set()
        self._conn_counter = itertools.count(1)
        self.backpressure_rejections = 0

    def bind(self) -> None:
        """Create the queue inside the running event loop (call at app startup)."""
        self._queue = asyncio.Queue(maxsize=self.maxsize)

    @property
    def active_connections(self) -> int:
        return len(self._active)

    @property
    def queue_depth(self) -> int:
        return self._queue.qsize() if self._queue is not None else 0

    def _require_queue(self) -> asyncio.Queue[Any]:
        if self._queue is None:
            raise RuntimeError("WebSocketIngestSource.bind() must be called before use")
        return self._queue

    def new_connection_id(self) -> str:
        return f"ws-{next(self._conn_counter)}"

    async def connection_opened(self, connection_id: str, timestamp_ms: int) -> None:
        queue = self._require_queue()
        was_idle = not self._active
        self._active.add(connection_id)
        if was_idle:
            signal = ConnectionSignal(ConnectionState.CONNECTED, timestamp_ms, connection_id)
            await queue.put(IngestItem(payload=signal, source=self.name))

    async def connection_closed(self, connection_id: str, timestamp_ms: int) -> None:
        queue = self._require_queue()
        self._active.discard(connection_id)
        if not self._active:
            await queue.put(
                IngestItem(
                    payload=ConnectionSignal(
                        ConnectionState.DISCONNECTED, timestamp_ms, connection_id
                    ),
                    source=self.name,
                )
            )

    def try_submit(
        self,
        raw: str | bytes,
        received_timestamp_ms: int,
        reply: asyncio.Future[Any] | None,
    ) -> bool:
        """Enqueue a raw frame without blocking. Returns False under backpressure."""
        queue = self._require_queue()
        try:
            queue.put_nowait(
                IngestItem(
                    payload=raw,
                    source=self.name,
                    received_timestamp_ms=received_timestamp_ms,
                    reply=reply,
                )
            )
        except asyncio.QueueFull:
            self.backpressure_rejections += 1
            return False
        return True

    async def close(self) -> None:
        """Signal the consumer to stop after draining items already queued."""
        await self._require_queue().put(_CLOSE)

    async def stream(self) -> AsyncIterator[IngestItem]:
        queue = self._require_queue()
        while True:
            item = await queue.get()
            if item is _CLOSE:
                LOGGER.info("websocket ingest source closed")
                return
            yield item
