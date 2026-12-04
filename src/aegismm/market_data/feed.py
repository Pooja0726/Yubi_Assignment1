"""Unified market-data ingestion gate.

Every market-data source (internal simulator, CSV replay, WebSocket ingest and
future exchange adapters) produces ``IngestItem`` objects. All of them pass
through one ``MarketDataFeed.process`` call before anything reaches the order
book, the feature engine or the trading engine. The gate is a deterministic
**single-writer** state machine. It is only ever called from one consumer, so
its state transitions are atomic with respect to other events.

Validation order for a data event (first failure wins)
------------------------------------------------------
1. Schema:     JSON / mapping -> ``MarketEvent`` (Pydantic, ``extra="forbid"``)
               -> ``SCHEMA_INVALID``
2. Symbol      -> ``WRONG_SYMBOL``
3. Dedup by ``event_id`` (bounded window)            -> ``DUPLICATE_EVENT``
4. Clock skew: event_ts > received_ts + skew          -> ``FUTURE_TIMESTAMP``
   (control events HEARTBEAT / DISCONNECT / RECONNECT stop here and are applied)
5. Tick and lot alignment                             -> ``NOT_TICK_ALIGNED`` / ``NOT_LOT_ALIGNED``
6. Book events must contain at least one level        -> ``INVALID_BOOK``
7. Sync state: only a SNAPSHOT is accepted unless LIVE -> ``FEED_NOT_SYNCED``
8. Sequence: ``sequence_id`` must strictly increase   -> ``OUT_OF_ORDER``
   (a SNAPSHOT taken while not LIVE re-baselines the sequence)
9. Time: event_ts must not decrease                   -> ``NON_MONOTONIC_TIMESTAMP``
10. Price sanity vs last accepted mid                 -> ``PRICE_JUMP``

Accepted events whose transport delay (received - event timestamp) exceeds
``max_market_data_age_ms`` are returned as ``ACCEPTED_STALE``. They still update
the book because they are the newest information available, but downstream
consumers must not quote on them.

Out-of-order policy: book events carry the full top-N levels, so a late (older)
event would move the book backwards. Late events are therefore **dropped**,
not reordered. Forward gaps are counted, and the next accepted event repairs
the book.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
from collections import Counter, deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from enum import Enum
from typing import Any

from aegismm.config import ExchangeConfig, FeedConfig
from aegismm.models import MarketEvent, MarketEventType

LOGGER = logging.getLogger(__name__)

ZERO = Decimal("0")
CONTROL_EVENT_TYPES = frozenset(
    {MarketEventType.HEARTBEAT, MarketEventType.DISCONNECT, MarketEventType.RECONNECT}
)
BOOK_EVENT_TYPES = frozenset({MarketEventType.SNAPSHOT, MarketEventType.BOOK_UPDATE})


class FeedState(str, Enum):
    """Synchronization state of the ingestion gate."""

    AWAITING_SNAPSHOT = "AWAITING_SNAPSHOT"
    LIVE = "LIVE"
    DISCONNECTED = "DISCONNECTED"


class FeedStatus(str, Enum):
    """Outcome for a single ingested item."""

    ACCEPTED = "ACCEPTED"
    ACCEPTED_STALE = "ACCEPTED_STALE"
    REJECTED = "REJECTED"


class RejectReason(str, Enum):
    """Why an item was rejected. The last four are transport-level (WebSocket)."""

    SCHEMA_INVALID = "SCHEMA_INVALID"
    WRONG_SYMBOL = "WRONG_SYMBOL"
    DUPLICATE_EVENT = "DUPLICATE_EVENT"
    FUTURE_TIMESTAMP = "FUTURE_TIMESTAMP"
    NOT_TICK_ALIGNED = "NOT_TICK_ALIGNED"
    NOT_LOT_ALIGNED = "NOT_LOT_ALIGNED"
    INVALID_BOOK = "INVALID_BOOK"
    FEED_NOT_SYNCED = "FEED_NOT_SYNCED"
    OUT_OF_ORDER = "OUT_OF_ORDER"
    NON_MONOTONIC_TIMESTAMP = "NON_MONOTONIC_TIMESTAMP"
    PRICE_JUMP = "PRICE_JUMP"
    # Transport-level rejections emitted by the WebSocket endpoint itself.
    BACKPRESSURE = "BACKPRESSURE"
    MESSAGE_TOO_LARGE = "MESSAGE_TOO_LARGE"
    UNSUPPORTED_FRAME = "UNSUPPORTED_FRAME"
    TIMEOUT = "TIMEOUT"


class ConnectionState(str, Enum):
    """Transport connectivity transitions reported by streaming sources."""

    CONNECTED = "CONNECTED"
    DISCONNECTED = "DISCONNECTED"


@dataclass(frozen=True, slots=True)
class ConnectionSignal:
    """Out-of-band transport signal (not a market event) from a streaming source."""

    state: ConnectionState
    timestamp_ms: int
    connection_id: str = ""


@dataclass(frozen=True, slots=True)
class IngestItem:
    """Common envelope produced by every market-data source.

    ``payload`` may be an already-built ``MarketEvent`` (simulator), a mapping
    (CSV row / decoded JSON), a raw JSON string (WebSocket frame) or a
    ``ConnectionSignal``. ``received_timestamp_ms``, if set, is the receiver's
    authoritative receive time and overrides any value in the payload.
    ``reply`` is an optional future resolved with the ``FeedDecision``.
    """

    payload: MarketEvent | Mapping[str, Any] | str | bytes | ConnectionSignal
    source: str
    received_timestamp_ms: int | None = None
    reply: asyncio.Future[Any] | None = None


@dataclass(frozen=True, slots=True)
class FeedDecision:
    """Deterministic, auditable result of gating one ingest item."""

    status: FeedStatus
    source: str
    feed_state: FeedState
    reason: RejectReason | None = None
    event: MarketEvent | None = None
    event_id: str | None = None
    sequence_id: int | None = None
    data_age_ms: int | None = None
    sequence_gap: int = 0
    detail: str = ""

    @property
    def accepted(self) -> bool:
        return self.status != FeedStatus.REJECTED

    def to_ack(self) -> dict[str, Any]:
        """JSON-serializable acknowledgement for the WebSocket protocol."""
        return {
            "type": "ack",
            "event_id": self.event_id,
            "sequence_id": self.sequence_id,
            "status": self.status.value,
            "reason": self.reason.value if self.reason else None,
            "detail": self.detail,
            "feed_state": self.feed_state.value,
            "data_age_ms": self.data_age_ms,
            "sequence_gap": self.sequence_gap,
        }


@dataclass
class FeedStats:
    """Cumulative ingestion counters."""

    received: int = 0
    accepted: int = 0
    accepted_stale: int = 0
    rejected: int = 0
    rejected_by_reason: Counter[str] = field(default_factory=Counter)
    received_by_source: Counter[str] = field(default_factory=Counter)
    sequence_gaps: int = 0
    missing_sequence_ids: int = 0
    disconnects: int = 0
    reconnects: int = 0
    resyncs: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "received": self.received,
            "accepted": self.accepted,
            "accepted_stale": self.accepted_stale,
            "rejected": self.rejected,
            "rejected_by_reason": dict(sorted(self.rejected_by_reason.items())),
            "received_by_source": dict(sorted(self.received_by_source.items())),
            "sequence_gaps": self.sequence_gaps,
            "missing_sequence_ids": self.missing_sequence_ids,
            "disconnects": self.disconnects,
            "reconnects": self.reconnects,
            "resyncs": self.resyncs,
        }


class BoundedIdSet:
    """FIFO-evicting set used for event-id deduplication with bounded memory."""

    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self._capacity = capacity
        self._order: deque[str] = deque()
        self._ids: set[str] = set()

    def __contains__(self, item: object) -> bool:
        return item in self._ids

    def __len__(self) -> int:
        return len(self._ids)

    def add(self, item: str) -> None:
        if item in self._ids:
            return
        if len(self._order) >= self._capacity:
            self._ids.discard(self._order.popleft())
        self._order.append(item)
        self._ids.add(item)


def _is_multiple(value: Decimal, step: Decimal) -> bool:
    return (value % step) == ZERO


def _short(exc: BaseException, limit: int = 300) -> str:
    text = " ".join(str(exc).split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


class MarketDataFeed:
    """Single-writer validation, deduplication, ordering and sync state machine."""

    def __init__(self, feed_config: FeedConfig, exchange_config: ExchangeConfig) -> None:
        self.config = feed_config
        self.symbol = exchange_config.symbol
        self.tick_size = exchange_config.tick_size
        self.lot_size = exchange_config.lot_size
        self.state = (
            FeedState.AWAITING_SNAPSHOT
            if feed_config.require_snapshot_on_start
            else FeedState.LIVE
        )
        self.stats = FeedStats()
        self._seen = BoundedIdSet(feed_config.dedup_capacity)
        self._last_sequence_id: int | None = None
        self._last_data_ts_ms: int | None = None
        self._last_mid: Decimal | None = None
        self._last_received_ms: int | None = None
        self._ever_connected = False
        self._has_synced_once = not feed_config.require_snapshot_on_start

    # ----------------------------------------------------------------- public
    @property
    def last_sequence_id(self) -> int | None:
        return self._last_sequence_id

    @property
    def last_received_ms(self) -> int | None:
        return self._last_received_ms

    def is_stale(self, now_ms: int) -> bool:
        """True if no event has been accepted within ``max_market_data_age_ms``."""
        if self._last_received_ms is None:
            return True
        return now_ms - self._last_received_ms > self.config.max_market_data_age_ms

    def process(self, item: IngestItem) -> FeedDecision:
        """Gate one ingest item. Never raises for bad input; returns a decision."""
        self.stats.received += 1
        self.stats.received_by_source[item.source] += 1

        if isinstance(item.payload, ConnectionSignal):
            return self._apply_connection_signal(item.payload, item.source)

        event, error, event_id_hint = self._decode(item)
        if event is None:
            return self._reject(
                item.source, RejectReason.SCHEMA_INVALID, event_id=event_id_hint, detail=error
            )
        return self._validate(event, item.source)

    # --------------------------------------------------------------- decoding
    @staticmethod
    def _decode(item: IngestItem) -> tuple[MarketEvent | None, str, str | None]:
        payload = item.payload
        hint: str | None = None
        try:
            if isinstance(payload, MarketEvent):
                event = payload
                if item.received_timestamp_ms is not None:
                    event = event.model_copy(
                        update={"received_timestamp_ms": item.received_timestamp_ms}
                    )
                return event, "", event.event_id
            data: Any = json.loads(payload) if isinstance(payload, str | bytes) else payload
            if not isinstance(data, Mapping):
                return None, "payload must be a JSON object", None
            raw_id = data.get("event_id")
            hint = raw_id if isinstance(raw_id, str) else None
            if item.received_timestamp_ms is not None:
                data = {**data, "received_timestamp_ms": item.received_timestamp_ms}
            return MarketEvent.model_validate(data), "", hint
        except (ValueError, TypeError) as exc:  # pydantic ValidationError / JSONDecodeError
            return None, _short(exc), hint

    # ------------------------------------------------------------- validation
    def _validate(self, event: MarketEvent, source: str) -> FeedDecision:
        if event.symbol != self.symbol:
            return self._reject(
                source,
                RejectReason.WRONG_SYMBOL,
                event,
                detail=f"expected {self.symbol!r}, got {event.symbol!r}",
            )
        if event.event_id in self._seen:
            return self._reject(source, RejectReason.DUPLICATE_EVENT, event)
        if event.event_timestamp_ms > event.received_timestamp_ms + self.config.max_clock_skew_ms:
            return self._reject(
                source,
                RejectReason.FUTURE_TIMESTAMP,
                event,
                detail=(
                    f"event_ts={event.event_timestamp_ms} > received_ts="
                    f"{event.received_timestamp_ms} + skew={self.config.max_clock_skew_ms}"
                ),
            )
        if event.event_type in CONTROL_EVENT_TYPES:
            return self._apply_control_event(event, source)

        alignment_error = self._check_alignment(event)
        if alignment_error is not None:
            reason, detail = alignment_error
            return self._reject(source, reason, event, detail=detail)

        is_book = event.event_type in BOOK_EVENT_TYPES
        if is_book and not event.bids and not event.asks:
            return self._reject(source, RejectReason.INVALID_BOOK, event, detail="empty book")

        is_snapshot = event.event_type == MarketEventType.SNAPSHOT
        if self.state != FeedState.LIVE and not is_snapshot:
            return self._reject(
                source,
                RejectReason.FEED_NOT_SYNCED,
                event,
                detail=f"feed state {self.state.value}; SNAPSHOT required",
            )
        rebaseline = is_snapshot and self.state != FeedState.LIVE

        gap = 0
        if not rebaseline and self._last_sequence_id is not None:
            if event.sequence_id <= self._last_sequence_id:
                return self._reject(
                    source,
                    RejectReason.OUT_OF_ORDER,
                    event,
                    detail=f"sequence_id {event.sequence_id} <= last {self._last_sequence_id}",
                )
            gap = event.sequence_id - self._last_sequence_id - 1

        if self._last_data_ts_ms is not None and event.event_timestamp_ms < self._last_data_ts_ms:
            return self._reject(
                source,
                RejectReason.NON_MONOTONIC_TIMESTAMP,
                event,
                detail=f"event_ts {event.event_timestamp_ms} < last {self._last_data_ts_ms}",
            )

        event_mid = self._event_mid(event)
        if not rebaseline and self._last_mid is not None:
            probe = event_mid if is_book else (event.trade.price if event.trade else None)
            if probe is not None:
                jump = abs(math.log(float(probe) / float(self._last_mid)))
                if jump > math.log1p(self.config.max_price_jump_pct):
                    return self._reject(
                        source,
                        RejectReason.PRICE_JUMP,
                        event,
                        detail=f"price {probe} vs last mid {self._last_mid}",
                    )

        # ---- accept (atomic state update) ----
        self._seen.add(event.event_id)
        self._last_sequence_id = event.sequence_id
        self._last_data_ts_ms = event.event_timestamp_ms
        self._touch_received(event.received_timestamp_ms)
        if is_book and event_mid is not None:
            self._last_mid = event_mid
        if gap > 0:
            self.stats.sequence_gaps += 1
            self.stats.missing_sequence_ids += gap
        if rebaseline:
            if self._has_synced_once:
                self.stats.resyncs += 1
            self._has_synced_once = True
            self.state = FeedState.LIVE
        return self._accept(event, source, gap)

    def _check_alignment(self, event: MarketEvent) -> tuple[RejectReason, str] | None:
        prices: list[Decimal] = [lvl.price for lvl in event.bids]
        prices.extend(lvl.price for lvl in event.asks)
        qtys: list[Decimal] = [lvl.quantity for lvl in event.bids]
        qtys.extend(lvl.quantity for lvl in event.asks)
        if event.trade is not None:
            prices.append(event.trade.price)
            qtys.append(event.trade.quantity)
        if event.last_trade_price is not None:
            prices.append(event.last_trade_price)
        for price in prices:
            if not _is_multiple(price, self.tick_size):
                return (
                    RejectReason.NOT_TICK_ALIGNED,
                    f"price {price} not a multiple of {self.tick_size}",
                )
        for qty in qtys:
            if not _is_multiple(qty, self.lot_size):
                return (
                    RejectReason.NOT_LOT_ALIGNED,
                    f"quantity {qty} not a multiple of {self.lot_size}",
                )
        return None

    @staticmethod
    def _event_mid(event: MarketEvent) -> Decimal | None:
        if event.best_bid is None or event.best_ask is None:
            return None
        return (event.best_bid + event.best_ask) / Decimal("2")

    # ------------------------------------------------------- control handling
    def _apply_control_event(self, event: MarketEvent, source: str) -> FeedDecision:
        self._seen.add(event.event_id)
        self._touch_received(event.received_timestamp_ms)
        if event.event_type == MarketEventType.DISCONNECT:
            self._mark_disconnected()
        elif event.event_type == MarketEventType.RECONNECT:
            self._mark_reconnected()
        return self._accept(event, source, 0)

    def _apply_connection_signal(self, signal: ConnectionSignal, source: str) -> FeedDecision:
        if signal.state == ConnectionState.DISCONNECTED:
            self._mark_disconnected()
        else:
            if self._ever_connected:
                self._mark_reconnected()
            self._ever_connected = True
        LOGGER.info(
            "connection signal source=%s state=%s conn=%s feed_state=%s",
            source,
            signal.state.value,
            signal.connection_id,
            self.state.value,
        )
        self.stats.accepted += 1
        return FeedDecision(
            status=FeedStatus.ACCEPTED,
            source=source,
            feed_state=self.state,
            detail=f"connection {signal.state.value}",
        )

    def _mark_disconnected(self) -> None:
        if self.state != FeedState.DISCONNECTED:
            self.stats.disconnects += 1
        self.state = FeedState.DISCONNECTED

    def _mark_reconnected(self) -> None:
        self.stats.reconnects += 1
        # Conservative: after any reconnect the book must be rebuilt from a snapshot.
        self.state = FeedState.AWAITING_SNAPSHOT

    # ---------------------------------------------------------------- results
    def _touch_received(self, received_ms: int) -> None:
        if self._last_received_ms is None or received_ms > self._last_received_ms:
            self._last_received_ms = received_ms

    def _accept(self, event: MarketEvent, source: str, gap: int) -> FeedDecision:
        age = event.data_age_ms
        stale = age > self.config.max_market_data_age_ms
        if stale:
            self.stats.accepted_stale += 1
        else:
            self.stats.accepted += 1
        return FeedDecision(
            status=FeedStatus.ACCEPTED_STALE if stale else FeedStatus.ACCEPTED,
            source=source,
            feed_state=self.state,
            event=event,
            event_id=event.event_id,
            sequence_id=event.sequence_id,
            data_age_ms=age,
            sequence_gap=gap,
        )

    def _reject(
        self,
        source: str,
        reason: RejectReason,
        event: MarketEvent | None = None,
        event_id: str | None = None,
        detail: str = "",
    ) -> FeedDecision:
        self.stats.rejected += 1
        self.stats.rejected_by_reason[reason.value] += 1
        LOGGER.debug(
            "feed reject source=%s reason=%s event_id=%s detail=%s",
            source,
            reason.value,
            event.event_id if event else event_id,
            detail,
        )
        return FeedDecision(
            status=FeedStatus.REJECTED,
            source=source,
            feed_state=self.state,
            reason=reason,
            event_id=event.event_id if event else event_id,
            sequence_id=event.sequence_id if event else None,
            data_age_ms=event.data_age_ms if event else None,
            detail=detail,
        )
