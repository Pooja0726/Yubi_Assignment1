"""Market-data pipeline: gate -> order book -> features (single writer).

``MarketDataProcessor.process`` is the only function that mutates market-data
state. Synchronous callers (backtests) invoke it directly. Asynchronous sources
go through ``consume``, which runs it from exactly one task. Concurrent
publishers therefore never race on book or feature state; they are serialized
by the source queue.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from aegismm.config import AegisMMConfig
from aegismm.market_data.features import FeatureEngine
from aegismm.market_data.feed import (
    BOOK_EVENT_TYPES,
    FeedDecision,
    FeedState,
    FeedStatus,
    IngestItem,
    MarketDataFeed,
)
from aegismm.market_data.orderbook import OrderBook
from aegismm.market_data.sources import MarketDataSource
from aegismm.models import MarketEventType, MarketFeatures

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ProcessedUpdate:
    """Result of processing one ingest item through the full pipeline."""

    decision: FeedDecision
    features: MarketFeatures | None
    processing_latency_ns: int


class MarketDataProcessor:
    """Owns the ingestion gate, the order book and the feature engine."""

    def __init__(self, config: AegisMMConfig | None = None) -> None:
        self.config = config or AegisMMConfig()
        symbol = self.config.exchange.symbol
        self.feed = MarketDataFeed(self.config.feed, self.config.exchange)
        self.book = OrderBook(symbol, depth=self.config.exchange.book_depth_levels)
        self.features = FeatureEngine(self.config.features, symbol)
        self.latest_features: MarketFeatures | None = None
        self.processed_count = 0

    def process(self, item: IngestItem) -> ProcessedUpdate:
        start = time.perf_counter_ns()
        prev_state = self.feed.state
        decision = self.feed.process(item)
        features: MarketFeatures | None = None

        if self.feed.state != FeedState.LIVE:
            if prev_state == FeedState.LIVE or self.book.is_synced:
                # Lost sync: book contents can no longer be trusted.
                self.book.invalidate()
                self.features.reset_flow_baseline()
                self.latest_features = None
        elif decision.accepted and decision.event is not None:
            event = decision.event
            if event.event_type in BOOK_EVENT_TYPES:
                if prev_state != FeedState.LIVE:
                    self.features.reset_flow_baseline()
                self.book.apply_event(event)
                self.features.on_book(self.book, event.event_timestamp_ms)
            elif event.event_type == MarketEventType.TRADE and event.trade is not None:
                self.features.on_trade(event.trade)

            if event.event_type in BOOK_EVENT_TYPES or event.event_type == MarketEventType.TRADE:
                features = self.features.compute(
                    self.book,
                    timestamp_ms=event.event_timestamp_ms,
                    data_age_ms=event.data_age_ms,
                    is_valid=decision.status == FeedStatus.ACCEPTED,
                )
                self.latest_features = features

        self.processed_count += 1
        return ProcessedUpdate(decision, features, time.perf_counter_ns() - start)

    def status(self, now_ms: int | None = None) -> dict[str, Any]:
        """JSON-serializable view of the pipeline state."""
        book: dict[str, Any] | None = None
        if self.book.is_synced:
            book = {
                "best_bid": str(self.book.best_bid) if self.book.best_bid is not None else None,
                "best_bid_qty": str(self.book.best_bid_qty),
                "best_ask": str(self.book.best_ask) if self.book.best_ask is not None else None,
                "best_ask_qty": str(self.book.best_ask_qty),
                "last_sequence_id": self.book.last_sequence_id,
                "last_timestamp_ms": self.book.last_timestamp_ms,
            }
        return {
            "symbol": self.config.exchange.symbol,
            "feed_state": self.feed.state.value,
            "is_stale": self.feed.is_stale(now_ms) if now_ms is not None else None,
            "last_sequence_id": self.feed.last_sequence_id,
            "processed": self.processed_count,
            "stats": self.feed.stats.to_dict(),
            "book": book,
            "features": (
                self.latest_features.model_dump(mode="json") if self.latest_features else None
            ),
        }


async def consume(
    source: MarketDataSource,
    processor: MarketDataProcessor,
    on_update: Callable[[ProcessedUpdate], None] | None = None,
) -> int:
    """Run ``processor`` over ``source`` from a single task. Returns items processed."""
    count = 0
    async for item in source.stream():
        try:
            update = processor.process(item)
        except Exception as exc:  # never let one bad item kill ingestion; log loudly
            LOGGER.exception("Unhandled error processing item from source=%s", item.source)
            if item.reply is not None and not item.reply.done():
                item.reply.set_exception(exc)
            continue
        if item.reply is not None and not item.reply.done():
            item.reply.set_result(update.decision)
        if on_update is not None:
            on_update(update)
        count += 1
    return count
