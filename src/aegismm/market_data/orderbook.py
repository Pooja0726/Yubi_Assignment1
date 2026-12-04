"""L2 order book maintained from validated market events.

Update semantics:

* ``SNAPSHOT`` and ``BOOK_UPDATE`` events carry the **complete top-N levels** of
  both sides. Applying one *replaces* the book. Because every update is
  self-contained, a single lost update cannot corrupt the book; the next update
  repairs it.
* ``apply_delta`` supports incremental per-level updates (quantity ``0`` deletes a
  level). This is for future exchange adapters that publish diff-depth streams.
  Deltas are only accepted on a synced book, and a delta that would cross the
  book invalidates it until the next snapshot.

The book stores exact ``Decimal`` prices and quantities. It never sees an event
the ingestion gate (``feed.MarketDataFeed``) has not accepted.
"""

from __future__ import annotations

from decimal import Decimal

from aegismm.models import (
    BookSnapshot,
    MarketEvent,
    MarketEventType,
    PriceLevel,
    Side,
)

ZERO = Decimal("0")
TWO = Decimal("2")
_BOOK_EVENTS = frozenset({MarketEventType.SNAPSHOT, MarketEventType.BOOK_UPDATE})


class OrderBook:
    """Deterministic single-symbol L2 order book."""

    def __init__(self, symbol: str, depth: int = 5) -> None:
        if not symbol:
            raise ValueError("symbol must be non-empty")
        if depth < 1:
            raise ValueError(f"depth must be >= 1, got {depth}")
        self.symbol = symbol
        self.depth = depth
        self._bids: dict[Decimal, Decimal] = {}
        self._asks: dict[Decimal, Decimal] = {}
        self._synced = False
        self._bid_cache: tuple[PriceLevel, ...] | None = None
        self._ask_cache: tuple[PriceLevel, ...] | None = None
        self.last_sequence_id: int | None = None
        self.last_timestamp_ms: int | None = None
        self.update_count = 0

    # ------------------------------------------------------------------ state
    @property
    def is_synced(self) -> bool:
        """True once a full book has been applied and not invalidated since."""
        return self._synced

    @property
    def is_two_sided(self) -> bool:
        return self._synced and bool(self._bids) and bool(self._asks)

    def invalidate(self) -> None:
        """Discard book state (e.g. on disconnect). A new full update is required."""
        self._bids.clear()
        self._asks.clear()
        self._synced = False
        self._invalidate_cache()

    # ---------------------------------------------------------------- updates
    def apply_event(self, event: MarketEvent) -> None:
        """Replace the book with the full top-N levels carried by a book event."""
        if event.symbol != self.symbol:
            raise ValueError(f"Event symbol {event.symbol!r} != book symbol {self.symbol!r}")
        if event.event_type not in _BOOK_EVENTS:
            raise ValueError(f"OrderBook cannot apply event type {event.event_type.value}")
        self._bids = {lvl.price: lvl.quantity for lvl in event.bids if lvl.quantity > ZERO}
        self._asks = {lvl.price: lvl.quantity for lvl in event.asks if lvl.quantity > ZERO}
        self._invalidate_cache()
        if self._is_crossed():
            # Unreachable for validated MarketEvents, kept as a defensive invariant.
            self.invalidate()
            raise ValueError("Book event produced a crossed book")
        self._synced = True
        self.last_sequence_id = event.sequence_id
        self.last_timestamp_ms = event.event_timestamp_ms
        self.update_count += 1

    def apply_delta(
        self,
        side: Side,
        price: Decimal,
        quantity: Decimal,
        timestamp_ms: int,
        sequence_id: int | None = None,
    ) -> bool:
        """Apply one incremental level update. Returns False if the book was invalidated.

        ``quantity == 0`` deletes the level. Deltas are ignored (False) when the
        book is not synced, because a delta is meaningless without a base snapshot.
        """
        if not price.is_finite() or price <= ZERO:
            raise ValueError(f"Delta price must be finite and > 0, got {price}")
        if not quantity.is_finite() or quantity < ZERO:
            raise ValueError(f"Delta quantity must be finite and >= 0, got {quantity}")
        if not self._synced:
            return False
        levels = self._bids if side == Side.BUY else self._asks
        if quantity == ZERO:
            levels.pop(price, None)
        else:
            levels[price] = quantity
        self._invalidate_cache()
        if self._is_crossed():
            self.invalidate()
            return False
        self.last_timestamp_ms = timestamp_ms
        if sequence_id is not None:
            self.last_sequence_id = sequence_id
        self.update_count += 1
        return True

    # ---------------------------------------------------------------- queries
    def bids(self) -> tuple[PriceLevel, ...]:
        """Top-N bid levels, strictly descending by price."""
        if self._bid_cache is None:
            ordered = sorted(self._bids.items(), key=lambda kv: kv[0], reverse=True)
            self._bid_cache = tuple(
                PriceLevel(price=p, quantity=q) for p, q in ordered[: self.depth]
            )
        return self._bid_cache

    def asks(self) -> tuple[PriceLevel, ...]:
        """Top-N ask levels, strictly ascending by price."""
        if self._ask_cache is None:
            ordered = sorted(self._asks.items(), key=lambda kv: kv[0])
            self._ask_cache = tuple(
                PriceLevel(price=p, quantity=q) for p, q in ordered[: self.depth]
            )
        return self._ask_cache

    @property
    def best_bid(self) -> Decimal | None:
        levels = self.bids()
        return levels[0].price if levels else None

    @property
    def best_ask(self) -> Decimal | None:
        levels = self.asks()
        return levels[0].price if levels else None

    @property
    def best_bid_qty(self) -> Decimal:
        levels = self.bids()
        return levels[0].quantity if levels else ZERO

    @property
    def best_ask_qty(self) -> Decimal:
        levels = self.asks()
        return levels[0].quantity if levels else ZERO

    @property
    def mid_price(self) -> Decimal | None:
        if self.best_bid is None or self.best_ask is None:
            return None
        return (self.best_bid + self.best_ask) / TWO

    @property
    def spread(self) -> Decimal | None:
        if self.best_bid is None or self.best_ask is None:
            return None
        return self.best_ask - self.best_bid

    def snapshot(self) -> BookSnapshot:
        """Return a validated immutable snapshot (raises if the book is unsynced)."""
        if not self._synced:
            raise ValueError("Cannot snapshot an unsynced order book")
        return BookSnapshot(
            symbol=self.symbol,
            timestamp_ms=self.last_timestamp_ms or 0,
            sequence_id=self.last_sequence_id or 0,
            bids=self.bids(),
            asks=self.asks(),
        )

    # -------------------------------------------------------------- internals
    def _invalidate_cache(self) -> None:
        self._bid_cache = None
        self._ask_cache = None

    def _is_crossed(self) -> bool:
        if not self._bids or not self._asks:
            return False
        return max(self._bids) >= min(self._asks)
