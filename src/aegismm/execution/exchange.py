"""Modular exchange gateway abstraction and deterministic SimulatedExchange.

The ``ExchangeGateway`` interface decouples ``OrderManager``, ``RiskManager``,
and quoting strategies from the underlying execution venue so a future
tournament-specific adapter can be plugged in without modifying core logic.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from decimal import Decimal

from aegismm.config import ExchangeConfig
from aegismm.execution.matching_engine import MatchingEngine
from aegismm.models import (
    CancelRequest,
    ExecutionReport,
    MarketEvent,
    MarketEventType,
    Order,
    OrderRequest,
)


class ExchangeDisconnectedError(RuntimeError):
    """Raised when an operation requiring live connectivity is attempted offline."""


class ExchangeGateway(ABC):
    """Venue-agnostic execution interface."""

    @property
    @abstractmethod
    def is_connected(self) -> bool:
        """True when order entry and cancellation channels are operational."""

    @abstractmethod
    def submit_order(self, request: OrderRequest) -> list[ExecutionReport]:
        """Submit a new limit order and return initial execution report(s)."""

    @abstractmethod
    def cancel_order(self, request: CancelRequest) -> ExecutionReport:
        """Cancel an existing order by exchange ``order_id``."""

    @abstractmethod
    def cancel_all(self, symbol: str, timestamp_ms: int, reason: str = "") -> list[ExecutionReport]:
        """Cancel all active open orders for ``symbol``."""

    @abstractmethod
    def modify_order(
        self,
        order_id: str,
        new_price: Decimal,
        new_quantity: Decimal,
        timestamp_ms: int,
    ) -> list[ExecutionReport]:
        """Modify price and/or total quantity of an open order."""

    @abstractmethod
    def get_open_orders(self, symbol: str | None = None) -> list[Order]:
        """Return currently active open orders on the venue."""


class SimulatedExchange(ExchangeGateway):
    """Deterministic simulated exchange with connectivity and duplicate-event guards."""

    def __init__(self, config: ExchangeConfig | None = None) -> None:
        self.config = config or ExchangeConfig()
        self.engine = MatchingEngine(self.config)
        self._connected: bool = True
        self._seen_market_event_ids: set[str] = set()

    @property
    def is_connected(self) -> bool:
        return self._connected

    def set_connected(self, connected: bool) -> None:
        """Explicitly toggle simulated connectivity state."""
        self._connected = connected

    def submit_order(self, request: OrderRequest) -> list[ExecutionReport]:
        if not self._connected:
            return [self.engine.reject_request(request, reason="exchange_disconnected")]
        return self.engine.submit_order(request)

    def cancel_order(self, request: CancelRequest) -> ExecutionReport:
        if not self._connected:
            raise ExchangeDisconnectedError(
                f"Cannot cancel order {request.order_id} while exchange is disconnected"
            )
        if request.symbol != self.config.symbol:
            raise ValueError(f"Wrong symbol {request.symbol!r} != {self.config.symbol!r}")
        return self.engine.cancel_order(
            order_id=request.order_id,
            timestamp_ms=request.timestamp_ms,
            reason=request.reason,
        )

    def cancel_all(self, symbol: str, timestamp_ms: int, reason: str = "") -> list[ExecutionReport]:
        if not self._connected:
            raise ExchangeDisconnectedError("Cannot cancel_all while exchange is disconnected")
        if symbol != self.config.symbol:
            return []
        reports: list[ExecutionReport] = []
        for order in self.engine.open_orders():
            reports.append(
                self.engine.cancel_order(
                    order_id=order.order_id,
                    timestamp_ms=timestamp_ms,
                    reason=reason or "cancel_all",
                )
            )
        return reports

    def modify_order(
        self,
        order_id: str,
        new_price: Decimal,
        new_quantity: Decimal,
        timestamp_ms: int,
    ) -> list[ExecutionReport]:
        if not self._connected:
            raise ExchangeDisconnectedError("Cannot modify_order while exchange is disconnected")
        return self.engine.modify_order(
            order_id=order_id,
            new_price=new_price,
            new_quantity=new_quantity,
            timestamp_ms=timestamp_ms,
        )

    def get_open_orders(self, symbol: str | None = None) -> list[Order]:
        if symbol is not None and symbol != self.config.symbol:
            return []
        return self.engine.open_orders()

    def on_market_event(self, event: MarketEvent) -> list[ExecutionReport]:
        """Process a market event deterministically; deduplicates by ``event_id``."""
        if event.event_id in self._seen_market_event_ids:
            return []
        self._seen_market_event_ids.add(event.event_id)

        if event.event_type == MarketEventType.DISCONNECT:
            self._connected = False
            return []
        if event.event_type == MarketEventType.RECONNECT:
            self._connected = True
            return []
        if not self._connected:
            return []

        return self.engine.on_market_event(event)
