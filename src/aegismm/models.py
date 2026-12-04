"""Core domain models and tick-safe numerical helpers for AegisMM."""

from __future__ import annotations

from decimal import ROUND_DOWN, ROUND_HALF_UP, Decimal
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ZERO = Decimal("0")


def quantize_to_tick(
    price: Decimal,
    tick_size: Decimal,
    rounding: str = ROUND_HALF_UP,
) -> Decimal:
    """Snap a Decimal price to the nearest valid exchange tick multiple."""
    if not price.is_finite():
        raise ValueError(f"Price must be finite, got {price!r}")
    if not tick_size.is_finite() or tick_size <= ZERO:
        raise ValueError(f"tick_size must be positive and finite, got {tick_size!r}")
    ticks = (price / tick_size).to_integral_value(rounding=rounding)
    return (ticks * tick_size).quantize(tick_size)


def quantize_to_lot(
    quantity: Decimal,
    lot_size: Decimal,
    rounding: str = ROUND_DOWN,
) -> Decimal:
    """Snap a Decimal quantity to a valid exchange lot-size multiple (defaults to floor)."""
    if not quantity.is_finite() or quantity < ZERO:
        raise ValueError(f"Quantity must be finite and non-negative, got {quantity!r}")
    if not lot_size.is_finite() or lot_size <= ZERO:
        raise ValueError(f"lot_size must be positive and finite, got {lot_size!r}")
    lots = (quantity / lot_size).to_integral_value(rounding=rounding)
    return (lots * lot_size).quantize(lot_size)


def price_to_ticks(price: Decimal, tick_size: Decimal) -> int:
    """Convert an exact tick-aligned price into integer tick units."""
    if not tick_size.is_finite() or tick_size <= ZERO:
        raise ValueError(f"tick_size must be positive and finite, got {tick_size!r}")
    return int((price / tick_size).to_integral_value(rounding=ROUND_HALF_UP))


def ticks_to_price(ticks: int, tick_size: Decimal) -> Decimal:
    """Convert integer tick units into a Decimal price aligned to tick_size."""
    if not tick_size.is_finite() or tick_size <= ZERO:
        raise ValueError(f"tick_size must be positive and finite, got {tick_size!r}")
    return (Decimal(ticks) * tick_size).quantize(tick_size)


class Side(str, Enum):
    """Order or aggressive trade direction."""

    BUY = "BUY"
    SELL = "SELL"


class OrderType(str, Enum):
    """Supported order types in the simulated exchange."""

    LIMIT = "LIMIT"


class OrderStatus(str, Enum):
    """Lifecycle states of an exchange order."""

    NEW = "NEW"
    OPEN = "OPEN"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    PENDING_CANCEL = "PENDING_CANCEL"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"


class MarketEventType(str, Enum):
    """Event categories emitted by the market simulator or external feed."""

    BOOK_UPDATE = "BOOK_UPDATE"
    TRADE = "TRADE"
    SNAPSHOT = "SNAPSHOT"
    HEARTBEAT = "HEARTBEAT"
    DISCONNECT = "DISCONNECT"
    RECONNECT = "RECONNECT"


class ToxicityLevel(str, Enum):
    """Discrete toxicity regime controlling spread, size, and quoting pause."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class ScenarioType(str, Enum):
    """Adversarial and baseline market regimes supported by the simulator."""

    NORMAL = "normal"
    BULLISH = "bullish"
    BEARISH = "bearish"
    HIGH_VOLATILITY = "high_volatility"
    TOXIC_ORDER_FLOW = "toxic_order_flow"
    SUDDEN_CRASH = "sudden_crash"
    SUDDEN_SPIKE = "sudden_spike"
    THIN_LIQUIDITY = "thin_liquidity"
    DELAYED_MARKET_DATA = "delayed_market_data"
    EXCHANGE_INTERRUPTION = "exchange_interruption"


class RiskDecisionType(str, Enum):
    """Outcome emitted by the independent risk manager."""

    ALLOW = "ALLOW"
    REDUCE = "REDUCE"
    BLOCK = "BLOCK"
    CANCEL_ALL = "CANCEL_ALL"
    EMERGENCY_STOP = "EMERGENCY_STOP"


class PriceLevel(BaseModel):
    """Single aggregated price level on one side of an order book."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    price: Decimal
    quantity: Decimal

    @field_validator("price")
    @classmethod
    def _validate_price(cls, value: Decimal) -> Decimal:
        if not value.is_finite() or value <= ZERO:
            raise ValueError(f"PriceLevel.price must be finite and > 0, got {value}")
        return value

    @field_validator("quantity")
    @classmethod
    def _validate_quantity(cls, value: Decimal) -> Decimal:
        if not value.is_finite() or value < ZERO:
            raise ValueError(f"PriceLevel.quantity must be finite and >= 0, got {value}")
        return value


class TradeTick(BaseModel):
    """Publicly observed trade print with aggressor direction."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    price: Decimal
    quantity: Decimal
    aggressor_side: Side

    @field_validator("price", "quantity")
    @classmethod
    def _validate_positive(cls, value: Decimal) -> Decimal:
        if not value.is_finite() or value <= ZERO:
            raise ValueError(f"TradeTick numeric fields must be finite and > 0, got {value}")
        return value


class BookSnapshot(BaseModel):
    """Validated L2 order-book snapshot at a specific timestamp."""

    model_config = ConfigDict(frozen=True)

    symbol: str = Field(min_length=1)
    timestamp_ms: int = Field(ge=0)
    sequence_id: int = Field(ge=0)
    bids: tuple[PriceLevel, ...] = ()
    asks: tuple[PriceLevel, ...] = ()

    @model_validator(mode="after")
    def _validate_book_integrity(self) -> BookSnapshot:
        for i in range(1, len(self.bids)):
            if self.bids[i].price >= self.bids[i - 1].price:
                raise ValueError("Bids must be strictly descending by price")
        for i in range(1, len(self.asks)):
            if self.asks[i].price <= self.asks[i - 1].price:
                raise ValueError("Asks must be strictly ascending by price")
        if self.bids and self.asks and self.bids[0].price >= self.asks[0].price:
            raise ValueError(
                f"Crossed or locked book: best_bid={self.bids[0].price} >= "
                f"best_ask={self.asks[0].price}"
            )
        return self

    @property
    def best_bid(self) -> Decimal | None:
        return self.bids[0].price if self.bids else None

    @property
    def best_ask(self) -> Decimal | None:
        return self.asks[0].price if self.asks else None

    @property
    def best_bid_qty(self) -> Decimal:
        return self.bids[0].quantity if self.bids else ZERO

    @property
    def best_ask_qty(self) -> Decimal:
        return self.asks[0].quantity if self.asks else ZERO

    @property
    def mid_price(self) -> Decimal | None:
        if self.best_bid is None or self.best_ask is None:
            return None
        return (self.best_bid + self.best_ask) / Decimal("2")

    @property
    def spread(self) -> Decimal | None:
        if self.best_bid is None or self.best_ask is None:
            return None
        return self.best_ask - self.best_bid


class MarketEvent(BaseModel):
    """Normalized market event delivered to the feed and strategy pipeline.

    Only information available at or before ``event_timestamp_ms`` is carried here;
    no future price or latent regime target is exposed. ``regime`` is a simulator
    label for analytics only and must never be used as a strategy input.

    Unknown fields are rejected (``extra="forbid"``) so that a misspelled wire
    field can never be silently ignored.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    event_id: str = Field(min_length=1)
    sequence_id: int = Field(ge=0)
    symbol: str = Field(min_length=1)
    event_type: MarketEventType
    event_timestamp_ms: int = Field(ge=0)
    received_timestamp_ms: int = Field(ge=0)
    bids: tuple[PriceLevel, ...] = ()
    asks: tuple[PriceLevel, ...] = ()
    trade: TradeTick | None = None
    last_trade_price: Decimal | None = None
    regime: ScenarioType | None = None

    @field_validator("last_trade_price")
    @classmethod
    def _validate_last_trade_price(cls, value: Decimal | None) -> Decimal | None:
        if value is not None and (not value.is_finite() or value <= ZERO):
            raise ValueError(f"last_trade_price must be finite and > 0, got {value}")
        return value

    @model_validator(mode="after")
    def _validate_event_consistency(self) -> MarketEvent:
        if self.event_type == MarketEventType.TRADE and self.trade is None:
            raise ValueError("TRADE event must include a TradeTick payload")
        if self.bids and self.asks and self.bids[0].price >= self.asks[0].price:
            raise ValueError(
                f"MarketEvent has crossed/locked top-of-book: "
                f"bid={self.bids[0].price}, ask={self.asks[0].price}"
            )
        return self

    @property
    def best_bid(self) -> Decimal | None:
        return self.bids[0].price if self.bids else None

    @property
    def best_ask(self) -> Decimal | None:
        return self.asks[0].price if self.asks else None

    @property
    def best_bid_qty(self) -> Decimal:
        return self.bids[0].quantity if self.bids else ZERO

    @property
    def best_ask_qty(self) -> Decimal:
        return self.asks[0].quantity if self.asks else ZERO

    @property
    def data_age_ms(self) -> int:
        """Observed transport delay (non-negative if clocks are aligned)."""
        return max(0, self.received_timestamp_ms - self.event_timestamp_ms)


class MarketFeatures(BaseModel):
    """Causal market microstructure features computed strictly from past/current data."""

    model_config = ConfigDict(frozen=True)

    timestamp_ms: int = Field(ge=0)
    symbol: str = Field(min_length=1)
    best_bid: Decimal
    best_ask: Decimal
    best_bid_qty: Decimal
    best_ask_qty: Decimal
    mid_price: float = Field(gt=0.0)
    spread: float = Field(gt=0.0)
    spread_bps: float = Field(ge=0.0)
    order_book_imbalance: float = Field(ge=-1.0, le=1.0)
    microprice: float = Field(gt=0.0)
    # (microprice - mid) / mid, in basis points
    microprice_deviation: float
    # ln(mid_t / mid_{t-window})
    momentum: float
    # log-return volatility per sqrt(second)
    realized_volatility: float = Field(ge=0.0)
    # volatility in price units per sqrt(second) (= realized_volatility * mid)
    price_volatility: float = Field(ge=0.0)
    trade_flow_imbalance: float = Field(ge=-1.0, le=1.0)
    order_flow_imbalance: float
    normalized_ofi: float = Field(ge=-1.0, le=1.0)
    data_age_ms: int = Field(ge=0)
    is_valid: bool = True


class FairValueEstimate(BaseModel):
    """Output of the fair-value estimation module."""

    model_config = ConfigDict(frozen=True)

    timestamp_ms: int = Field(ge=0)
    mid_price: float = Field(gt=0.0)
    microprice: float = Field(gt=0.0)
    momentum_adjustment: float
    fair_price: float = Field(gt=0.0)


class SideToxicity(BaseModel):
    """Side-specific adverse-selection toxicity assessment."""

    model_config = ConfigDict(frozen=True)

    score: float = Field(ge=0.0, le=1.0)
    level: ToxicityLevel
    spread_multiplier: float = Field(ge=1.0)
    size_multiplier: float = Field(ge=0.0, le=1.0)
    pause_quoting: bool = False


class ToxicitySignal(BaseModel):
    """Combined and side-specific toxicity evaluation."""

    model_config = ConfigDict(frozen=True)

    timestamp_ms: int = Field(ge=0)
    overall_score: float = Field(ge=0.0, le=1.0)
    overall_level: ToxicityLevel
    bid_toxicity: SideToxicity
    ask_toxicity: SideToxicity
    components: dict[str, float] = Field(default_factory=dict)


class QuoteIntent(BaseModel):
    """Desired bid/ask quotes proposed by the strategy prior to risk gating."""

    model_config = ConfigDict(frozen=True)

    timestamp_ms: int = Field(ge=0)
    symbol: str = Field(min_length=1)
    fair_price: Decimal
    reservation_price: Decimal
    half_spread: Decimal
    bid_price: Decimal | None = None
    bid_quantity: Decimal = ZERO
    ask_price: Decimal | None = None
    ask_quantity: Decimal = ZERO
    cancel_bid: bool = False
    cancel_ask: bool = False
    reason: str = ""

    @model_validator(mode="after")
    def _validate_quote_prices(self) -> QuoteIntent:
        if (
            self.bid_price is not None
            and self.ask_price is not None
            and self.bid_price >= self.ask_price
        ):
            raise ValueError(
                f"QuoteIntent requires bid_price < ask_price, "
                f"got bid={self.bid_price}, ask={self.ask_price}"
            )
        if self.bid_quantity < ZERO or self.ask_quantity < ZERO:
            raise ValueError("QuoteIntent quantities must be non-negative")
        return self


class OrderRequest(BaseModel):
    """Request to submit a new limit order to the exchange."""

    model_config = ConfigDict(frozen=True)

    client_order_id: str = Field(min_length=1)
    symbol: str = Field(min_length=1)
    side: Side
    price: Decimal
    quantity: Decimal
    order_type: OrderType = OrderType.LIMIT
    timestamp_ms: int = Field(ge=0)

    @field_validator("price", "quantity")
    @classmethod
    def _validate_positive_decimal(cls, value: Decimal) -> Decimal:
        if not value.is_finite() or value <= ZERO:
            raise ValueError(f"OrderRequest price and quantity must be > 0, got {value}")
        return value


class CancelRequest(BaseModel):
    """Request to cancel an existing open order."""

    model_config = ConfigDict(frozen=True)

    order_id: str = Field(min_length=1)
    symbol: str = Field(min_length=1)
    timestamp_ms: int = Field(ge=0)
    reason: str = ""


class Order(BaseModel):
    """Canonical representation of an order tracked by the exchange and order manager."""

    order_id: str = Field(min_length=1)
    client_order_id: str = Field(min_length=1)
    symbol: str = Field(min_length=1)
    side: Side
    price: Decimal
    quantity: Decimal
    filled_quantity: Decimal = ZERO
    status: OrderStatus = OrderStatus.NEW
    order_type: OrderType = OrderType.LIMIT
    created_timestamp_ms: int = Field(ge=0)
    updated_timestamp_ms: int = Field(ge=0)
    reject_reason: str | None = None

    @property
    def remaining_quantity(self) -> Decimal:
        return max(ZERO, self.quantity - self.filled_quantity)

    @property
    def is_active(self) -> bool:
        return self.status in {
            OrderStatus.NEW,
            OrderStatus.OPEN,
            OrderStatus.PARTIALLY_FILLED,
            OrderStatus.PENDING_CANCEL,
        }


class FillEvent(BaseModel):
    """Single deterministic execution fill event with a unique execution_id."""

    model_config = ConfigDict(frozen=True)

    execution_id: str = Field(min_length=1)
    order_id: str = Field(min_length=1)
    client_order_id: str = Field(min_length=1)
    symbol: str = Field(min_length=1)
    side: Side
    fill_price: Decimal
    fill_quantity: Decimal
    fee: Decimal = ZERO
    is_maker: bool = True
    timestamp_ms: int = Field(ge=0)
    mid_price_at_fill: Decimal | None = None

    @field_validator("fill_price", "fill_quantity")
    @classmethod
    def _validate_positive(cls, value: Decimal) -> Decimal:
        if not value.is_finite() or value <= ZERO:
            raise ValueError(f"FillEvent price/quantity must be > 0, got {value}")
        return value


class ExecutionReport(BaseModel):
    """Exchange acknowledgement or status transition notification for an order."""

    model_config = ConfigDict(frozen=True)

    report_id: str = Field(min_length=1)
    order_id: str = Field(min_length=1)
    client_order_id: str = Field(min_length=1)
    symbol: str = Field(min_length=1)
    side: Side
    status: OrderStatus
    price: Decimal
    quantity: Decimal
    filled_quantity: Decimal
    remaining_quantity: Decimal
    timestamp_ms: int = Field(ge=0)
    fill: FillEvent | None = None
    reason: str | None = None


class InventoryState(BaseModel):
    """Current position, cash, and outstanding exposure state."""

    model_config = ConfigDict(frozen=True)

    symbol: str = Field(min_length=1)
    inventory: Decimal = ZERO
    cash: Decimal = ZERO
    avg_entry_price: Decimal = ZERO
    realized_pnl: Decimal = ZERO
    total_fees: Decimal = ZERO
    outstanding_buy_qty: Decimal = ZERO
    outstanding_sell_qty: Decimal = ZERO
    open_order_count: int = 0
    processed_execution_count: int = 0

    @property
    def max_long_exposure(self) -> Decimal:
        return self.inventory + self.outstanding_buy_qty

    @property
    def max_short_exposure(self) -> Decimal:
        return self.inventory - self.outstanding_sell_qty


class RiskCheckResult(BaseModel):
    """Result of an independent pre-trade or portfolio risk check."""

    model_config = ConfigDict(frozen=True)

    decision: RiskDecisionType
    approved_quantity: Decimal = ZERO
    reasons: tuple[str, ...] = ()
    cancel_vulnerable_orders: bool = False
    trigger_emergency_stop: bool = False


class RiskAuditEvent(BaseModel):
    """Immutable audit record for every risk-manager decision."""

    model_config = ConfigDict(frozen=True)

    timestamp_ms: int = Field(ge=0)
    action: str
    decision: RiskDecisionType
    side: Side | None = None
    requested_qty: Decimal | None = None
    approved_qty: Decimal | None = None
    inventory: Decimal = ZERO
    outstanding_buy_qty: Decimal = ZERO
    outstanding_sell_qty: Decimal = ZERO
    reasons: tuple[str, ...] = ()


class PnLSnapshot(BaseModel):
    """Point-in-time mark-to-market P&L snapshot."""

    model_config = ConfigDict(frozen=True)

    timestamp_ms: int = Field(ge=0)
    mid_price: Decimal
    inventory: Decimal
    cash: Decimal
    realized_pnl: Decimal
    unrealized_pnl: Decimal
    total_fees: Decimal
    net_pnl: Decimal
    drawdown: Decimal = ZERO


class MarkoutObservation(BaseModel):
    """Post-execution adverse-selection markout at a configured horizon."""

    model_config = ConfigDict(frozen=True)

    execution_id: str
    side: Side
    fill_price: float
    fill_quantity: float
    fill_timestamp_ms: int
    horizon_ms: int
    future_mid_price: float
    markout_per_unit: float
    markout_total: float
