"""Configuration schemas for AegisMM validated via Pydantic v2."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from aegismm.models import ScenarioType

ZERO = Decimal("0")


class ExchangeConfig(BaseModel):
    """Exchange microstructure, tick/lot precision, and fee parameters."""

    model_config = ConfigDict(frozen=True)

    symbol: str = Field(default="YUBI-PERP", min_length=1)
    tick_size: Decimal = Field(default=Decimal("0.01"))
    lot_size: Decimal = Field(default=Decimal("1"))
    maker_fee_bps: Decimal = Field(default=Decimal("0.5"))
    taker_fee_bps: Decimal = Field(default=Decimal("2.0"))
    book_depth_levels: int = Field(default=5, ge=1, le=20)

    @field_validator("tick_size", "lot_size")
    @classmethod
    def _validate_positive_decimal(cls, value: Decimal) -> Decimal:
        if not value.is_finite() or value <= ZERO:
            raise ValueError(f"Exchange precision parameter must be > 0, got {value}")
        return value


class FeatureConfig(BaseModel):
    """Rolling windows and normalization parameters for microstructure features."""

    model_config = ConfigDict(frozen=True)

    momentum_window: int = Field(default=10, ge=2)
    volatility_window: int = Field(default=30, ge=2)
    trade_flow_window: int = Field(default=20, ge=1)
    ofi_window: int = Field(default=15, ge=1)
    default_volatility: float = Field(default=0.0005, gt=0.0)
    min_volatility: float = Field(default=1e-6, gt=0.0)

    @model_validator(mode="after")
    def _validate_vol_bounds(self) -> FeatureConfig:
        if self.min_volatility > self.default_volatility:
            raise ValueError("min_volatility cannot exceed default_volatility")
        return self


class FeedConfig(BaseModel):
    """Market-data ingestion gate parameters shared by every data source."""

    model_config = ConfigDict(frozen=True)

    # Event-id deduplication window (oldest ids are evicted first; the sequence
    # check still rejects evicted replays as OUT_OF_ORDER).
    dedup_capacity: int = Field(default=100_000, ge=16)
    # An accepted event older than this (received - event timestamp) is flagged stale.
    max_market_data_age_ms: int = Field(default=2_000, ge=1)
    # Events stamped further than this into the receiver's future are rejected.
    max_clock_skew_ms: int = Field(default=250, ge=0)
    # Book/trade prices deviating more than this fraction from the last accepted
    # mid are rejected as suspect (fat-finger / corrupt data guard).
    max_price_jump_pct: float = Field(default=0.20, gt=0.0, lt=1.0)
    # If True the gate starts in AWAITING_SNAPSHOT and needs a SNAPSHOT first.
    require_snapshot_on_start: bool = True
    # WebSocket ingest transport limits.
    ws_queue_maxsize: int = Field(default=10_000, ge=1)
    ws_max_message_bytes: int = Field(default=65_536, ge=256)
    ws_ack_timeout_s: float = Field(default=5.0, gt=0.0)


class StrategyConfig(BaseModel):
    """Parameters for Fair Value, Avellaneda–Stoikov, and Adaptive Quoting."""

    model_config = ConfigDict(frozen=True)

    # Avellaneda-Stoikov core parameters (consistent seconds & currency units)
    gamma: float = Field(default=0.02, ge=0.0)
    order_arrival_k: float = Field(default=35.0, gt=0.0)
    horizon_seconds: float = Field(default=15.0, gt=0.0)
    gamma_epsilon: float = Field(default=1e-9, gt=0.0)
    use_rolling_horizon: bool = True
    market_half_spread_floor_ratio: float = Field(default=0.5, ge=0.0, le=1.0)

    # Fair-value parameters
    microprice_weight: float = Field(default=0.65, ge=0.0, le=1.0)
    momentum_weight: float = Field(default=0.15, ge=0.0, le=1.0)
    momentum_scale: float = Field(default=100.0, gt=0.0)

    # Quote sizing & spread guardrails
    base_order_qty: Decimal = Field(default=Decimal("5"))
    min_half_spread_ticks: int = Field(default=1, ge=1)
    max_half_spread_ticks: int = Field(default=100, ge=1)
    reprice_threshold_ticks: int = Field(default=1, ge=0)

    # Fixed-spread baseline agent parameter (Agent A)
    fixed_half_spread_ticks: int = Field(default=3, ge=1)

    @field_validator("base_order_qty")
    @classmethod
    def _validate_base_qty(cls, value: Decimal) -> Decimal:
        if not value.is_finite() or value <= ZERO:
            raise ValueError("base_order_qty must be positive and finite")
        return value

    @model_validator(mode="after")
    def _validate_spread_bounds(self) -> StrategyConfig:
        if self.min_half_spread_ticks > self.max_half_spread_ticks:
            raise ValueError("min_half_spread_ticks cannot exceed max_half_spread_ticks")
        return self


class ToxicityConfig(BaseModel):
    """Rule-based and optional ML toxicity detection configuration."""

    model_config = ConfigDict(frozen=True)

    low_threshold: float = Field(default=0.35, gt=0.0, lt=1.0)
    high_threshold: float = Field(default=0.68, gt=0.0, le=1.0)

    medium_spread_multiplier: float = Field(default=1.75, ge=1.0)
    medium_size_multiplier: float = Field(default=0.5, gt=0.0, le=1.0)
    high_spread_multiplier: float = Field(default=3.0, ge=1.0)
    high_size_multiplier: float = Field(default=0.0, ge=0.0, le=1.0)
    high_toxicity_pause_ms: int = Field(default=1_500, ge=0)

    # Feature weights (non-negative; normalized internally)
    weight_obi: float = Field(default=0.20, ge=0.0)
    weight_tfi: float = Field(default=0.25, ge=0.0)
    weight_ofi: float = Field(default=0.20, ge=0.0)
    weight_microprice_dev: float = Field(default=0.10, ge=0.0)
    weight_momentum: float = Field(default=0.10, ge=0.0)
    weight_volatility: float = Field(default=0.05, ge=0.0)
    weight_markout: float = Field(default=0.10, ge=0.0)

    # Markout evaluation horizons (milliseconds)
    markout_horizons_ms: tuple[int, ...] = (500, 2_000, 5_000)
    markout_window: int = Field(default=20, ge=1)
    volatility_reference: float = Field(default=0.0015, gt=0.0)
    momentum_reference: float = Field(default=0.002, gt=0.0)
    markout_reference_bps: float = Field(default=5.0, gt=0.0)

    @model_validator(mode="after")
    def _validate_toxicity_config(self) -> ToxicityConfig:
        if self.low_threshold >= self.high_threshold:
            raise ValueError("low_threshold must be strictly less than high_threshold")
        total_weight = (
            self.weight_obi
            + self.weight_tfi
            + self.weight_ofi
            + self.weight_microprice_dev
            + self.weight_momentum
            + self.weight_volatility
            + self.weight_markout
        )
        if total_weight <= 0.0:
            raise ValueError("At least one toxicity feature weight must be > 0")
        if not self.markout_horizons_ms or any(h <= 0 for h in self.markout_horizons_ms):
            raise ValueError("All markout_horizons_ms entries must be positive integers")
        return self


class RiskConfig(BaseModel):
    """Independent pre-trade and portfolio risk limits."""

    model_config = ConfigDict(frozen=True)

    max_long_inventory: Decimal = Field(default=Decimal("50"))
    max_short_inventory: Decimal = Field(default=Decimal("50"))
    max_order_qty: Decimal = Field(default=Decimal("10"))
    max_outstanding_order_qty: Decimal = Field(default=Decimal("40"))
    max_notional_exposure: Decimal = Field(default=Decimal("10000"))
    max_daily_loss: Decimal = Field(default=Decimal("500"))
    max_open_orders: int = Field(default=6, ge=1)
    max_market_data_age_ms: int = Field(default=2_000, ge=1)
    taper_start_utilization: float = Field(default=0.5, ge=0.0, lt=1.0)
    min_taper_scale: float = Field(default=0.2, gt=0.0, le=1.0)

    @field_validator(
        "max_long_inventory",
        "max_short_inventory",
        "max_order_qty",
        "max_outstanding_order_qty",
        "max_notional_exposure",
        "max_daily_loss",
    )
    @classmethod
    def _validate_positive_limits(cls, value: Decimal) -> Decimal:
        if not value.is_finite() or value <= ZERO:
            raise ValueError(f"Risk limit must be finite and > 0, got {value}")
        return value

    @model_validator(mode="after")
    def _validate_cross_limits(self) -> RiskConfig:
        if self.max_order_qty > self.max_long_inventory:
            raise ValueError("max_order_qty cannot exceed max_long_inventory")
        if self.max_order_qty > self.max_short_inventory:
            raise ValueError("max_order_qty cannot exceed max_short_inventory")
        return self


class SimulatorConfig(BaseModel):
    """Stochastic market simulator parameters supporting all 10 adversarial regimes."""

    model_config = ConfigDict(frozen=True)

    symbol: str = Field(default="YUBI-PERP", min_length=1)
    scenario: ScenarioType = ScenarioType.NORMAL
    seed: int = Field(default=42, ge=0)
    num_steps: int = Field(default=500, ge=10)
    step_ms: int = Field(default=200, ge=1)
    start_timestamp_ms: int = Field(default=1_700_000_000_000, ge=0)
    initial_mid_price: Decimal = Field(default=Decimal("100.00"))
    tick_size: Decimal = Field(default=Decimal("0.01"))
    lot_size: Decimal = Field(default=Decimal("1"))
    book_depth_levels: int = Field(default=5, ge=1, le=20)

    # Base stochastic dynamics (per-step or per-sqrt-second parameters)
    base_volatility_per_sqrt_s: float = Field(default=0.0008, gt=0.0)
    base_drift_per_s: float = Field(default=0.0)
    base_half_spread_ticks: int = Field(default=2, ge=1)
    base_level_qty: float = Field(default=25.0, gt=0.0)
    trade_probability: float = Field(default=0.55, ge=0.0, le=1.0)

    # Regime-specific shock & microstructure controls
    trend_drift_per_s: float = Field(default=0.0012, gt=0.0)
    high_vol_multiplier: float = Field(default=3.5, gt=1.0)
    shock_step_fraction: float = Field(default=0.45, gt=0.05, lt=0.95)
    shock_magnitude_pct: float = Field(default=0.06, gt=0.005, lt=0.5)
    shock_duration_steps: int = Field(default=12, ge=1)
    thin_liquidity_qty_scale: float = Field(default=0.18, gt=0.0, lt=1.0)
    thin_liquidity_spread_multiplier: int = Field(default=4, ge=2)
    toxic_burst_probability: float = Field(default=0.18, gt=0.0, le=1.0)
    toxic_burst_length: int = Field(default=8, ge=2)
    toxic_jump_bps_per_step: float = Field(default=10.0, gt=0.0)
    delay_stale_probability: float = Field(default=0.25, gt=0.0, le=1.0)
    delay_max_stale_ms: int = Field(default=5_000, ge=500)
    delay_duplicate_probability: float = Field(default=0.08, ge=0.0, le=0.5)
    delay_out_of_order_probability: float = Field(default=0.12, ge=0.0, le=0.5)
    disconnect_start_fraction: float = Field(default=0.40, gt=0.05, lt=0.85)
    disconnect_duration_steps: int = Field(default=20, ge=2)

    @field_validator("initial_mid_price", "tick_size", "lot_size")
    @classmethod
    def _validate_positive_decimal(cls, value: Decimal) -> Decimal:
        if not value.is_finite() or value <= ZERO:
            raise ValueError(f"Simulator price/size parameter must be > 0, got {value}")
        return value


class AegisMMConfig(BaseModel):
    """Top-level configuration container for the full AegisMM system."""

    model_config = ConfigDict(frozen=True)

    exchange: ExchangeConfig = Field(default_factory=ExchangeConfig)
    features: FeatureConfig = Field(default_factory=FeatureConfig)
    feed: FeedConfig = Field(default_factory=FeedConfig)
    strategy: StrategyConfig = Field(default_factory=StrategyConfig)
    risk: RiskConfig = Field(default_factory=RiskConfig)
    toxicity: ToxicityConfig = Field(default_factory=ToxicityConfig)
    simulator: SimulatorConfig = Field(default_factory=SimulatorConfig)

    @classmethod
    def from_json_file(cls, path: Path | str) -> AegisMMConfig:
        """Load and validate an AegisMMConfig from a JSON file."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(raw)

    def to_json_file(self, path: Path | str) -> None:
        """Serialize configuration to deterministic pretty-printed JSON."""
        Path(path).write_text(self.model_dump_json(indent=2), encoding="utf-8")
