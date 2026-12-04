"""Independent pre-trade and portfolio RiskManager.

Architectural separation
------------------------
``RiskManager`` has **zero imports** from ``aegismm.strategy``. It acts as an
independent gatekeeper capable of reducing or vetoing any proposed order or
``QuoteIntent``, triggering emergency stops, cancelling vulnerable resting
orders on breaches, and recording an immutable audit trail.

Enforced pre-trade invariants
-----------------------------
For any approved ``BUY`` quantity ``q_b >= 0`` and ``SELL`` quantity ``q_s >= 0``:

1. ``inventory + outstanding_buy_qty + q_b <= max_long_inventory``
2. ``inventory - outstanding_sell_qty - q_s >= -max_short_inventory``
3. ``q_b <= max_order_qty`` and ``q_s <= max_order_qty``
4. ``outstanding_buy_qty + outstanding_sell_qty + q_side <= max_outstanding_order_qty``
5. Worst-case side notional ``<= max_notional_exposure`` (unless strictly risk-reducing)
6. ``open_order_count < max_open_orders``
7. ``data_age_ms <= max_market_data_age_ms`` and ``is_data_valid is True``
8. ``net_pnl > -max_daily_loss`` and ``not emergency_stopped``
"""

from __future__ import annotations

from collections import deque
from decimal import ROUND_DOWN, Decimal

from aegismm.config import ExchangeConfig, RiskConfig
from aegismm.models import (
    InventoryState,
    QuoteIntent,
    RiskAuditEvent,
    RiskCheckResult,
    RiskDecisionType,
    Side,
    quantize_to_lot,
)

ZERO = Decimal("0")


class RiskManager:
    """Independent pre-trade and portfolio risk gatekeeper with full audit trail."""

    def __init__(
        self,
        risk_config: RiskConfig | None = None,
        exchange_config: ExchangeConfig | None = None,
        max_audit_entries: int = 10_000,
    ) -> None:
        self.config = risk_config or RiskConfig()
        self.exchange_config = exchange_config or ExchangeConfig()
        self._emergency_stopped: bool = False
        self._emergency_reason: str = ""
        self._audit_log: deque[RiskAuditEvent] = deque(maxlen=max_audit_entries)

    @property
    def is_emergency_stopped(self) -> bool:
        return self._emergency_stopped

    @property
    def emergency_reason(self) -> str:
        return self._emergency_reason

    @property
    def audit_log(self) -> list[RiskAuditEvent]:
        return list(self._audit_log)

    def trigger_emergency_stop(
        self,
        reason: str,
        timestamp_ms: int,
        state: InventoryState | None = None,
    ) -> None:
        """Engage emergency stop; all subsequent orders are vetoed until reset."""
        self._emergency_stopped = True
        self._emergency_reason = reason
        inv_state = state or InventoryState(symbol=self.exchange_config.symbol)
        self._record_audit(
            timestamp_ms=timestamp_ms,
            action="trigger_emergency_stop",
            decision=RiskDecisionType.EMERGENCY_STOP,
            state=inv_state,
            reasons=(reason,),
        )

    def reset_emergency_stop(self, timestamp_ms: int) -> None:
        """Explicitly clear an emergency stop after operator/recovery verification."""
        self._emergency_stopped = False
        self._emergency_reason = ""
        self._record_audit(
            timestamp_ms=timestamp_ms,
            action="reset_emergency_stop",
            decision=RiskDecisionType.ALLOW,
            state=InventoryState(symbol=self.exchange_config.symbol),
            reasons=("manual_reset",),
        )

    def check_portfolio_health(
        self,
        state: InventoryState,
        net_pnl: Decimal,
        mid_price: Decimal,
        timestamp_ms: int,
        data_age_ms: int = 0,
        is_data_valid: bool = True,
    ) -> RiskCheckResult:
        """Evaluate portfolio-level kill-switches (daily loss, stale feed, inventory breach)."""
        cfg = self.config
        if self._emergency_stopped:
            res = RiskCheckResult(
                decision=RiskDecisionType.EMERGENCY_STOP,
                approved_quantity=ZERO,
                reasons=(f"emergency_stop_active:{self._emergency_reason}",),
                cancel_vulnerable_orders=True,
                trigger_emergency_stop=True,
            )
            self._record_audit(timestamp_ms, "portfolio_check", res.decision, state, res.reasons)
            return res

        if net_pnl <= -cfg.max_daily_loss:
            reason = f"max_daily_loss_breached:net_pnl={net_pnl}<=-{cfg.max_daily_loss}"
            self.trigger_emergency_stop(reason=reason, timestamp_ms=timestamp_ms, state=state)
            return RiskCheckResult(
                decision=RiskDecisionType.EMERGENCY_STOP,
                approved_quantity=ZERO,
                reasons=(reason,),
                cancel_vulnerable_orders=True,
                trigger_emergency_stop=True,
            )

        if not is_data_valid or data_age_ms > cfg.max_market_data_age_ms:
            res = RiskCheckResult(
                decision=RiskDecisionType.CANCEL_ALL,
                approved_quantity=ZERO,
                reasons=(f"stale_or_invalid_market_data:age_ms={data_age_ms}",),
                cancel_vulnerable_orders=True,
                trigger_emergency_stop=False,
            )
            self._record_audit(timestamp_ms, "portfolio_check", res.decision, state, res.reasons)
            return res

        breaches: list[str] = []
        if state.inventory > cfg.max_long_inventory:
            breaches.append(f"long_inventory_breach:{state.inventory}>{cfg.max_long_inventory}")
        if state.inventory < -cfg.max_short_inventory:
            breaches.append(f"short_inventory_breach:{state.inventory}<-{cfg.max_short_inventory}")
        if abs(state.inventory) * mid_price > cfg.max_notional_exposure:
            breaches.append("notional_exposure_breach")

        if breaches:
            res = RiskCheckResult(
                decision=RiskDecisionType.CANCEL_ALL,
                approved_quantity=ZERO,
                reasons=tuple(breaches),
                cancel_vulnerable_orders=True,
                trigger_emergency_stop=False,
            )
            self._record_audit(timestamp_ms, "portfolio_check", res.decision, state, res.reasons)
            return res

        return RiskCheckResult(decision=RiskDecisionType.ALLOW, approved_quantity=ZERO)

    def _taper_factor(self, side: Side, state: InventoryState) -> float:
        """Compute size scaling factor in ``[min_taper_scale, 1.0]`` as exposure grows."""
        cfg = self.config
        if side == Side.BUY:
            if state.inventory <= ZERO:
                return 1.0  # Buying reduces short inventory or starts from flat
            utilization = float(state.max_long_exposure / cfg.max_long_inventory)
        else:
            if state.inventory >= ZERO:
                return 1.0  # Selling reduces long inventory or starts from flat
            utilization = float(abs(state.max_short_exposure) / cfg.max_short_inventory)

        if utilization <= cfg.taper_start_utilization:
            return 1.0
        if utilization >= 1.0:
            return cfg.min_taper_scale

        span = 1.0 - cfg.taper_start_utilization
        progress = (utilization - cfg.taper_start_utilization) / span
        return max(cfg.min_taper_scale, 1.0 - progress * (1.0 - cfg.min_taper_scale))

    def evaluate_order(
        self,
        side: Side,
        price: Decimal,
        quantity: Decimal,
        state: InventoryState,
        timestamp_ms: int,
        net_pnl: Decimal = ZERO,
        data_age_ms: int = 0,
        is_data_valid: bool = True,
    ) -> RiskCheckResult:
        """Independently validate, taper, clamp, or veto a single proposed order."""
        cfg = self.config
        lot = self.exchange_config.lot_size

        if price <= ZERO or not price.is_finite() or quantity <= ZERO or not quantity.is_finite():
            res = RiskCheckResult(
                decision=RiskDecisionType.BLOCK,
                approved_quantity=ZERO,
                reasons=("invalid_order_price_or_quantity",),
            )
            self._record_audit(
                timestamp_ms,
                "evaluate_order",
                res.decision,
                state,
                res.reasons,
                side,
                quantity,
                ZERO,
            )
            return res

        if self._emergency_stopped:
            res = RiskCheckResult(
                decision=RiskDecisionType.EMERGENCY_STOP,
                approved_quantity=ZERO,
                reasons=(f"emergency_stop_active:{self._emergency_reason}",),
                cancel_vulnerable_orders=True,
                trigger_emergency_stop=True,
            )
            self._record_audit(
                timestamp_ms,
                "evaluate_order",
                res.decision,
                state,
                res.reasons,
                side,
                quantity,
                ZERO,
            )
            return res

        if net_pnl <= -cfg.max_daily_loss:
            reason = f"max_daily_loss_breached:net_pnl={net_pnl}<=-{cfg.max_daily_loss}"
            self.trigger_emergency_stop(reason=reason, timestamp_ms=timestamp_ms, state=state)
            return RiskCheckResult(
                decision=RiskDecisionType.EMERGENCY_STOP,
                approved_quantity=ZERO,
                reasons=(reason,),
                cancel_vulnerable_orders=True,
                trigger_emergency_stop=True,
            )

        if not is_data_valid or data_age_ms > cfg.max_market_data_age_ms:
            res = RiskCheckResult(
                decision=RiskDecisionType.BLOCK,
                approved_quantity=ZERO,
                reasons=(f"stale_or_invalid_market_data:age_ms={data_age_ms}",),
                cancel_vulnerable_orders=True,
            )
            self._record_audit(
                timestamp_ms,
                "evaluate_order",
                res.decision,
                state,
                res.reasons,
                side,
                quantity,
                ZERO,
            )
            return res

        if state.open_order_count >= cfg.max_open_orders:
            res = RiskCheckResult(
                decision=RiskDecisionType.BLOCK,
                approved_quantity=ZERO,
                reasons=(f"max_open_orders_reached:{state.open_order_count}",),
            )
            self._record_audit(
                timestamp_ms,
                "evaluate_order",
                res.decision,
                state,
                res.reasons,
                side,
                quantity,
                ZERO,
            )
            return res

        reasons: list[str] = []
        desired = quantity

        # 1. Per-order cap
        if desired > cfg.max_order_qty:
            desired = cfg.max_order_qty
            reasons.append("capped_to_max_order_qty")

        # 2. Inventory utilization size tapering
        taper = self._taper_factor(side, state)
        if taper < 1.0:
            tapered = (desired * Decimal(f"{taper:.6f}")).quantize(lot, rounding=ROUND_DOWN)
            if tapered < desired:
                desired = max(lot, tapered)
                reasons.append(f"inventory_taper:{taper:.2f}")

        # 3. Worst-case directional inventory + outstanding exposure cap
        if side == Side.BUY:
            headroom_pos = cfg.max_long_inventory - (state.inventory + state.outstanding_buy_qty)
        else:
            headroom_pos = cfg.max_short_inventory + (state.inventory - state.outstanding_sell_qty)

        if headroom_pos <= ZERO:
            res = RiskCheckResult(
                decision=RiskDecisionType.BLOCK,
                approved_quantity=ZERO,
                reasons=(f"exposure_limit_reached:{side.value}",),
                cancel_vulnerable_orders=True,
            )
            self._record_audit(
                timestamp_ms,
                "evaluate_order",
                res.decision,
                state,
                res.reasons,
                side,
                quantity,
                ZERO,
            )
            return res

        if desired > headroom_pos:
            desired = headroom_pos
            reasons.append("clamped_to_inventory_exposure_headroom")

        # 4. Aggregate outstanding open order quantity cap
        total_outstanding = state.outstanding_buy_qty + state.outstanding_sell_qty
        outstanding_headroom = cfg.max_outstanding_order_qty - total_outstanding
        if outstanding_headroom <= ZERO:
            res = RiskCheckResult(
                decision=RiskDecisionType.BLOCK,
                approved_quantity=ZERO,
                reasons=("max_outstanding_order_qty_reached",),
            )
            self._record_audit(
                timestamp_ms,
                "evaluate_order",
                res.decision,
                state,
                res.reasons,
                side,
                quantity,
                ZERO,
            )
            return res
        if desired > outstanding_headroom:
            desired = outstanding_headroom
            reasons.append("clamped_to_max_outstanding_order_qty")

        # 5. Worst-case notional exposure cap (unless order strictly reduces existing inventory)
        is_risk_reducing = (side == Side.BUY and state.inventory < ZERO) or (
            side == Side.SELL and state.inventory > ZERO
        )
        max_notional_units = cfg.max_notional_exposure / price
        if side == Side.BUY:
            notional_headroom = max_notional_units - (state.inventory + state.outstanding_buy_qty)
        else:
            notional_headroom = max_notional_units + (state.inventory - state.outstanding_sell_qty)

        if not is_risk_reducing:
            if notional_headroom <= ZERO:
                res = RiskCheckResult(
                    decision=RiskDecisionType.BLOCK,
                    approved_quantity=ZERO,
                    reasons=("max_notional_exposure_reached",),
                    cancel_vulnerable_orders=True,
                )
                self._record_audit(
                    timestamp_ms,
                    "evaluate_order",
                    res.decision,
                    state,
                    res.reasons,
                    side,
                    quantity,
                    ZERO,
                )
                return res
            if desired > notional_headroom:
                desired = notional_headroom
                reasons.append("clamped_to_notional_headroom")
        else:
            # Even when reducing inventory, do not flip past max notional on the other side
            if notional_headroom <= ZERO:
                desired = min(desired, abs(state.inventory))
                reasons.append("clamped_to_flatten_only_under_notional_cap")
            elif desired > notional_headroom:
                desired = notional_headroom
                reasons.append("clamped_to_notional_headroom")

        approved = quantize_to_lot(desired, lot, rounding=ROUND_DOWN)
        if approved <= ZERO:
            res = RiskCheckResult(
                decision=RiskDecisionType.BLOCK,
                approved_quantity=ZERO,
                reasons=(*reasons, "below_lot_size_after_risk_clamp"),
            )
            self._record_audit(
                timestamp_ms,
                "evaluate_order",
                res.decision,
                state,
                res.reasons,
                side,
                quantity,
                ZERO,
            )
            return res

        decision = RiskDecisionType.REDUCE if approved < quantity else RiskDecisionType.ALLOW
        res = RiskCheckResult(
            decision=decision,
            approved_quantity=approved,
            reasons=tuple(reasons),
        )
        self._record_audit(
            timestamp_ms,
            "evaluate_order",
            res.decision,
            state,
            res.reasons,
            side,
            quantity,
            approved,
        )
        return res

    def filter_quote_intent(
        self,
        intent: QuoteIntent,
        state: InventoryState,
        mid_price: Decimal,
        net_pnl: Decimal = ZERO,
        data_age_ms: int = 0,
        is_data_valid: bool = True,
    ) -> tuple[QuoteIntent, RiskCheckResult, RiskCheckResult]:
        """Gate both sides of a strategy ``QuoteIntent`` before order management."""
        health = self.check_portfolio_health(
            state=state,
            net_pnl=net_pnl,
            mid_price=mid_price,
            timestamp_ms=intent.timestamp_ms,
            data_age_ms=data_age_ms,
            is_data_valid=is_data_valid,
        )
        if health.decision in (RiskDecisionType.EMERGENCY_STOP, RiskDecisionType.CANCEL_ALL):
            vetoed = QuoteIntent(
                timestamp_ms=intent.timestamp_ms,
                symbol=intent.symbol,
                fair_price=intent.fair_price,
                reservation_price=intent.reservation_price,
                half_spread=intent.half_spread,
                bid_price=None,
                bid_quantity=ZERO,
                ask_price=None,
                ask_quantity=ZERO,
                cancel_bid=True,
                cancel_ask=True,
                reason=health.reasons[0] if health.reasons else "portfolio_risk_veto",
            )
            return vetoed, health, health

        # Evaluate bid side
        if intent.bid_price is not None and intent.bid_quantity > ZERO and not intent.cancel_bid:
            bid_res = self.evaluate_order(
                side=Side.BUY,
                price=intent.bid_price,
                quantity=intent.bid_quantity,
                state=state,
                timestamp_ms=intent.timestamp_ms,
                net_pnl=net_pnl,
                data_age_ms=data_age_ms,
                is_data_valid=is_data_valid,
            )
        else:
            bid_res = RiskCheckResult(decision=RiskDecisionType.ALLOW, approved_quantity=ZERO)

        # Account for approved bid in outstanding exposure when evaluating simultaneous ask
        state_for_ask = state
        if bid_res.approved_quantity > ZERO:
            state_for_ask = state.model_copy(
                update={
                    "outstanding_buy_qty": state.outstanding_buy_qty + bid_res.approved_quantity,
                    "open_order_count": state.open_order_count + 1,
                }
            )

        if intent.ask_price is not None and intent.ask_quantity > ZERO and not intent.cancel_ask:
            ask_res = self.evaluate_order(
                side=Side.SELL,
                price=intent.ask_price,
                quantity=intent.ask_quantity,
                state=state_for_ask,
                timestamp_ms=intent.timestamp_ms,
                net_pnl=net_pnl,
                data_age_ms=data_age_ms,
                is_data_valid=is_data_valid,
            )
        else:
            ask_res = RiskCheckResult(decision=RiskDecisionType.ALLOW, approved_quantity=ZERO)

        final_bid_qty = bid_res.approved_quantity
        final_ask_qty = ask_res.approved_quantity
        cancel_bid = intent.cancel_bid or final_bid_qty <= ZERO
        cancel_ask = intent.cancel_ask or final_ask_qty <= ZERO

        approved_intent = QuoteIntent(
            timestamp_ms=intent.timestamp_ms,
            symbol=intent.symbol,
            fair_price=intent.fair_price,
            reservation_price=intent.reservation_price,
            half_spread=intent.half_spread,
            bid_price=None if cancel_bid else intent.bid_price,
            bid_quantity=ZERO if cancel_bid else final_bid_qty,
            ask_price=None if cancel_ask else intent.ask_price,
            ask_quantity=ZERO if cancel_ask else final_ask_qty,
            cancel_bid=cancel_bid,
            cancel_ask=cancel_ask,
            reason=intent.reason,
        )
        return approved_intent, bid_res, ask_res

    def utilization_summary(self, state: InventoryState, mid_price: Decimal) -> dict[str, float]:
        """Compute current risk-limit utilization ratios for API and dashboard telemetry."""
        cfg = self.config
        long_util = max(0.0, float(state.max_long_exposure / cfg.max_long_inventory))
        short_exp = abs(min(ZERO, state.max_short_exposure))
        short_util = max(0.0, float(short_exp / cfg.max_short_inventory))
        outstanding_total = state.outstanding_buy_qty + state.outstanding_sell_qty
        out_util = float(outstanding_total / cfg.max_outstanding_order_qty)
        notional_util = (
            float((abs(state.inventory) * mid_price) / cfg.max_notional_exposure)
            if mid_price > ZERO
            else 0.0
        )
        orders_util = state.open_order_count / float(cfg.max_open_orders)
        return {
            "long_exposure_utilization": long_util,
            "short_exposure_utilization": short_util,
            "outstanding_qty_utilization": out_util,
            "notional_utilization": notional_util,
            "open_orders_utilization": orders_util,
            "emergency_stopped": 1.0 if self._emergency_stopped else 0.0,
        }

    def _record_audit(
        self,
        timestamp_ms: int,
        action: str,
        decision: RiskDecisionType,
        state: InventoryState,
        reasons: tuple[str, ...],
        side: Side | None = None,
        requested_qty: Decimal | None = None,
        approved_qty: Decimal | None = None,
    ) -> None:
        self._audit_log.append(
            RiskAuditEvent(
                timestamp_ms=timestamp_ms,
                action=action,
                decision=decision,
                side=side,
                requested_qty=requested_qty,
                approved_qty=approved_qty,
                inventory=state.inventory,
                outstanding_buy_qty=state.outstanding_buy_qty,
                outstanding_sell_qty=state.outstanding_sell_qty,
                reasons=reasons,
            )
        )
