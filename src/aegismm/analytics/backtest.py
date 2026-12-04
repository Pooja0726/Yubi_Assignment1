"""Causal single-agent runtime (AgentRunner) and multi-agent BacktestEngine.

Causal event-loop ordering
--------------------------
For every incoming ``IngestItem`` at timestamp ``t_k``, ``AgentRunner.step``
executes in strict causal order:

1. **Feed validation & book/feature update**: ``MarketDataProcessor.process``.
2. **Resting order matching FIRST**: Incoming market event ``t_k`` is matched
   against quotes that were already resting from ``<= t_{k-1}`` via
   ``SimulatedExchange.on_market_event``. An agent *never* gets to cancel or
   reprice its resting quotes using ``t_k`` before ``t_k`` trades against them.
3. **Markout & MtM P&L update**: Past fills whose evaluation horizon has now
   elapsed are resolved at ``mid_{t_k}``, and ``PnLRecorder`` marks open
   inventory to ``mid_{t_k}``.
4. **Toxicity, quote generation & independent risk reconciliation**: Using only
   causal features at ``t_k``, the strategy proposes new quotes, which pass
   through ``RiskManager`` inside ``OrderManager.reconcile_quotes`` to rest for
   future events ``>= t_{k+1}``.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from aegismm.analytics.markout import MarkoutTracker
from aegismm.analytics.metrics import PerformanceMetrics, compute_performance_metrics
from aegismm.analytics.pnl import PnLRecorder
from aegismm.config import AegisMMConfig
from aegismm.execution.exchange import SimulatedExchange
from aegismm.execution.order_manager import OrderManager
from aegismm.market_data.feed import FeedState, IngestItem
from aegismm.market_data.pipeline import MarketDataProcessor, ProcessedUpdate
from aegismm.market_data.simulator import MarketSimulator
from aegismm.models import (
    MarketEvent,
    MarketEventType,
    QuoteIntent,
    ScenarioType,
    Side,
    ToxicitySignal,
)
from aegismm.risk.inventory import InventoryTracker
from aegismm.risk.risk_manager import RiskManager
from aegismm.strategy.quoting import (
    AdaptiveQuoter,
    BasicASQuoter,
    FixedSpreadQuoter,
    QuotingStrategy,
)
from aegismm.strategy.toxicity import ToxicityDetector


def build_standard_agents(config: AegisMMConfig) -> list[QuotingStrategy]:
    """Instantiate the three required benchmark strategies (Agents A, B, and C)."""
    return [
        FixedSpreadQuoter(config.strategy, config.exchange),
        BasicASQuoter(config.strategy, config.exchange),
        AdaptiveQuoter(config.strategy, config.exchange),
    ]


class AgentRunner:
    """Self-contained causal execution engine for a single quoting strategy."""

    def __init__(
        self,
        strategy: QuotingStrategy,
        config: AegisMMConfig | None = None,
        scenario_label: str = "live",
        seed_label: int = 0,
    ) -> None:
        self.config = config or AegisMMConfig()
        self.strategy = strategy
        self.scenario_label = scenario_label
        self.seed_label = seed_label

        symbol = self.config.exchange.symbol
        self.processor = MarketDataProcessor(self.config)
        self.exchange = SimulatedExchange(self.config.exchange)
        self.inventory = InventoryTracker(symbol)
        self.risk_manager = RiskManager(self.config.risk, self.config.exchange)
        self.markout_tracker = MarkoutTracker(
            horizons_ms=self.config.toxicity.markout_horizons_ms,
            recent_window=self.config.toxicity.markout_window,
        )
        self.toxicity_detector = ToxicityDetector(
            config=self.config.toxicity,
            markout_tracker=self.markout_tracker,
        )
        self.order_manager = OrderManager(
            exchange=self.exchange,
            inventory=self.inventory,
            risk_manager=self.risk_manager,
            exchange_config=self.config.exchange,
            strategy_config=self.config.strategy,
            markout_tracker=self.markout_tracker,
        )
        self.pnl_recorder = PnLRecorder()

        self.latest_quote_intent: QuoteIntent | None = None
        self.latest_toxicity: ToxicitySignal | None = None

        self._start_event_ts_ms: int | None = None
        self._event_latencies_ns: list[int] = []
        self._quote_latencies_ns: list[int] = []
        self._quote_spreads: list[float] = []
        self._quote_spreads_bps: list[float] = []
        self._wall_time_ns: int = 0

    def step(self, item: IngestItem) -> ProcessedUpdate:
        """Process one ``IngestItem`` through feed, matching, analytics, strategy, and risk."""
        t0 = time.perf_counter_ns()
        update = self.processor.process(item)
        decision = update.decision

        if decision.accepted and decision.event is not None:
            ev = decision.event
            if self._start_event_ts_ms is None:
                self._start_event_ts_ms = ev.event_timestamp_ms

            # 1. Match existing resting orders BEFORE repricing on this event
            exec_reports = self.exchange.on_market_event(ev)
            if exec_reports:
                self.order_manager.process_execution_reports(exec_reports)

            # 2. Connectivity lifecycle handling
            if ev.event_type == MarketEventType.DISCONNECT:
                self.order_manager.cancel_all_orders(
                    timestamp_ms=ev.event_timestamp_ms, reason="exchange_disconnect"
                )
            elif ev.event_type == MarketEventType.RECONNECT:
                self.order_manager.flush_pending_cancels(timestamp_ms=ev.event_timestamp_ms)

            # 3. Causal markout resolution & mark-to-market P&L snapshot
            mid_dec = self.processor.book.mid_price
            if mid_dec is not None:
                self.markout_tracker.on_mid_price(ev.event_timestamp_ms, float(mid_dec))
                self.pnl_recorder.record(ev.event_timestamp_ms, self.inventory, mid_dec)

            # 4. Toxicity scoring, quote generation, and risk-gated order reconciliation
            if update.features is not None and mid_dec is not None:
                feats = update.features
                tox = self.toxicity_detector.evaluate(feats)
                self.latest_toxicity = tox

                elapsed_s = max(0.0, (ev.event_timestamp_ms - self._start_event_ts_ms) / 1_000.0)
                q_t0 = time.perf_counter_ns()
                intent = self.strategy.generate_quotes(
                    features=feats,
                    inventory=self.inventory.inventory,
                    toxicity=tox,
                    elapsed_seconds=elapsed_s,
                )
                self._quote_latencies_ns.append(time.perf_counter_ns() - q_t0)
                self.latest_quote_intent = intent

                self.order_manager.reconcile_quotes(
                    intent=intent,
                    mid_price=mid_dec,
                    data_age_ms=feats.data_age_ms,
                    is_data_valid=feats.is_valid,
                )
                self._record_active_quote_spread(float(mid_dec))
        elif self.processor.feed.state != FeedState.LIVE:
            ts_fallback = (
                self.pnl_recorder.latest.timestamp_ms if self.pnl_recorder.latest else 0
            )
            self.order_manager.cancel_all_orders(
                timestamp_ms=ts_fallback, reason="feed_not_live"
            )

        elapsed_ns = time.perf_counter_ns() - t0
        self._event_latencies_ns.append(elapsed_ns)
        self._wall_time_ns += elapsed_ns
        return update

    def _record_active_quote_spread(self, mid_price_f: float) -> None:
        open_ords = self.order_manager.open_orders()
        bids = [o.price for o in open_ords if o.side == Side.BUY]
        asks = [o.price for o in open_ords if o.side == Side.SELL]
        if bids and asks and mid_price_f > 0.0:
            best_b = float(max(bids))
            best_a = float(min(asks))
            if best_a > best_b:
                sp = best_a - best_b
                self._quote_spreads.append(sp)
                self._quote_spreads_bps.append((sp / mid_price_f) * 10_000.0)

    def run_events(
        self, events: Iterable[MarketEvent], source: str = "backtest"
    ) -> PerformanceMetrics:
        """Run an entire sequence of ``MarketEvent``s and return empirical metrics."""
        for ev in events:
            self.step(IngestItem(payload=ev, source=source))
        return self.compute_metrics()

    def compute_metrics(self) -> PerformanceMetrics:
        """Compute full ``PerformanceMetrics`` at the current point in time."""
        wall_s = max(1e-9, self._wall_time_ns / 1_000_000_000.0)
        return compute_performance_metrics(
            agent_name=self.strategy.name,
            scenario=self.scenario_label,
            seed=self.seed_label,
            snapshots=self.pnl_recorder.snapshots,
            fills=self.order_manager.recent_fills(),
            markout_tracker=self.markout_tracker,
            orders_submitted=self.order_manager.orders_submitted,
            orders_rejected=self.order_manager.orders_rejected,
            orders_cancelled=self.order_manager.orders_cancelled,
            risk_vetoes=self.order_manager.risk_vetoes,
            submitted_quantity=float(self.order_manager.submitted_quantity),
            filled_quantity=float(self.order_manager.filled_quantity),
            quote_spreads=self._quote_spreads,
            quote_spreads_bps=self._quote_spreads_bps,
            event_latencies_ns=self._event_latencies_ns,
            quote_latencies_ns=self._quote_latencies_ns,
            events_processed=len(self._event_latencies_ns),
            wall_time_seconds=wall_s,
        )


class BacktestEngine:
    """Runs multiple agents head-to-head on identical market-event sequences."""

    def __init__(self, config: AegisMMConfig | None = None) -> None:
        self.config = config or AegisMMConfig()

    def run_on_events(
        self,
        events: Sequence[MarketEvent],
        scenario: str = "custom",
        seed: int = 0,
        strategies: Sequence[QuotingStrategy] | None = None,
    ) -> list[PerformanceMetrics]:
        """Evaluate all strategies over the exact same ``events`` sequence."""
        agents = list(strategies) if strategies is not None else build_standard_agents(self.config)
        results: list[PerformanceMetrics] = []
        for strat in agents:
            runner = AgentRunner(
                strategy=strat,
                config=self.config,
                scenario_label=scenario,
                seed_label=seed,
            )
            results.append(runner.run_events(events, source="backtest"))
        return results

    def run_scenario(
        self,
        scenario: ScenarioType,
        seed: int,
        num_steps: int = 400,
    ) -> list[PerformanceMetrics]:
        """Generate a deterministic scenario stream and evaluate Agents A, B, and C."""
        sim_cfg = self.config.simulator.model_copy(
            update={
                "scenario": scenario,
                "seed": seed,
                "num_steps": num_steps,
                "symbol": self.config.exchange.symbol,
                "tick_size": self.config.exchange.tick_size,
                "lot_size": self.config.exchange.lot_size,
            }
        )
        events = MarketSimulator(sim_cfg).generate_events()
        return self.run_on_events(events, scenario=scenario.value, seed=seed)

    def run_suite(
        self,
        scenarios: Sequence[ScenarioType] | None = None,
        seeds: Sequence[int] = (42, 101, 202),
        num_steps: int = 400,
    ) -> list[PerformanceMetrics]:
        """Benchmark Agents A, B, and C across multiple regimes and random seeds."""
        target_scenarios = list(scenarios) if scenarios is not None else list(ScenarioType)
        all_metrics: list[PerformanceMetrics] = []
        for scen in target_scenarios:
            for seed in seeds:
                all_metrics.extend(self.run_scenario(scenario=scen, seed=seed, num_steps=num_steps))
        return all_metrics


def metrics_to_dataframe(metrics: Sequence[PerformanceMetrics]) -> pd.DataFrame:
    """Convert ``PerformanceMetrics`` list into a tabular DataFrame."""
    return pd.DataFrame([m.model_dump() for m in metrics])


def summarize_by_agent(metrics: Sequence[PerformanceMetrics]) -> list[dict[str, Any]]:
    """Aggregate mean performance across all evaluated scenario-seed runs per agent."""
    df = metrics_to_dataframe(metrics)
    if df.empty:
        return []

    grouped = (
        df.groupby("agent_name", sort=False)
        .agg(
            runs=("net_pnl", "count"),
            mean_net_pnl=("net_pnl", "mean"),
            total_net_pnl=("net_pnl", "sum"),
            mean_realized_pnl=("realized_pnl", "mean"),
            mean_unrealized_pnl=("unrealized_pnl", "mean"),
            mean_fees=("total_fees", "mean"),
            mean_sharpe=("sharpe_ratio", "mean"),
            mean_max_drawdown=("max_drawdown", "mean"),
            worst_max_drawdown=("max_drawdown", "max"),
            mean_fill_rate=("fill_rate", "mean"),
            mean_max_inventory=("max_inventory", "mean"),
            mean_inventory_variance=("inventory_variance", "mean"),
            mean_markout_bps=("adverse_selection_markout_bps", "mean"),
            mean_quote_spread_bps=("mean_quote_spread_bps", "mean"),
            mean_events_per_second=("events_per_second", "mean"),
            mean_event_p99_us=("event_latency_p99_us", "mean"),
        )
        .reset_index()
    )
    return grouped.to_dict(orient="records")


def save_benchmark_reports(
    metrics: Sequence[PerformanceMetrics],
    output_dir: Path | str,
) -> tuple[Path, Path]:
    """Export detailed per-run CSV and structured summary + per-run JSON."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "benchmark_results.csv"
    json_path = out_dir / "benchmark_summary.json"

    df = metrics_to_dataframe(metrics)
    df.to_csv(csv_path, index=False)

    payload = {
        "total_runs": len(metrics),
        "agent_summary": summarize_by_agent(metrics),
        "runs": [m.model_dump() for m in metrics],
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return csv_path, json_path
