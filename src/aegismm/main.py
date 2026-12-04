"""Command-line entry point for AegisMM."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path

from aegismm.config import AegisMMConfig, SimulatorConfig
from aegismm.market_data.pipeline import MarketDataProcessor
from aegismm.market_data.simulator import (
    MarketSimulator,
    generate_sample_dataset,
    save_events_csv,
)
from aegismm.market_data.sources import CsvReplaySource, ReplayableSource, SimulatorSource
from aegismm.models import ScenarioType

LOGGER = logging.getLogger("aegismm")
DEFAULT_SAMPLE_CSV = Path(__file__).resolve().parent / "data" / "sample_market_data.csv"


def configure_logging(level: str = "INFO") -> None:
    """Configure structured, readable logging for CLI execution."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def build_parser() -> argparse.ArgumentParser:
    """Create the AegisMM CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="aegismm",
        description="AegisMM - Adversarial Market-Making Agent CLI",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity level.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sample = sub.add_parser("generate-sample-data", help="Generate a deterministic market CSV.")
    sample.add_argument("--output", type=Path, default=DEFAULT_SAMPLE_CSV)
    sample.add_argument("--seed", type=int, default=42)
    sample.add_argument("--steps", type=int, default=400)
    sample.add_argument(
        "--scenario",
        default=ScenarioType.NORMAL.value,
        choices=[s.value for s in ScenarioType],
    )

    replay = sub.add_parser(
        "replay",
        help="Run a simulator or CSV source through the ingestion pipeline and print stats.",
    )
    replay.add_argument("--source", choices=["simulator", "csv"], default="simulator")
    replay.add_argument("--csv", type=Path, default=DEFAULT_SAMPLE_CSV)
    replay.add_argument(
        "--scenario",
        default=ScenarioType.NORMAL.value,
        choices=[s.value for s in ScenarioType],
    )
    replay.add_argument("--seed", type=int, default=42)
    replay.add_argument("--steps", type=int, default=400)

    serve = sub.add_parser("serve-ingest", help="Start the WebSocket market-data ingest server.")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)

    api_cmd = sub.add_parser(
        "serve",
        help="Start the full AegisMM FastAPI + live WebSocket trading server.",
    )
    api_cmd.add_argument("--host", default="127.0.0.1")
    api_cmd.add_argument("--port", type=int, default=8000)
    api_cmd.add_argument(
        "--no-simulator",
        action="store_true",
        help="Disable internal background simulator (wait for external /ws/market-data publisher).",
    )

    publish = sub.add_parser(
        "publish", help="Publish CSV or simulator events to a WebSocket ingest endpoint."
    )
    publish.add_argument("--url", default="ws://127.0.0.1:8765/ws/market-data")
    publish.add_argument("--source", choices=["simulator", "csv"], default="csv")
    publish.add_argument("--csv", type=Path, default=DEFAULT_SAMPLE_CSV)
    publish.add_argument(
        "--scenario",
        default=ScenarioType.NORMAL.value,
        choices=[s.value for s in ScenarioType],
    )
    publish.add_argument("--seed", type=int, default=42)
    publish.add_argument("--steps", type=int, default=400)
    publish.add_argument("--speed", type=float, default=0.0, help="0 = as fast as possible.")
    publish.add_argument(
        "--no-restamp",
        action="store_true",
        help="Keep original event timestamps (historical data will be flagged stale).",
    )
    publish.add_argument("--id-prefix", default="", help="Prefix event ids (for re-publishing).")

    sub.add_parser("show-config", help="Print the default validated configuration as JSON.")

    cal = sub.add_parser(
        "calibrate",
        help="Empirically estimate volatility and arrival-sensitivity k from market events.",
    )
    cal.add_argument("--source", choices=["simulator", "csv"], default="csv")
    cal.add_argument("--csv", type=Path, default=DEFAULT_SAMPLE_CSV)
    cal.add_argument(
        "--scenario",
        default=ScenarioType.NORMAL.value,
        choices=[s.value for s in ScenarioType],
    )
    cal.add_argument("--seed", type=int, default=42)
    cal.add_argument("--steps", type=int, default=400)

    ev_cmd = sub.add_parser(
        "evaluate",
        help="Run multi-regime, multi-seed backtest comparing Agents A, B, and C.",
    )
    ev_cmd.add_argument(
        "--scenarios",
        nargs="*",
        default=None,
        choices=[s.value for s in ScenarioType],
        help="Scenarios to benchmark (defaults to all 10 scenarios).",
    )
    ev_cmd.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42, 101, 202],
        help="Random seeds for reproducible multi-seed evaluation.",
    )
    ev_cmd.add_argument("--steps", type=int, default=350, help="Steps per scenario run.")
    ev_cmd.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports"),
        help="Directory to write benchmark_results.csv and benchmark_summary.json.",
    )
    return parser


def _replayable(args: argparse.Namespace) -> ReplayableSource:
    if args.source == "csv":
        return CsvReplaySource(args.csv)
    return SimulatorSource(
        SimulatorConfig(scenario=ScenarioType(args.scenario), seed=args.seed, num_steps=args.steps)
    )


def main(argv: list[str] | None = None) -> int:
    """Execute a CLI subcommand."""
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.log_level)

    if args.command == "generate-sample-data":
        if args.scenario == ScenarioType.NORMAL.value:
            path = generate_sample_dataset(args.output, seed=args.seed, num_steps=args.steps)
        else:
            sim_cfg = SimulatorConfig(
                scenario=ScenarioType(args.scenario), seed=args.seed, num_steps=args.steps
            )
            path = save_events_csv(MarketSimulator(sim_cfg).generate_events(), args.output)
        LOGGER.info("Generated market data (scenario=%s) at %s", args.scenario, path)
        return 0

    if args.command == "replay":
        processor = MarketDataProcessor(AegisMMConfig())
        for item in _replayable(args).iter_items():
            processor.process(item)
        print(json.dumps(processor.status(), indent=2))
        return 0

    if args.command == "serve-ingest":
        import uvicorn

        from aegismm.market_data.ws_ingest import create_ingest_app

        uvicorn.run(create_ingest_app(AegisMMConfig()), host=args.host, port=args.port)
        return 0

    if args.command == "serve":
        import uvicorn

        from aegismm.api.routes import create_app

        app = create_app(AegisMMConfig(), autostart_simulator=not args.no_simulator)
        uvicorn.run(app, host=args.host, port=args.port)
        return 0

    if args.command == "publish":
        from aegismm.market_data.feed import ConnectionSignal
        from aegismm.market_data.ws_ingest import publish_payloads

        payloads = []
        for item in _replayable(args).iter_items():
            payload = item.payload
            if isinstance(payload, ConnectionSignal) or isinstance(payload, str | bytes):
                continue
            if hasattr(payload, "model_dump"):
                payloads.append(payload.model_dump(mode="json", exclude_none=True))
            else:
                payloads.append(dict(payload))
        counts = asyncio.run(
            publish_payloads(
                args.url,
                payloads,
                speed=args.speed,
                restamp=not args.no_restamp,
                id_prefix=args.id_prefix,
            )
        )
        print(json.dumps({"published": len(payloads), "acks": counts}, indent=2))
        return 0

    if args.command == "show-config":
        print(AegisMMConfig().model_dump_json(indent=2))
        return 0

    if args.command == "calibrate":
        from aegismm.market_data.simulator import load_events_csv
        from aegismm.strategy.avellaneda_stoikov import calibrate_from_events

        if args.source == "csv":
            events = load_events_csv(args.csv)
        else:
            sim_cfg = SimulatorConfig(
                scenario=ScenarioType(args.scenario), seed=args.seed, num_steps=args.steps
            )
            events = MarketSimulator(sim_cfg).generate_events()
        summary = calibrate_from_events(events)
        print(json.dumps(asdict(summary), indent=2))
        return 0

    if args.command == "evaluate":
        from aegismm.analytics.backtest import (
            BacktestEngine,
            save_benchmark_reports,
            summarize_by_agent,
        )

        cfg = AegisMMConfig()
        engine = BacktestEngine(cfg)
        scen_list = (
            [ScenarioType(s) for s in args.scenarios]
            if args.scenarios
            else list(ScenarioType)
        )
        metrics = engine.run_suite(
            scenarios=scen_list,
            seeds=args.seeds,
            num_steps=args.steps,
        )
        csv_path, json_path = save_benchmark_reports(metrics, args.output_dir)
        agent_summary = summarize_by_agent(metrics)
        LOGGER.info("Saved benchmark CSV to %s and JSON to %s", csv_path, json_path)
        output_payload = {
            "csv": str(csv_path),
            "json": str(json_path),
            "summary": agent_summary,
        }
        print(json.dumps(output_payload, indent=2))
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
