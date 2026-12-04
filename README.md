# AegisMM – Adversarial Market-Making Agent

**Yubi Engineering Campus Challenge — Problem Statement 3**

AegisMM is a deterministic, inventory- and toxicity-aware automated market-making system built in Python 3.12 with a FastAPI/WebSocket backend and a React + TypeScript telemetry console. All executions and fills are simulated locally — no live exchange connections, external API keys, or real-money trades are required.

---

## 1. One-Command Execution Routine (Docker — Recommended)

Builds the multi-stage container (pinned `node:22.15.0-slim` + `python:3.12.8-slim` + locked `requirements.lock`), runs the full 69-test Pytest + Hypothesis suite, and executes the 30-run multi-regime benchmark evaluation in **~50 seconds** (well within the 3-minute mandate):

```bash
docker build -t aegismm . && docker run --rm aegismm
```

To launch the interactive **FastAPI + WebSocket + React Dashboard** at `http://localhost:8000`:

```bash
docker run --rm -p 8000:8000 aegismm python -m aegismm.main serve --host 0.0.0.0 --port 8000
```

> **Troubleshooting (Windows & Slow/Unstable Networks):**
> - `open //./pipe/dockerDesktopLinuxEngine: The system cannot find the file specified`: Open **Docker Desktop** and wait until the bottom-left status shows **Engine running** before running `docker build`.
> - `TLS handshake timeout` / `Temporary failure in name resolution` / `HASHES DO NOT MATCH` (truncated download on flaky Wi-Fi): Pre-pull base images once (`docker pull python:3.12.8-slim` and `docker pull node:22.15.0-slim`) and re-run `docker build -t aegismm .` (cached layers resume automatically). Note: Windows PowerShell 5.1 does not support `&&`; run `docker build -t aegismm .` and `docker run --rm aegismm` on separate lines.

---

## 2. Problem Statement & Overview

> *"Architect an automated market-making agent capable of executing profitable quoting strategies while remaining resilient against adverse selection and toxic order flow."*

Market makers continuously quote two-sided liquidity (bid and ask) to earn the spread while defending against two coupled risks:
1. **Inventory Risk**: accumulating directional exposure ahead of adverse price moves.
2. **Adverse Selection (Toxic Order Flow)**: trading passively against informed flow that predicts short-term price movements.

AegisMM integrates a unified market-data validation gate, causal L2 microstructure feature extraction, Avellaneda–Stoikov (2008) inventory-aware pricing, asymmetric side-specific toxicity detection with multi-horizon post-trade markouts, an independent pre-trade `RiskManager`, and a deterministic price-time priority simulated exchange.

---

## 3. System Architecture & Execution Flow

All three market-data sources (`SimulatorSource`, `CsvReplaySource`, `WebSocketIngestSource`) emit `IngestItem` envelopes into a single-writer validation gate (`MarketDataFeed`). Validated events match against previously resting orders on `SimulatedExchange` **before** strategy repricing, preventing lookahead bias.

```mermaid
flowchart LR
    subgraph Sources["Market Data Sources"]
        SIM["Stochastic Simulator (10 Regimes)"]
        CSV["CSV Historical Replay"]
        WSI["WS Ingest (/ws/market-data)"]
    end

    SIM --> GATE["MarketDataFeed Gate (Schema / Dedup / Seq / Stale)"]
    CSV --> GATE
    WSI --> GATE

    GATE --> BOOK["L2 OrderBook (Exact Decimal)"]
    BOOK --> FEAT["Causal FeatureEngine (Mid, OBI, Micro, Vol, TFI, OFI)"]
    GATE --> EX["SimulatedExchange (Price-Time FIFO)"]

    FEAT --> TOX["ToxicityDetector (Asymmetric Bid/Ask + Markouts)"]
    FEAT --> STRAT["Quoting Strategy (Fixed / Basic AS / AegisMM)"]
    TOX --> STRAT

    STRAT --> RISK["Independent RiskManager (Exposure / Loss / Stale Gate)"]
    RISK --> OM["Atomic OrderManager (Single-Writer RLock)"]
    OM <--> EX
    OM --> INV["InventoryTracker & PnLRecorder"]
    INV --> MK["Multi-Horizon MarkoutTracker"]
    MK --> TOX

    OM --> API["FastAPI REST + WS (/ws/live)"]
    API --> UI["React + TypeScript Dashboard"]
```

---

## 4. Mathematical Formulation

### Fair Reference Price (`src/aegismm/strategy/fair_value.py`)
Given top-of-book mid-price $m$, volume-weighted microprice $p_\mu$, spread $S = p_a - p_b$, and rolling log momentum $r_{\text{mom}}$:

$$p_{\text{book}} = (1 - w_\mu) m + w_\mu p_\mu, \qquad \Delta_{\text{mom}} = w_{\text{mom}} \tanh(r_{\text{mom}} \cdot c_{\text{mom}}) \frac{S}{2}$$

$$s = \text{clip}\!\left(p_{\text{book}} + \Delta_{\text{mom}},\; p_b - S,\; p_a + S\right)$$

### Avellaneda–Stoikov Pricing (`src/aegismm/strategy/avellaneda_stoikov.py`)
In consistent currency-and-seconds units ($\sigma = \sigma_{\text{ret}} \cdot m$ in currency/$\sqrt{\text{s}}$, horizon $\tau = T - t$ in seconds, inventory $q$, risk aversion $\gamma \ge 0$, arrival decay $k > 0$):

$$r(s, q, \tau) = s - q \gamma \sigma^2 \tau, \qquad \delta(\tau) = \frac{1}{2}\gamma \sigma^2 \tau + \frac{1}{\gamma}\ln\!\left(1 + \frac{\gamma}{k}\right)$$

- **Safe $\gamma \to 0^+$ limit**: For $x = \gamma / k$, when $\gamma \le 10^{-9}$ or $x < 10^{-7}$, evaluates the Maclaurin expansion $\frac{1}{k}\left(1 - \frac{x}{2} + \frac{x^2}{3}\right) \to \frac{1}{k}$, avoiding division by zero and float cancellation.
- **Tick rounding & Post-Only discipline**: Rounds outward (`ROUND_FLOOR` on bid, `ROUND_CEILING` on ask) to exact `tick_size` `Decimal` multiples and clamps passively (`bid <= best_ask - tick`, `ask >= best_bid + tick`, strictly enforcing `bid < ask`).
- **Empirical calibration**: `python -m aegismm.main calibrate --source csv` estimates $\hat{\sigma}_{\text{ret}} = 0.000776\text{ s}^{-1/2}$ and $\hat{k} = 40.15\text{ USD}^{-1}$ from `src/aegismm/data/sample_market_data.csv`.

---

## 5. Toxicity Detection, Risk Controls & Exchange Simulation

- **Asymmetric Toxicity (`src/aegismm/strategy/toxicity.py`)**: Scores ask-side toxicity (informed buying threatening resting asks) and bid-side toxicity (informed selling threatening resting bids) independently in $[0, 1]$ from OBI, TFI, Cont–Kukanov–Stoikov OFI, microprice deviation, momentum, volatility, and causal multi-horizon post-trade markouts ($h \in \{500, 2000, 5000\}\text{ ms}$). `LOW` quotes normally; `MEDIUM` widens spread ($\times 1.75$) and halves size; `HIGH` cancels and pauses the vulnerable side for `1,500 ms`. Includes an optional chronological-purged `LogisticRegression` classifier without making ML a runtime dependency.
- **Independent `RiskManager` (`src/aegismm/risk/risk_manager.py`)**: Zero imports from `strategy/` (AST-tested). Enforces $|q| \le Q_{\max}$, $q + Q_{\text{open,buy}} \le Q_{\max,\text{long}}$, and $q - Q_{\text{open,sell}} \ge -Q_{\max,\text{short}}$ (counting `OPEN`, `PARTIALLY_FILLED`, and offline `PENDING_CANCEL` orders), linear inventory tapering, stale-data blocks (`> 2,000 ms`), and a latched `max_daily_loss` emergency stop with an immutable audit trail.
- **Simulated Exchange (`src/aegismm/execution/`)**: Modular `ExchangeGateway` + deterministic FIFO price-time `MatchingEngine` supporting partial/full fills, safe `modify_order`, `execution_id` and `event_id` idempotency, and `DISCONNECT`/`RECONNECT` recovery.

---

## 6. Repository Structure

Conforms strictly to the Yubi Repository Architecture Standards:

```text
yubi-challenge/
├── README.md                 # Architectural execution flow and run commands
├── SUBMISSION.md             # Concise <=800-word technical engineering write-up
├── Dockerfile                # Multi-stage pinned build & one-command evaluation
├── pyproject.toml            # Direct dependency pins (Python 3.12)
├── requirements.lock         # Full transitive dependency lockfile
├── src/
│   ├── aegismm/
│   │   ├── main.py           # CLI entry point (evaluate, serve, replay, calibrate, publish)
│   │   ├── config.py         # Validated Pydantic configuration schemas
│   │   ├── models.py         # Exact Decimal domain models & wire schemas
│   │   ├── data/             # Deterministic sample_market_data.csv
│   │   ├── market_data/      # feed.py, orderbook.py, features.py, simulator.py, sources.py, ws_ingest.py
│   │   ├── strategy/         # avellaneda_stoikov.py, fair_value.py, quoting.py, toxicity.py
│   │   ├── risk/             # inventory.py, risk_manager.py
│   │   ├── execution/        # exchange.py, matching_engine.py, order_manager.py
│   │   ├── analytics/        # pnl.py, metrics.py, markout.py, backtest.py
│   │   └── api/              # routes.py, runtime.py
│   └── dashboard/            # React 18 + TypeScript + Vite telemetry console (pinned lockfile)
└── tests/                    # 69 Pytest + Hypothesis unit, adversarial, API & invariant tests
```

---

## 7. Local Development & Testing (Windows / Linux / macOS)

```powershell
# 1. Create Python 3.12 virtual environment and install locked dependencies
python -m venv .venv
.\.venv\Scripts\pip.exe install --no-deps -r requirements.lock
.\.venv\Scripts\pip.exe install --no-deps -e .

# 2. Run full automated test suite (69 tests) and linter
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\ruff.exe check src tests

# 3. Run deterministic 10-regime x 3-seed benchmark evaluation
.\.venv\Scripts\python.exe -m aegismm.main evaluate --output-dir reports

# 4. Build React UI (optional locally; built automatically inside Dockerfile) and start live server
npm --prefix src/dashboard ci
npm --prefix src/dashboard run build
.\.venv\Scripts\python.exe -m aegismm.main serve --host 127.0.0.1 --port 8000
```

---

## 8. Empirical Benchmark Results (10 Regimes × 3 Seeds = 30 Runs / Agent)

Generated by `python -m aegismm.main evaluate` (`350` steps/run, mid-price MtM net of `0.5 bps` maker / `2.0 bps` taker fees):

| Metric (Mean across 30 runs) | Agent A (`fixed_spread`) | Agent B (`basic_avellaneda_stoikov`) | Agent C (`aegismm_adaptive`) |
|---|---:|---:|---:|
| **Mean Net P&L (USD)** | `-150.37` | `-57.51` | **`-33.42`** |
| **Total Net P&L across 30 runs (USD)** | `-4,511.16` | `-1,725.44` | **`-1,002.54`** |
| **Mean Max Drawdown (USD)** | `164.95` | `58.26` | **`35.49`** |
| **Worst Max Drawdown (USD)** | `440.01` | `164.01` | **`127.64`** |
| **Mean Max Inventory (units)** | `42.30` | `14.17` | **`13.07`** |
| **Mean Inventory Variance** | `263.52` | `21.35` | **`17.13`** |
| **Mean Adverse Markout (bps)** | `-6.32` | **`-2.55`** | `-2.64` |
| **Mean Quote Spread (bps)** | `6.03` | `9.27` | `9.42` |

### Known Limitations
- **L2 vs L3 Queue Realism**: Exact FIFO priority holds among engine-managed orders, but L2 market-event replay does not simulate external L3 queue depth ahead of resting quotes.
- **Single-Symbol Throughput**: Pure-Python single-writer processing achieves ~800–1,400 full agent steps/sec; microsecond multi-symbol scale requires a C++/Rust order-book kernel.
