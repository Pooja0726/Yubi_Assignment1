**Submission Header:** Problem 3 – Adversarial Market-Making Agent

**Candidate Name:** Pooja Sahu

**Institution & Roll Identifier:** VIT Bhopal University | 23BAI10182

**GitHub Repository Link:** https://github.com/Pooja0726/Yubi_Assignment1.git

**Target Commit Hash:** 8cd366a51cf9eb622524694f59f1aaf91e809a56

---

### 1. Problem Definition
Automated market makers quote continuous two-sided liquidity to capture the spread while exposed to inventory drift and adverse selection (informed traders exploiting resting quotes before public prices adjust). The goal is to architect a deterministic, auditable market-making system that prices inventory risk mathematically, detects asymmetric toxicity causally, enforces strict pre-trade invariants under network anomalies, and generalizes across unseen regimes without lookahead bias.

### 2. Solution Approach with usecase
1. **Ingest & Gate**: Events from the 10-regime stochastic simulator, CSV replay, or `WS /ws/market-data` pass through a single-writer validation gate (`MarketDataFeed`).
2. **Causal Matching**: Incoming market events match against previously resting orders on `SimulatedExchange` before strategy repricing.
3. **Adaptive Quoting (Use Case)**: In calm flow, AegisMM quotes passively around microprice fair value. During informed selling bursts, bid toxicity reaches `HIGH`, cancelling and pausing resting bids for `1500 ms` while keeping asks active to shed long inventory.
4. **Independent Risk & Supervision**: `RiskManager` clamps or vetoes unsafe orders; operators monitor telemetry, switch regimes, or trigger an emergency stop via REST/WebSocket UI.

- **Rationale**: Side-specific toxicity avoids going completely dark during directional flow, letting the agent offload inventory safely while shielding the vulnerable side.

### 3. User Interface Design wherever applicable
A responsive React 18 + TypeScript console (`src/dashboard/`) streams live state over `WS /ws/live` (with REST fallback), while FastAPI operates standalone when UI assets are absent. It displays mid/microprice, L2 depth, quotes, SVG price/quote bands, 3-strategy equity curves, OBI/TFI/OFI meters, bid/ask toxicity gauges, risk utilization bars, open orders, fills, and regime/emergency controls.

### 4. System Architecture & Technical Approach
- **Domain Formulation**: Fair price $s$ blends mid-price, microprice ($w=0.65$), and $\tanh$-bounded momentum. Reservation price $r = s - q\gamma\sigma^2\tau$ and half-spread $\delta = \frac{1}{2}\gamma\sigma^2\tau + \frac{1}{\gamma}\ln(1+\gamma/k)$ use consistent currency/second units ($\gamma=0.02$, calibrated $k=35\text{ USD}^{-1}$, $\tau=15\text{ s}$), Maclaurin series as $\gamma \to 0^+$, and outward Post-Only tick rounding (`bid < ask`).
- **Primitives & ML**: Exact `Decimal` prices, quantities, and ledger; $O(1)$ bounded `deque` feature windows and FIFO `event_id` deduplication; single-writer `threading.RLock` in `OrderManager`; optional leakage-free `StandardScaler + LogisticRegression` pipeline on horizon-purged chronological splits.

### 5. Invariants, Concurrency & Edge Conditions
- **Invariants**: $|q| \le 50$; $q + Q_{\text{buy}} \le 50$; $q - Q_{\text{sell}} \ge -50$ (including `OPEN`, `PARTIALLY_FILLED`, and offline `PENDING_CANCEL` orders); `bid < ask`; idempotent `execution_id` ledger updates; terminal orders never reopen or fill; exact `Decimal` parity $\text{realized} + \text{unrealized} = \text{cash} + q \cdot M_t$.
- **Adversarial Suite (69 Pytest + Hypothesis tests)**: Crossed books, fat-finger jumps, clock skew, stale feeds (`>2000 ms`), duplicate events/fills, out-of-order sequences, crashes, spikes, thin liquidity, disconnects, and concurrent reader threads.

### 6. Empirical Benchmarks & Performance Metrics
Environment: Python 3.12, Windows 11 (`YUBI-PERP`, mid `$100`, tick `$0.01`, lot `1`, maker/taker fees `0.5/2.0 bps`, max inventory `50`, 10 regimes $\times$ seeds `42, 101, 202` = 30 runs/agent, 350 steps/run):

- **Fixed Spread (A)**: Mean Net P&L `-$150.37` (total `-$4511.16`), Sharpe `-22.86`, mean max DD `$164.95`, max inv `42.30`, markout `-6.32 bps`.
- **Basic Avellaneda–Stoikov (B)**: Mean Net P&L `-$57.51` (total `-$1725.44`), Sharpe `-34.69`, mean max DD `$58.26`, max inv `14.17`, markout `-2.55 bps`.
- **AegisMM Adaptive (C)**: Mean Net P&L **`-$33.42`** (total **`-$1002.54`**, **77.8% loss reduction vs A, 41.9% vs B**; `-$68.51` vs `-$394.47` on `toxic_order_flow`), Sharpe `-23.07`, mean max DD **`$35.49`**, max inv **`13.07`**, `~789` events/s, event latency `p50=1.15 ms`, `p95=2.41 ms`, `p99=3.66 ms`.
- **ML vs Rule Toxicity (`600 ms` purged split)**: Ask ML Precision `0.90`, Recall `0.85`, F1 `0.88`, Brier `0.12` (Rule F1 `0.68`, Brier `0.33`); Bid ML F1 `0.69`, Brier `0.12` (Rule F1 `0.28`).

### 7. Trade-Off Analysis & Scalability Limits
- **Trade-offs**: Benign `normal` spread capture (`fixed_spread` `+$6.27` vs AegisMM `-$8.34`) is traded for tail-risk survival; `Decimal` validation favors exact accounting over float speed; L2 replay omits external L3 queue depth.
- **10× Scale Bottlenecks & Remediation**: At `10000+` events/s multi-symbol, Pydantic/Decimal allocation and book sorting saturate CPU. Remediation: integer tick-array ring-buffer book in Rust/PyO3, zero-copy binary framing, and sharded per-symbol workers.

### 8. AI Assistance Audit Log (Mandatory)
Built using Google Antigravity (Gemini and Claude models). **AI Bug & Fix**: AI initially stored per-unit `_avg_entry_price = cost / qty` in `InventoryTracker`. Hypothesis falsified `realized + unrealized == net_pnl` on two buys totaling `qty=21`, `cost=1087.86`: dividing by `21` produced a repeating base-10 fraction truncated at 28 digits ($10^{-25}$ drift). Fixed by storing exact `_signed_cost_basis` (`realized = cash + basis`, `unrealized = q * M - basis`), restoring exact `Decimal` equality.
