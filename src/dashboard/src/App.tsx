import React, { useCallback, useEffect, useRef, useState } from "react";
import { EquityComparisonChart, PriceQuoteChart } from "./Charts";
import { FullStateSnapshot } from "./types";

const SCENARIOS = [
  "normal",
  "bullish",
  "bearish",
  "high_volatility",
  "toxic_order_flow",
  "sudden_crash",
  "sudden_spike",
  "thin_liquidity",
  "delayed_market_data",
  "exchange_interruption",
];

function resolveApiBase(): string {
  const envBase = import.meta.env.VITE_API_BASE as string | undefined;
  if (envBase) return envBase.replace(/\/$/, "");
  return "";
}

function resolveWsUrl(): string {
  const envWs = import.meta.env.VITE_WS_URL as string | undefined;
  if (envWs) return envWs;
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${window.location.host}/ws/live`;
}

function fmt(val: number | null | undefined, digits = 2): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return "—";
  return val.toFixed(digits);
}

function toxBadgeClass(level: string): string {
  if (level === "HIGH") return "badge badge-red";
  if (level === "MEDIUM") return "badge badge-amber";
  return "badge badge-green";
}

export const App: React.FC = () => {
  const [snap, setSnap] = useState<FullStateSnapshot | null>(null);
  const [selectedScenario, setSelectedScenario] = useState<string>("normal");
  const [wsConnected, setWsConnected] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string>("");
  const wsRef = useRef<WebSocket | null>(null);
  const pendingScenarioUntilRef = useRef<number>(0);
  const apiBase = resolveApiBase();

  const fetchFallbackSnapshot = useCallback(async () => {
    try {
      const [market, quotes, inventory, orders, trades, performance, risk, toxicity, comparison] =
        await Promise.all([
          fetch(`${apiBase}/market`).then((r) => r.json()),
          fetch(`${apiBase}/quotes`).then((r) => r.json()),
          fetch(`${apiBase}/inventory`).then((r) => r.json()),
          fetch(`${apiBase}/orders`).then((r) => r.json()),
          fetch(`${apiBase}/trades`).then((r) => r.json()),
          fetch(`${apiBase}/performance`).then((r) => r.json()),
          fetch(`${apiBase}/risk`).then((r) => r.json()),
          fetch(`${apiBase}/toxicity`).then((r) => r.json()),
          fetch(`${apiBase}/comparison`).then((r) => r.json()),
        ]);
      setSnap({
        type: "state_snapshot",
        market,
        quotes,
        inventory,
        orders,
        trades,
        performance,
        risk,
        toxicity,
        comparison,
      });
      if (Date.now() >= pendingScenarioUntilRef.current) {
        setSelectedScenario(market.scenario);
      }
      setErrorMsg("");
    } catch {
      setErrorMsg("Backend API unreachable. Start backend via: python -m aegismm.main serve");
    }
  }, [apiBase]);

  useEffect(() => {
    let active = true;
    let reconnectTimer: number | undefined;

    const connect = () => {
      if (!active) return;
      const ws = new WebSocket(resolveWsUrl());
      wsRef.current = ws;

      ws.onopen = () => {
        if (!active) return;
        setWsConnected(true);
        setErrorMsg("");
      };

      ws.onmessage = (ev) => {
        if (!active) return;
        try {
          const parsed = JSON.parse(ev.data) as FullStateSnapshot;
          if (parsed.type === "state_snapshot") {
            setSnap(parsed);
            if (Date.now() >= pendingScenarioUntilRef.current) {
              setSelectedScenario(parsed.market.scenario);
            }
          }
        } catch {
          // Ignore malformed frame
        }
      };

      ws.onclose = () => {
        if (!active) return;
        setWsConnected(false);
        void fetchFallbackSnapshot();
        reconnectTimer = window.setTimeout(connect, 1500);
      };

      ws.onerror = () => {
        ws.close();
      };
    };

    connect();
    return () => {
      active = false;
      if (reconnectTimer !== undefined) window.clearTimeout(reconnectTimer);
      wsRef.current?.close();
    };
  }, [fetchFallbackSnapshot]);

  const postJson = async (path: string, body: Record<string, unknown>) => {
    try {
      const resp = await fetch(`${apiBase}${path}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (!resp.ok) {
        setErrorMsg(`Control request ${path} returned HTTP ${resp.status}`);
        return;
      }
      const data = (await resp.json()) as { state?: FullStateSnapshot };
      if (data.state && data.state.type === "state_snapshot") {
        setSnap(data.state);
        setSelectedScenario(data.state.market.scenario);
      }
      setErrorMsg("");
    } catch {
      setErrorMsg("Backend server unreachable on port 8000 — check that `aegismm serve` is running.");
    }
  };

  if (!snap) {
    return (
      <div className="app-shell">
        <div className="banner-offline">
          <h2>AegisMM Telemetry Console</h2>
          <p>{errorMsg || "Connecting to live AegisMM FastAPI / WebSocket backend..."}</p>
        </div>
      </div>
    );
  }

  const { market, quotes, inventory, orders, trades, performance, risk, toxicity, comparison } = snap;
  const util = risk.utilization;

  return (
    <div className="app-shell">
      {/* Top Institutional Bar */}
      <header className="topbar">
        <div className="brand">
          <h1>AegisMM — Adversarial Market-Making Engine</h1>
          <span className="mono badge badge-green">{market.symbol}</span>
          <span className={wsConnected ? "badge badge-green" : "badge badge-amber"}>
            {wsConnected ? "WS LIVE" : "POLLING"}
          </span>
          <span className={market.feed_state === "LIVE" ? "badge badge-green" : "badge badge-red"}>
            FEED: {market.feed_state}
          </span>
          {risk.emergency_stopped && <span className="badge badge-red">EMERGENCY STOP</span>}
        </div>

        <div className="controls">
          <label htmlFor="scenario-select">Regime:</label>
          <select
            id="scenario-select"
            value={selectedScenario}
            onChange={(e) => {
              const next = e.target.value;
              setSelectedScenario(next);
              pendingScenarioUntilRef.current = Date.now() + 1500;
              void postJson("/control/scenario", { scenario: next });
            }}
          >
            {SCENARIOS.map((s) => (
              <option key={s} value={s}>
                {s}
              </option>
            ))}
          </select>

          <button
            onClick={() =>
              void postJson("/control/scenario", { paused: !market.simulator_paused })
            }
          >
            {market.simulator_paused ? "Resume Stream" : "Pause Stream"}
          </button>

          <button
            className={risk.emergency_stopped ? "btn-ok" : "btn-danger"}
            onClick={() =>
              void postJson("/control/emergency-stop", {
                active: !risk.emergency_stopped,
                reason: "dashboard_operator",
              })
            }
          >
            {risk.emergency_stopped ? "Clear Emergency Stop" : "Emergency Stop"}
          </button>

          <button onClick={() => void postJson("/control/reset", {})}>Reset Session</button>
        </div>
      </header>

      {errorMsg && (
        <div
          style={{
            background: "#450a0a",
            border: "1px solid #ef4444",
            color: "#fecaca",
            padding: "8px 12px",
            borderRadius: 6,
            marginBottom: 12,
          }}
        >
          {errorMsg}
        </div>
      )}

      {/* Primary KPI Strip */}
      <section className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label">Market Mid / Microprice</div>
          <div className="kpi-value mono">{fmt(market.mid_price, 2)}</div>
          <div className="kpi-sub mono">Micro: {fmt(market.microprice, 4)}</div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">Inside Bid / Ask &amp; Spread</div>
          <div className="kpi-value mono">
            <span className="pos">{fmt(market.best_bid, 2)}</span> /{" "}
            <span className="neg">{fmt(market.best_ask, 2)}</span>
          </div>
          <div className="kpi-sub mono">
            Spread: ${fmt(market.spread, 2)} ({fmt(market.spread_bps, 2)} bps)
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">AegisMM Quotes (Bid | Ask)</div>
          <div className="kpi-value mono">
            <span className="pos">
              {quotes.bid_price !== null ? `${fmt(quotes.bid_price, 2)}×${quotes.bid_quantity}` : "PAUSED"}
            </span>{" "}
            |{" "}
            <span className="neg">
              {quotes.ask_price !== null ? `${fmt(quotes.ask_price, 2)}×${quotes.ask_quantity}` : "PAUSED"}
            </span>
          </div>
          <div className="kpi-sub mono">
            Resv: {fmt(quotes.reservation_price, 2)} | Q-Spread: {fmt(quotes.quote_spread, 2)}
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">Current Inventory</div>
          <div className={`kpi-value mono ${inventory.inventory >= 0 ? "pos" : "neg"}`}>
            {fmt(inventory.inventory, 0)} units
          </div>
          <div className="kpi-sub mono">
            Avg Px: {fmt(inventory.avg_entry_price, 2)} | Open B/S: {inventory.outstanding_buy_qty}/
            {inventory.outstanding_sell_qty}
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">Net P&amp;L (After Fees)</div>
          <div className={`kpi-value mono ${performance.net_pnl >= 0 ? "pos" : "neg"}`}>
            ${fmt(performance.net_pnl, 2)}
          </div>
          <div className="kpi-sub mono">
            Real: ${fmt(performance.realized_pnl, 2)} | Unreal: ${fmt(performance.unrealized_pnl, 2)}
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">Max Drawdown &amp; Fees</div>
          <div className="kpi-value mono neg">${fmt(performance.max_drawdown, 2)}</div>
          <div className="kpi-sub mono">
            Fees: ${fmt(performance.total_fees, 2)} | Fills: {performance.fill_count}
          </div>
        </div>
      </section>

      {/* Live Price/Quote Bands & Multi-Strategy Equity Curves */}
      <section className="grid-2">
        <div className="panel">
          <div className="panel-header">
            <span className="panel-title">Live Market Price, Microprice &amp; Agent Quotes</span>
            <span className="mono">{quotes.reason}</span>
          </div>
          <PriceQuoteChart data={market.price_history} />
        </div>

        <div className="panel">
          <div className="panel-header">
            <span className="panel-title">Live Mark-to-Market Net P&amp;L Comparison</span>
            <span className="mono">{ fmt(performance.events_per_second, 0) } ev/s</span>
          </div>
          <EquityComparisonChart data={performance.pnl_history ?? []} />
        </div>
      </section>

      {/* Microstructure, Toxicity & Risk Limit Utilization */}
      <section className="grid-3">
        {/* Microstructure Indicators */}
        <div className="panel">
          <div className="panel-header">
            <span className="panel-title">Market Microstructure</span>
            <span className="mono">Age: {market.data_age_ms} ms</span>
          </div>

          {[
            { label: "Order-Book Imbalance (OBI)", val: market.order_book_imbalance },
            { label: "Trade Flow Imbalance (TFI)", val: market.trade_flow_imbalance },
            { label: "Normalized OFI", val: market.normalized_ofi },
          ].map((m) => {
            const pct = Math.min(100, Math.max(0, (m.val + 1) * 50));
            return (
              <div className="meter-row" key={m.label}>
                <div className="meter-head">
                  <span>{m.label}</span>
                  <span className={`mono ${m.val >= 0 ? "pos" : "neg"}`}>{fmt(m.val, 3)}</span>
                </div>
                <div className="meter-track">
                  <div
                    className="meter-fill"
                    style={{
                      width: `${pct}%`,
                      background: m.val >= 0 ? "#10b981" : "#ef4444",
                    }}
                  />
                </div>
              </div>
            );
          })}

          <div className="meter-head" style={{ marginTop: 10 }}>
            <span>Realized Vol (per √s)</span>
            <span className="mono">{fmt(market.realized_volatility * 100, 4)}%</span>
          </div>
          <div className="meter-head">
            <span>Price Vol ($/√s)</span>
            <span className="mono">${fmt(market.price_volatility, 4)}</span>
          </div>
          <div className="meter-head">
            <span>Log Momentum</span>
            <span className="mono">{fmt(market.momentum * 10000, 2)} bps</span>
          </div>
        </div>

        {/* Asymmetric Toxicity Panel */}
        <div className="panel">
          <div className="panel-header">
            <span className="panel-title">Toxic Order Flow Detection</span>
            <span className={toxBadgeClass(toxicity.overall_level)}>
              {toxicity.overall_level} ({fmt(toxicity.overall_score, 2)})
            </span>
          </div>

          {[
            { label: "Bid-Side Toxicity (Sell Pressure)", side: toxicity.bid_toxicity },
            { label: "Ask-Side Toxicity (Buy Pressure)", side: toxicity.ask_toxicity },
          ].map(({ label, side }) => (
            <div className="meter-row" key={label}>
              <div className="meter-head">
                <span>{label}</span>
                <span>
                  <span className={toxBadgeClass(side.level)}>{side.level}</span>{" "}
                  <span className="mono">{fmt(side.score, 2)}</span>
                </span>
              </div>
              <div className="meter-track">
                <div
                  className="meter-fill"
                  style={{
                    width: `${Math.min(100, side.score * 100)}%`,
                    background:
                      side.level === "HIGH"
                        ? "#ef4444"
                        : side.level === "MEDIUM"
                        ? "#f59e0b"
                        : "#10b981",
                  }}
                />
              </div>
              <div className="kpi-sub mono" style={{ marginTop: 2 }}>
                Spread ×{fmt(side.spread_multiplier, 2)} | Size ×{fmt(side.size_multiplier, 2)} |{" "}
                {side.pause_quoting ? "QUOTING PAUSED" : "ACTIVE"}
              </div>
            </div>
          ))}

          <div className="meter-head" style={{ marginTop: 10 }}>
            <span>Primary Markout (bps)</span>
            <span
              className={`mono ${
                performance.adverse_selection_markout_bps >= 0 ? "pos" : "neg"
              }`}
            >
              {fmt(performance.adverse_selection_markout_bps, 2)} bps
            </span>
          </div>
          <div className="meter-head">
            <span>Adverse Fill Ratio</span>
            <span className="mono">{fmt(performance.adverse_fill_ratio * 100, 1)}%</span>
          </div>
        </div>

        {/* Risk Limit Utilization */}
        <div className="panel">
          <div className="panel-header">
            <span className="panel-title">Independent Risk Limit Utilization</span>
            <span className="mono">Vetoes: {orders.risk_vetoes}</span>
          </div>

          {[
            {
              label: `Long Exposure (max ${risk.limits.max_long_inventory})`,
              u: util.long_exposure_utilization,
            },
            {
              label: `Short Exposure (max ${risk.limits.max_short_inventory})`,
              u: util.short_exposure_utilization,
            },
            {
              label: `Outstanding Orders (max ${risk.limits.max_outstanding_order_qty})`,
              u: util.outstanding_qty_utilization,
            },
            {
              label: `Notional Exposure ($${risk.limits.max_notional_exposure})`,
              u: util.notional_utilization,
            },
            {
              label: `Open Order Slots (max ${risk.limits.max_open_orders})`,
              u: util.open_orders_utilization,
            },
          ].map((item) => {
            const pct = Math.min(100, Math.max(0, item.u * 100));
            const color = pct > 80 ? "#ef4444" : pct > 50 ? "#f59e0b" : "#38bdf8";
            return (
              <div className="meter-row" key={item.label}>
                <div className="meter-head">
                  <span>{item.label}</span>
                  <span className="mono">{fmt(pct, 1)}%</span>
                </div>
                <div className="meter-track">
                  <div className="meter-fill" style={{ width: `${pct}%`, background: color }} />
                </div>
              </div>
            );
          })}
        </div>
      </section>

      {/* L2 Order Book, Open Orders & Recent Executions */}
      <section className="grid-3">
        <div className="panel">
          <div className="panel-header">
            <span className="panel-title">L2 Order Book Depth</span>
          </div>
          <div className="book-cols">
            <table>
              <thead>
                <tr>
                  <th>Bid Qty</th>
                  <th>Bid Px</th>
                </tr>
              </thead>
              <tbody>
                {market.bids.map((b, idx) => (
                  <tr key={idx}>
                    <td className="mono">{fmt(b.quantity, 0)}</td>
                    <td className="mono pos">{fmt(b.price, 2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <table>
              <thead>
                <tr>
                  <th>Ask Px</th>
                  <th>Ask Qty</th>
                </tr>
              </thead>
              <tbody>
                {market.asks.map((a, idx) => (
                  <tr key={idx}>
                    <td className="mono neg">{fmt(a.price, 2)}</td>
                    <td className="mono">{fmt(a.quantity, 0)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="panel">
          <div className="panel-header">
            <span className="panel-title">Agent Open Orders ({orders.open_orders.length})</span>
            <span className="mono">
              Sub: {orders.orders_submitted} | Canc: {orders.orders_cancelled}
            </span>
          </div>
          <table>
            <thead>
              <tr>
                <th>ID</th>
                <th>Side</th>
                <th>Price</th>
                <th>Rem / Qty</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {orders.open_orders.length === 0 ? (
                <tr>
                  <td colSpan={5} style={{ color: "#94a3b8", textAlign: "center" }}>
                    No resting open orders
                  </td>
                </tr>
              ) : (
                orders.open_orders.map((o) => (
                  <tr key={o.order_id}>
                    <td className="mono">{o.order_id}</td>
                    <td className={o.side === "BUY" ? "pos" : "neg"}>{o.side}</td>
                    <td className="mono">{fmt(o.price, 2)}</td>
                    <td className="mono">
                      {o.remaining_quantity} / {o.quantity}
                    </td>
                    <td>{o.status}</td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>

        <div className="panel">
          <div className="panel-header">
            <span className="panel-title">Recent Executions ({trades.count})</span>
          </div>
          <table>
            <thead>
              <tr>
                <th>Exec ID</th>
                <th>Side</th>
                <th>Price</th>
                <th>Qty</th>
                <th>Fee</th>
              </tr>
            </thead>
            <tbody>
              {trades.recent_trades.length === 0 ? (
                <tr>
                  <td colSpan={5} style={{ color: "#94a3b8", textAlign: "center" }}>
                    No executions yet
                  </td>
                </tr>
              ) : (
                trades.recent_trades.slice(0, 8).map((t) => (
                  <tr key={t.execution_id}>
                    <td className="mono">{t.execution_id}</td>
                    <td className={t.side === "BUY" ? "pos" : "neg"}>{t.side}</td>
                    <td className="mono">{fmt(t.fill_price, 2)}</td>
                    <td className="mono">{t.fill_quantity}</td>
                    <td className="mono">${fmt(t.fee, 3)}</td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </section>

      {/* Head-to-Head Strategy Performance Comparison */}
      <section className="panel">
        <div className="panel-header">
          <span className="panel-title">
            Live Strategy Performance Comparison (Identical Event Stream — Regime: {comparison.scenario})
          </span>
        </div>
        <div style={{ overflowX: "auto" }}>
          <table>
            <thead>
              <tr>
                <th>Strategy</th>
                <th>Net P&amp;L</th>
                <th>Realized</th>
                <th>Unrealized</th>
                <th>Fees</th>
                <th>Sharpe (1h)</th>
                <th>Max DD</th>
                <th>Fills (Rate)</th>
                <th>Max Inv</th>
                <th>Inv Var</th>
                <th>Markout (bps)</th>
                <th>Spread (bps)</th>
                <th>p99 Lat (µs)</th>
              </tr>
            </thead>
            <tbody>
              {comparison.strategies.map((s) => (
                <tr
                  key={s.agent_name}
                  className={s.agent_name === "aegismm_adaptive" ? "highlight-row" : ""}
                >
                  <td className="mono" style={{ fontWeight: 600 }}>
                    {s.agent_name}
                  </td>
                  <td className={`mono ${s.net_pnl >= 0 ? "pos" : "neg"}`}>
                    ${fmt(s.net_pnl, 2)}
                  </td>
                  <td className="mono">${fmt(s.realized_pnl, 2)}</td>
                  <td className="mono">${fmt(s.unrealized_pnl, 2)}</td>
                  <td className="mono">${fmt(s.total_fees, 2)}</td>
                  <td className="mono">{fmt(s.sharpe_ratio, 2)}</td>
                  <td className="mono neg">${fmt(s.max_drawdown, 2)}</td>
                  <td className="mono">
                    {s.fill_count} ({fmt(s.fill_rate * 100, 1)}%)
                  </td>
                  <td className="mono">{fmt(s.max_inventory, 0)}</td>
                  <td className="mono">{fmt(s.inventory_variance, 1)}</td>
                  <td className={`mono ${s.adverse_selection_markout_bps >= 0 ? "pos" : "neg"}`}>
                    {fmt(s.adverse_selection_markout_bps, 2)}
                  </td>
                  <td className="mono">{fmt(s.mean_quote_spread_bps, 2)}</td>
                  <td className="mono">{fmt(s.event_latency_p99_us, 0)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};
