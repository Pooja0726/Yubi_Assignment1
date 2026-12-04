import React from "react";
import { PnLHistoryPoint, PriceHistoryPoint } from "./types";

function buildPolyline(
  points: Array<number | null>,
  minVal: number,
  maxVal: number,
  width: number,
  height: number,
  padY: number
): string {
  const n = points.length;
  if (n < 2) return "";
  const span = Math.max(1e-6, maxVal - minVal);
  const usableH = height - 2 * padY;
  const segments: string[] = [];

  points.forEach((val, idx) => {
    if (val === null || !Number.isFinite(val)) return;
    const x = (idx / (n - 1)) * width;
    const y = height - padY - ((val - minVal) / span) * usableH;
    segments.push(`${x.toFixed(1)},${y.toFixed(1)}`);
  });
  return segments.join(" ");
}

export const PriceQuoteChart: React.FC<{ data: PriceHistoryPoint[] }> = ({ data }) => {
  const width = 560;
  const height = 185;
  const padY = 14;

  if (data.length < 2) {
    return <div className="chart-empty">Waiting for live market stream...</div>;
  }

  const allVals: number[] = [];
  data.forEach((d) => {
    allVals.push(d.mid_price, d.microprice);
    if (d.agent_bid !== null) allVals.push(d.agent_bid);
    if (d.agent_ask !== null) allVals.push(d.agent_ask);
  });

  const minV = Math.min(...allVals);
  const maxV = Math.max(...allVals);

  const midLine = buildPolyline(
    data.map((d) => d.mid_price),
    minV,
    maxV,
    width,
    height,
    padY
  );
  const microLine = buildPolyline(
    data.map((d) => d.microprice),
    minV,
    maxV,
    width,
    height,
    padY
  );
  const bidLine = buildPolyline(
    data.map((d) => d.agent_bid),
    minV,
    maxV,
    width,
    height,
    padY
  );
  const askLine = buildPolyline(
    data.map((d) => d.agent_ask),
    minV,
    maxV,
    width,
    height,
    padY
  );

  return (
    <div className="svg-chart-wrap">
      <div className="chart-legend">
        <span>
          <i className="dot dot-mid" /> Mid
        </span>
        <span>
          <i className="dot dot-micro" /> Microprice
        </span>
        <span>
          <i className="dot dot-bid" /> Agent Bid
        </span>
        <span>
          <i className="dot dot-ask" /> Agent Ask
        </span>
        <span className="chart-range">
          [{minV.toFixed(2)} – {maxV.toFixed(2)}]
        </span>
      </div>
      <svg viewBox={`0 0 ${width} ${height}`} className="svg-chart">
        <polyline fill="none" stroke="#22c55e" strokeWidth="1.4" strokeDasharray="3,2" points={bidLine} />
        <polyline fill="none" stroke="#ef4444" strokeWidth="1.4" strokeDasharray="3,2" points={askLine} />
        <polyline fill="none" stroke="#a855f7" strokeWidth="1.3" opacity="0.8" points={microLine} />
        <polyline fill="none" stroke="#38bdf8" strokeWidth="2.0" points={midLine} />
      </svg>
    </div>
  );
};

export const EquityComparisonChart: React.FC<{ data: PnLHistoryPoint[] }> = ({ data }) => {
  const width = 560;
  const height = 185;
  const padY = 14;

  if (data.length < 2) {
    return <div className="chart-empty">Waiting for P&amp;L observations...</div>;
  }

  const allVals: number[] = [0];
  data.forEach((d) => {
    allVals.push(d.aegismm_net_pnl, d.basic_as_net_pnl, d.fixed_net_pnl);
  });
  const minV = Math.min(...allVals);
  const maxV = Math.max(...allVals);
  const span = Math.max(1e-6, maxV - minV);
  const zeroY = height - padY - ((0 - minV) / span) * (height - 2 * padY);

  const aegisLine = buildPolyline(
    data.map((d) => d.aegismm_net_pnl),
    minV,
    maxV,
    width,
    height,
    padY
  );
  const asLine = buildPolyline(
    data.map((d) => d.basic_as_net_pnl),
    minV,
    maxV,
    width,
    height,
    padY
  );
  const fixedLine = buildPolyline(
    data.map((d) => d.fixed_net_pnl),
    minV,
    maxV,
    width,
    height,
    padY
  );

  return (
    <div className="svg-chart-wrap">
      <div className="chart-legend">
        <span>
          <i className="dot dot-aegis" /> AegisMM (C)
        </span>
        <span>
          <i className="dot dot-as" /> Basic AS (B)
        </span>
        <span>
          <i className="dot dot-fixed" /> Fixed Spread (A)
        </span>
        <span className="chart-range">
          [${minV.toFixed(2)} – ${maxV.toFixed(2)}]
        </span>
      </div>
      <svg viewBox={`0 0 ${width} ${height}`} className="svg-chart">
        <line
          x1={0}
          y1={zeroY}
          x2={width}
          y2={zeroY}
          stroke="#334155"
          strokeWidth="1"
          strokeDasharray="4,4"
        />
        <polyline fill="none" stroke="#94a3b8" strokeWidth="1.5" points={fixedLine} />
        <polyline fill="none" stroke="#f59e0b" strokeWidth="1.7" points={asLine} />
        <polyline fill="none" stroke="#10b981" strokeWidth="2.3" points={aegisLine} />
      </svg>
    </div>
  );
};
