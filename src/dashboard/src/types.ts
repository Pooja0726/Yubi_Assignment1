export interface BookLevel {
  price: number;
  quantity: number;
}

export interface PriceHistoryPoint {
  timestamp_ms: number;
  mid_price: number;
  microprice: number;
  best_bid: number;
  best_ask: number;
  agent_bid: number | null;
  agent_ask: number | null;
}

export interface PnLHistoryPoint {
  timestamp_ms: number;
  aegismm_net_pnl: number;
  basic_as_net_pnl: number;
  fixed_net_pnl: number;
}

export interface MarketSnapshot {
  symbol: string;
  scenario: string;
  simulator_paused: boolean;
  feed_state: string;
  exchange_connected: boolean;
  best_bid: number | null;
  best_ask: number | null;
  best_bid_qty: number;
  best_ask_qty: number;
  mid_price: number | null;
  spread: number | null;
  spread_bps: number;
  microprice: number | null;
  order_book_imbalance: number;
  momentum: number;
  realized_volatility: number;
  price_volatility: number;
  trade_flow_imbalance: number;
  order_flow_imbalance: number;
  normalized_ofi: number;
  data_age_ms: number;
  bids: BookLevel[];
  asks: BookLevel[];
  price_history: PriceHistoryPoint[];
}

export interface QuotesSnapshot {
  timestamp_ms?: number;
  symbol: string;
  fair_price: number | null;
  reservation_price: number | null;
  half_spread: number | null;
  bid_price: number | null;
  bid_quantity: number;
  ask_price: number | null;
  ask_quantity: number;
  quote_spread: number | null;
  cancel_bid: boolean;
  cancel_ask: boolean;
  reason: string;
}

export interface InventorySnapshot {
  symbol: string;
  inventory: number;
  cash: number;
  avg_entry_price: number;
  realized_pnl: number;
  total_fees: number;
  outstanding_buy_qty: number;
  outstanding_sell_qty: number;
  max_long_exposure: number;
  max_short_exposure: number;
  open_order_count: number;
  processed_execution_count: number;
}

export interface OpenOrderItem {
  order_id: string;
  client_order_id: string;
  side: "BUY" | "SELL";
  price: number;
  quantity: number;
  filled_quantity: number;
  remaining_quantity: number;
  status: string;
  updated_timestamp_ms: number;
}

export interface OrdersSnapshot {
  open_orders: OpenOrderItem[];
  orders_submitted: number;
  orders_rejected: number;
  orders_cancelled: number;
  risk_vetoes: number;
}

export interface TradeItem {
  execution_id: string;
  order_id: string;
  side: "BUY" | "SELL";
  fill_price: number;
  fill_quantity: number;
  fee: number;
  is_maker: boolean;
  timestamp_ms: number;
}

export interface TradesSnapshot {
  count: number;
  recent_trades: TradeItem[];
}

export interface StrategyMetrics {
  agent_name: string;
  scenario: string;
  seed: number;
  gross_realized_pnl: number;
  realized_pnl: number;
  unrealized_pnl: number;
  total_fees: number;
  net_pnl: number;
  sharpe_ratio: number;
  max_drawdown: number;
  orders_submitted: number;
  orders_rejected: number;
  orders_cancelled: number;
  risk_vetoes: number;
  fill_count: number;
  fill_rate: number;
  filled_quantity_ratio: number;
  order_rejection_rate: number;
  final_inventory: number;
  average_inventory: number;
  average_abs_inventory: number;
  max_inventory: number;
  inventory_variance: number;
  adverse_selection_markout_per_unit: number;
  adverse_selection_markout_bps: number;
  adverse_fill_ratio: number;
  mean_quote_spread: number;
  mean_quote_spread_bps: number;
  events_processed: number;
  events_per_second: number;
  event_latency_p50_us: number;
  event_latency_p95_us: number;
  event_latency_p99_us: number;
  quote_latency_p99_us: number;
  pnl_history?: PnLHistoryPoint[];
}

export interface SideToxicity {
  score: number;
  level: "LOW" | "MEDIUM" | "HIGH";
  spread_multiplier: number;
  size_multiplier: number;
  pause_quoting: boolean;
}

export interface ToxicitySnapshot {
  overall_score: number;
  overall_level: "LOW" | "MEDIUM" | "HIGH";
  bid_toxicity: SideToxicity;
  ask_toxicity: SideToxicity;
  components: Record<string, number>;
  markouts_by_horizon_ms: Record<string, Record<string, number>>;
}

export interface RiskSnapshot {
  emergency_stopped: boolean;
  emergency_reason: string;
  limits: {
    max_long_inventory: number;
    max_short_inventory: number;
    max_order_qty: number;
    max_outstanding_order_qty: number;
    max_notional_exposure: number;
    max_daily_loss: number;
    max_open_orders: number;
  };
  utilization: {
    long_exposure_utilization: number;
    short_exposure_utilization: number;
    outstanding_qty_utilization: number;
    notional_utilization: number;
    open_orders_utilization: number;
    emergency_stopped: number;
  };
  recent_audit: Array<{
    timestamp_ms: number;
    action: string;
    decision: string;
    side: string | null;
    requested_qty: string | null;
    approved_qty: string | null;
    reasons: string[];
  }>;
}

export interface ComparisonSnapshot {
  scenario: string;
  strategies: StrategyMetrics[];
}

export interface FullStateSnapshot {
  type: "state_snapshot";
  market: MarketSnapshot;
  quotes: QuotesSnapshot;
  inventory: InventorySnapshot;
  orders: OrdersSnapshot;
  trades: TradesSnapshot;
  performance: StrategyMetrics;
  risk: RiskSnapshot;
  toxicity: ToxicitySnapshot;
  comparison: ComparisonSnapshot;
}
