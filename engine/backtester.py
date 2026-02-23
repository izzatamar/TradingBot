"""
engine/backtester.py — Core futures backtester.

Design principles:
  - No look-ahead bias: signals shift by 1 bar before execution.
  - Execution at the OPEN of the bar following the signal.
  - Intrabar stop loss / take profit / trailing stop using bar high/low.
  - Funding fees charged at 00:00, 08:00, 16:00 UTC (or every N bars).
  - Liquidation detection: mark-to-market equity vs maintenance margin.
  - Correct futures P&L: linear (USDT-M) contracts.
  - Walk-forward validation built in.

Usage:
    config = BacktestConfig(leverage=3, stop_loss_pct=0.02)
    bt = Backtester(config)
    result = bt.run(data, signals)
    wf_result = bt.walk_forward(data, strategy, params)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd

from config import (
    INITIAL_CAPITAL,
    DEFAULT_LEVERAGE,
    TAKER_FEE,
    SLIPPAGE_BPS,
    FUNDING_RATE_DEFAULT,
    DEFAULT_STOP_LOSS,
    DEFAULT_TAKE_PROFIT,
    DEFAULT_TRAILING_STOP,
    MAINTENANCE_MARGIN,
    WF_N_SPLITS,
    WF_TRAIN_RATIO,
    DEFAULT_TIMEFRAME,
)
from .fees import FeeModel
from .performance import PerformanceMetrics, Metrics

logger = logging.getLogger(__name__)


# ── Configuration dataclass ────────────────────────────────────────────────────

@dataclass
class BacktestConfig:
    initial_capital:  float = INITIAL_CAPITAL
    leverage:         float = DEFAULT_LEVERAGE
    position_fraction:float = 0.50        # fraction of margin used per trade (50% = conservative)
    taker_fee:        float = TAKER_FEE
    slippage_bps:     float = SLIPPAGE_BPS
    funding_rate:     float = FUNDING_RATE_DEFAULT
    stop_loss_pct:    Optional[float] = DEFAULT_STOP_LOSS
    take_profit_pct:  Optional[float] = DEFAULT_TAKE_PROFIT
    trailing_stop_pct:Optional[float] = DEFAULT_TRAILING_STOP
    maintenance_margin:float = MAINTENANCE_MARGIN
    timeframe:        str   = DEFAULT_TIMEFRAME
    allow_short:      bool  = True


# ── Result dataclass ───────────────────────────────────────────────────────────

@dataclass
class BacktestResult:
    equity:     pd.Series            = field(default_factory=pd.Series)
    positions:  pd.Series            = field(default_factory=pd.Series)
    returns:    pd.Series            = field(default_factory=pd.Series)
    drawdown:   pd.Series            = field(default_factory=pd.Series)
    trades:     pd.DataFrame         = field(default_factory=pd.DataFrame)
    metrics:    Metrics              = field(default_factory=Metrics)
    config:     BacktestConfig       = field(default_factory=BacktestConfig)

    @property
    def n_trades(self) -> int:
        return len(self.trades)


# ── Walk-forward result ────────────────────────────────────────────────────────

@dataclass
class WalkForwardResult:
    oos_equity:    pd.Series     = field(default_factory=pd.Series)
    oos_trades:    pd.DataFrame  = field(default_factory=pd.DataFrame)
    metrics:       Metrics       = field(default_factory=Metrics)
    window_metrics: list[Metrics]= field(default_factory=list)
    best_params:   list[dict]    = field(default_factory=list)


# ═══════════════════════════════════════════════════════════════════════════════
# Backtester
# ═══════════════════════════════════════════════════════════════════════════════

class Backtester:
    """
    Bar-by-bar futures backtester.

    The simulation loop processes every bar:
      1. Check if an open position hits SL/TP/trailing stop.
      2. If signal changed, exit current position and open new one.
      3. Apply funding fee at designated bars.
      4. Record equity.
    """

    def __init__(self, config: Optional[BacktestConfig] = None):
        self.config = config or BacktestConfig()
        self.fee_model = FeeModel(
            taker_fee=self.config.taker_fee,
            slippage_bps=self.config.slippage_bps,
            funding_rate=self.config.funding_rate,
            timeframe=self.config.timeframe,
        )
        self.perf = PerformanceMetrics(timeframe=self.config.timeframe)

    # ── Main run ───────────────────────────────────────────────────────────────

    def run(self, data: pd.DataFrame, signals: pd.Series) -> BacktestResult:
        """
        Run a single backtest.

        Parameters
        ----------
        data    : OHLCV DataFrame with DatetimeIndex
        signals : Series of {-1, 0, 1} aligned to data.index

        Returns
        -------
        BacktestResult
        """
        if data.empty or signals.empty:
            return BacktestResult(config=self.config)

        # ── Align and shift signals (execute at NEXT bar open) ─────────────────
        signals = signals.reindex(data.index).fillna(0).astype(int)
        exec_signals = signals.shift(1).fillna(0).astype(int)

        cfg = self.config
        fund_mask = self.fee_model.funding_mask(data.index)

        # ── Arrays (pre-allocate for speed) ───────────────────────────────────
        n = len(data)
        equity_arr = np.zeros(n)
        pos_arr = np.zeros(n, dtype=int)

        opens  = data["open"].values
        highs  = data["high"].values
        lows   = data["low"].values
        closes = data["close"].values
        fund_m = fund_mask.values

        # ── State variables ────────────────────────────────────────────────────
        equity = cfg.initial_capital
        cur_pos = 0          # current position direction
        entry_price = 0.0    # price at which we entered
        entry_bar = -1
        trail_high = 0.0     # highest price since long entry
        trail_low = 1e18     # lowest price since short entry
        trades = []          # list of trade dicts

        round_trip_cost = 2 * (cfg.taker_fee + cfg.slippage_bps / 10_000)
        maint = cfg.maintenance_margin

        for i in range(n):
            op = opens[i]
            hi = highs[i]
            lo = lows[i]

            # ── Check intrabar stops for open position ─────────────────────────
            if cur_pos != 0:
                exited, exit_price, exit_reason = self._check_stops(
                    cur_pos, entry_price, hi, lo,
                    cfg.stop_loss_pct, cfg.take_profit_pct, cfg.trailing_stop_pct,
                    trail_high, trail_low,
                )
                if exited:
                    trade_pnl = self._pnl(
                        cur_pos, entry_price, exit_price,
                        equity, cfg.position_fraction, cfg.leverage,
                        cfg.taker_fee, cfg.slippage_bps,
                    )
                    equity += trade_pnl
                    trades.append({
                        "entry_bar": entry_bar,
                        "exit_bar": i,
                        "direction": cur_pos,
                        "entry_price": entry_price,
                        "exit_price": exit_price,
                        "exit_reason": exit_reason,
                        "pnl": trade_pnl,
                        "duration_bars": i - entry_bar,
                        "return_pct": trade_pnl / (equity - trade_pnl + 1e-10),
                    })
                    cur_pos = 0
                    entry_price = 0.0

            # ── Update trailing values ─────────────────────────────────────────
            if cur_pos == 1:
                trail_high = max(trail_high, hi)
            elif cur_pos == -1:
                trail_low = min(trail_low, lo)

            # ── Check liquidation ──────────────────────────────────────────────
            if cur_pos != 0 and equity > 0:
                notional = equity * cfg.position_fraction * cfg.leverage
                margin_used = notional / cfg.leverage
                pnl_unrealised = cur_pos * (closes[i] - entry_price) / entry_price * notional
                avail_margin = margin_used + pnl_unrealised

                if avail_margin / margin_used < maint:
                    # Liquidation: lose entire margin
                    liq_loss = -margin_used
                    equity += liq_loss
                    trades.append({
                        "entry_bar": entry_bar,
                        "exit_bar": i,
                        "direction": cur_pos,
                        "entry_price": entry_price,
                        "exit_price": closes[i],
                        "exit_reason": "liquidation",
                        "pnl": liq_loss,
                        "duration_bars": i - entry_bar,
                        "return_pct": -1.0,
                    })
                    cur_pos = 0
                    entry_price = 0.0
                    logger.debug("Liquidated at bar %d, equity=%.2f", i, equity)

            # ── Process new signal ─────────────────────────────────────────────
            new_sig = int(exec_signals.iloc[i])

            if not cfg.allow_short and new_sig == -1:
                new_sig = 0

            if new_sig != cur_pos:
                # Exit existing position (if any)
                if cur_pos != 0:
                    trade_pnl = self._pnl(
                        cur_pos, entry_price, op,
                        equity, cfg.position_fraction, cfg.leverage,
                        cfg.taker_fee, cfg.slippage_bps,
                    )
                    equity += trade_pnl
                    trades.append({
                        "entry_bar": entry_bar,
                        "exit_bar": i,
                        "direction": cur_pos,
                        "entry_price": entry_price,
                        "exit_price": op,
                        "exit_reason": "signal",
                        "pnl": trade_pnl,
                        "duration_bars": i - entry_bar,
                        "return_pct": trade_pnl / (equity - trade_pnl + 1e-10),
                    })

                # Enter new position
                if new_sig != 0:
                    # Apply entry fee
                    notional = equity * cfg.position_fraction * cfg.leverage
                    entry_fee = notional * (cfg.taker_fee + cfg.slippage_bps / 10_000)
                    equity -= entry_fee

                    cur_pos = new_sig
                    entry_price = op
                    entry_bar = i
                    trail_high = hi
                    trail_low = lo
                else:
                    cur_pos = 0
                    entry_price = 0.0

            # ── Funding fee ────────────────────────────────────────────────────
            if cur_pos != 0 and fund_m[i] and equity > 0:
                notional = equity * cfg.position_fraction * cfg.leverage
                funding = notional * cfg.funding_rate
                equity -= max(funding, 0)   # cost is always positive

            # ── Safety: equity floor ───────────────────────────────────────────
            equity = max(equity, 0.0)

            equity_arr[i] = equity
            pos_arr[i] = cur_pos

        # ── Build result ───────────────────────────────────────────────────────
        equity_series = pd.Series(equity_arr, index=data.index)
        pos_series = pd.Series(pos_arr, index=data.index)
        returns_series = equity_series.pct_change().fillna(0)
        dd_series = self.perf.drawdown_series(equity_series)

        trades_df = pd.DataFrame(trades) if trades else pd.DataFrame(
            columns=["entry_bar", "exit_bar", "direction",
                     "entry_price", "exit_price", "exit_reason",
                     "pnl", "duration_bars", "return_pct"]
        )

        metrics = self.perf.calculate(equity_series, trades_df, pos_series)

        return BacktestResult(
            equity=equity_series,
            positions=pos_series,
            returns=returns_series,
            drawdown=dd_series,
            trades=trades_df,
            metrics=metrics,
            config=self.config,
        )

    # ── Walk-forward validation ────────────────────────────────────────────────

    def walk_forward(
        self,
        data: pd.DataFrame,
        strategy,
        params: dict,
        n_splits: int = WF_N_SPLITS,
        train_ratio: float = WF_TRAIN_RATIO,
    ) -> WalkForwardResult:
        """
        Walk-forward out-of-sample validation.

        Splits data into n_splits windows. Each window has a training
        portion (train_ratio) and a test portion (1-train_ratio).
        Signals are generated on the test portion using the given params,
        and backtested. Returns combined OOS equity curve and metrics.
        """
        n = len(data)
        window_size = n // n_splits
        oos_equities = []
        oos_trades = []
        window_metrics = []

        for i in range(n_splits):
            win_start = i * window_size
            win_end = win_start + window_size if i < n_splits - 1 else n
            train_end = win_start + int((win_end - win_start) * train_ratio)

            # Test data only — but we include enough history for indicator warmup
            # so we feed the full window to generate_signals, then backtest only OOS
            full_window = data.iloc[win_start:win_end]
            test_data = data.iloc[train_end:win_end]

            if len(test_data) < 50:
                continue

            # Generate signals on full window (indicators need warmup)
            signals_full = strategy.generate_signals(full_window, params)
            # Extract OOS portion
            signals_oos = signals_full.loc[test_data.index]

            result = self.run(test_data, signals_oos)
            if len(result.equity) == 0:
                continue

            # Normalise equity to start at 1 for combining
            norm_eq = result.equity / result.equity.iloc[0]
            oos_equities.append(norm_eq)
            if not result.trades.empty:
                oos_trades.append(result.trades)
            window_metrics.append(result.metrics)

        if not oos_equities:
            return WalkForwardResult()

        # Chain OOS equity curves
        chained = [oos_equities[0] * self.config.initial_capital]
        for eq in oos_equities[1:]:
            last_val = chained[-1].iloc[-1]
            chained.append(eq * last_val)

        combined_equity = pd.concat(chained)
        combined_trades = pd.concat(oos_trades) if oos_trades else pd.DataFrame()

        metrics = self.perf.calculate(combined_equity, combined_trades)

        return WalkForwardResult(
            oos_equity=combined_equity,
            oos_trades=combined_trades,
            metrics=metrics,
            window_metrics=window_metrics,
        )

    # ── Helpers ────────────────────────────────────────────────────────────────

    @staticmethod
    def _check_stops(
        direction: int,
        entry_price: float,
        bar_high: float,
        bar_low: float,
        sl_pct: Optional[float],
        tp_pct: Optional[float],
        trail_pct: Optional[float],
        trail_high: float,
        trail_low: float,
    ) -> tuple[bool, float, str]:
        """
        Check if any exit condition triggered intrabar.

        Returns (exited: bool, exit_price: float, reason: str)
        """
        if direction == 1:  # Long
            sl_price  = entry_price * (1 - sl_pct)    if sl_pct  else -np.inf
            tp_price  = entry_price * (1 + tp_pct)    if tp_pct  else  np.inf
            trail_sl  = trail_high  * (1 - trail_pct) if trail_pct else -np.inf

            worst_sl  = max(sl_price, trail_sl)

            if bar_low <= worst_sl:
                return True, worst_sl, "trailing_stop" if trail_sl > sl_price else "stop_loss"
            if bar_high >= tp_price:
                return True, tp_price, "take_profit"

        elif direction == -1:  # Short
            sl_price  = entry_price * (1 + sl_pct)    if sl_pct  else  np.inf
            tp_price  = entry_price * (1 - tp_pct)    if tp_pct  else -np.inf
            trail_sl  = trail_low   * (1 + trail_pct) if trail_pct else  np.inf

            best_sl   = min(sl_price, trail_sl)

            if bar_high >= best_sl:
                return True, best_sl, "trailing_stop" if trail_sl < sl_price else "stop_loss"
            if bar_low <= tp_price:
                return True, tp_price, "take_profit"

        return False, 0.0, ""

    @staticmethod
    def _pnl(
        direction: int,
        entry_price: float,
        exit_price: float,
        equity: float,
        position_fraction: float,
        leverage: float,
        taker_fee: float,
        slippage_bps: float,
    ) -> float:
        """
        Calculate realised P&L for a closed trade (USDT-M linear futures).

        P&L = direction * (exit - entry) / entry * notional - exit_fee
        """
        notional = equity * position_fraction * leverage
        raw_pnl = direction * (exit_price - entry_price) / entry_price * notional
        exit_fee = notional * (taker_fee + slippage_bps / 10_000)
        return raw_pnl - exit_fee
