"""
visualization/charts.py — All chart generation functions.

Each function saves an HTML (interactive Plotly) and optional PNG file.
Returns the figure for inline display or chaining.

Charts:
  1. plot_equity_curve       — equity over time with buy-hold comparison
  2. plot_drawdown           — underwater chart
  3. plot_trade_distribution — histogram of trade P&L
  4. plot_rolling_sharpe     — rolling Sharpe ratio over time
  5. plot_monte_carlo        — fan chart of shuffled return simulations
  6. plot_parameter_heatmap  — 2D heatmap of param sweep scores
  7. plot_dashboard          — all-in-one 4-panel figure
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from config import CHARTS_DIR, INITIAL_CAPITAL, MONTE_CARLO_RUNS
from engine.performance import PerformanceMetrics

logger = logging.getLogger(__name__)


# ── Helpers ────────────────────────────────────────────────────────────────────

def _save(fig: go.Figure, name: str, show: bool = False):
    path = CHARTS_DIR / f"{name}.html"
    fig.write_html(str(path))
    logger.info("Chart saved: %s", path)
    if show:
        fig.show()
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# 1. Equity Curve
# ═══════════════════════════════════════════════════════════════════════════════

def plot_equity_curve(
    equity: pd.Series,
    buy_hold_price: Optional[pd.Series] = None,
    title: str = "Equity Curve",
    save_name: str = "equity_curve",
    show: bool = False,
) -> go.Figure:
    """
    Plot strategy equity vs. buy-and-hold baseline.

    Parameters
    ----------
    equity          : strategy portfolio value (USDT)
    buy_hold_price  : underlying asset price (used to construct B&H equity)
    """
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=equity.index, y=equity.values,
        name="Strategy", line=dict(color="#00b4d8", width=2),
    ))

    if buy_hold_price is not None:
        bh = INITIAL_CAPITAL * buy_hold_price / buy_hold_price.iloc[0]
        fig.add_trace(go.Scatter(
            x=bh.index, y=bh.values,
            name="Buy & Hold", line=dict(color="#adb5bd", width=1.5, dash="dash"),
        ))

    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Portfolio Value (USDT)",
        template="plotly_dark",
        legend=dict(orientation="h", y=1.02, x=0),
        hovermode="x unified",
    )
    return _save(fig, save_name, show)


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Drawdown Chart
# ═══════════════════════════════════════════════════════════════════════════════

def plot_drawdown(
    equity: pd.Series,
    title: str = "Drawdown",
    save_name: str = "drawdown",
    show: bool = False,
) -> go.Figure:
    """Underwater (drawdown) chart."""
    roll_max = equity.cummax()
    drawdown = (equity - roll_max) / roll_max * 100

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=drawdown.index, y=drawdown.values,
        fill="tozeroy",
        name="Drawdown %",
        line=dict(color="#e63946", width=1.5),
        fillcolor="rgba(230, 57, 70, 0.2)",
    ))

    max_dd = drawdown.min()
    max_dd_idx = drawdown.idxmin()
    fig.add_annotation(
        x=max_dd_idx, y=max_dd,
        text=f"Max DD: {max_dd:.1f}%",
        showarrow=True, arrowhead=2, arrowcolor="#e63946",
        font=dict(color="#e63946"),
    )

    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Drawdown (%)",
        template="plotly_dark",
        hovermode="x unified",
    )
    return _save(fig, save_name, show)


# ═══════════════════════════════════════════════════════════════════════════════
# 3. Trade Distribution
# ═══════════════════════════════════════════════════════════════════════════════

def plot_trade_distribution(
    trades: pd.DataFrame,
    title: str = "Trade P&L Distribution",
    save_name: str = "trade_distribution",
    show: bool = False,
) -> go.Figure:
    """Histogram of trade P&L with win/loss colouring."""
    if trades.empty or "pnl" not in trades.columns:
        logger.warning("No trades to plot")
        return go.Figure()

    pnl = trades["pnl"].dropna()
    wins = pnl[pnl > 0]
    losses = pnl[pnl <= 0]

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=["P&L Distribution (USDT)", "Cumulative Trade P&L"],
    )

    fig.add_trace(go.Histogram(
        x=wins.values, name="Wins", marker_color="#06d6a0",
        opacity=0.7, nbinsx=30,
    ), row=1, col=1)
    fig.add_trace(go.Histogram(
        x=losses.values, name="Losses", marker_color="#e63946",
        opacity=0.7, nbinsx=30,
    ), row=1, col=1)

    cum_pnl = pnl.cumsum().reset_index(drop=True)
    fig.add_trace(go.Scatter(
        y=cum_pnl.values, name="Cumulative P&L",
        line=dict(color="#00b4d8", width=2),
    ), row=1, col=2)

    win_rate = len(wins) / len(pnl) * 100
    pf = wins.sum() / abs(losses.sum()) if len(losses) > 0 else float("inf")

    fig.update_layout(
        title=f"{title}  |  Win Rate: {win_rate:.1f}%  |  Profit Factor: {pf:.2f}",
        template="plotly_dark",
        barmode="overlay",
    )
    return _save(fig, save_name, show)


# ═══════════════════════════════════════════════════════════════════════════════
# 4. Rolling Sharpe
# ═══════════════════════════════════════════════════════════════════════════════

def plot_rolling_sharpe(
    equity: pd.Series,
    window: int = 252,
    timeframe: str = "1h",
    title: str = "Rolling Sharpe Ratio",
    save_name: str = "rolling_sharpe",
    show: bool = False,
) -> go.Figure:
    """Rolling Sharpe ratio with 1.5 threshold line."""
    perf = PerformanceMetrics(timeframe=timeframe)
    rs = perf.rolling_sharpe(equity, window=window)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=rs.index, y=rs.values,
        name=f"Rolling Sharpe ({window}b)",
        line=dict(color="#ffd166", width=2),
    ))
    fig.add_hline(
        y=1.5, line_dash="dash", line_color="#06d6a0",
        annotation_text="Threshold (1.5)", annotation_position="bottom right",
    )
    fig.add_hline(y=0, line_dash="dot", line_color="#adb5bd")

    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Sharpe Ratio",
        template="plotly_dark",
        hovermode="x unified",
    )
    return _save(fig, save_name, show)


# ═══════════════════════════════════════════════════════════════════════════════
# 5. Monte Carlo
# ═══════════════════════════════════════════════════════════════════════════════

def plot_monte_carlo(
    equity: pd.Series,
    n_sims: int = MONTE_CARLO_RUNS,
    title: str = "Monte Carlo — Return Shuffle",
    save_name: str = "monte_carlo",
    show: bool = False,
) -> go.Figure:
    """
    Monte Carlo fan chart: shuffle trade returns N times and plot
    the distribution of equity curves. Shows 5th/50th/95th percentile.
    """
    returns = equity.pct_change().dropna()
    perf = PerformanceMetrics()
    sims = perf.monte_carlo(returns, n_sims=n_sims, initial_capital=equity.iloc[0])

    p5  = sims.quantile(0.05, axis=1)
    p50 = sims.quantile(0.50, axis=1)
    p95 = sims.quantile(0.95, axis=1)

    idx = list(range(len(p5)))

    fig = go.Figure()

    # Shaded band
    fig.add_trace(go.Scatter(
        x=idx + idx[::-1],
        y=list(p95.values) + list(p5.values[::-1]),
        fill="toself",
        fillcolor="rgba(0, 180, 216, 0.1)",
        line=dict(color="rgba(0,0,0,0)"),
        name="5–95th pct",
        showlegend=True,
    ))

    fig.add_trace(go.Scatter(
        x=idx, y=p50.values,
        name="Median sim",
        line=dict(color="#00b4d8", width=2),
    ))
    fig.add_trace(go.Scatter(
        x=list(range(len(equity))), y=equity.values,
        name="Actual equity",
        line=dict(color="#ffd166", width=2),
    ))

    fig.update_layout(
        title=f"{title}  |  {n_sims:,} simulations",
        xaxis_title="Bars",
        yaxis_title="Portfolio Value (USDT)",
        template="plotly_dark",
    )
    return _save(fig, save_name, show)


# ═══════════════════════════════════════════════════════════════════════════════
# 6. Parameter Heatmap
# ═══════════════════════════════════════════════════════════════════════════════

def plot_parameter_heatmap(
    results_df: pd.DataFrame,
    param_x: str,
    param_y: str,
    metric: str = "score",
    title: str = "Parameter Heatmap",
    save_name: str = "param_heatmap",
    show: bool = False,
) -> go.Figure:
    """
    2D heatmap of metric values over a 2-param grid.

    Parameters
    ----------
    results_df : DataFrame with columns [param_x, param_y, metric]
    param_x    : column name for x-axis parameter
    param_y    : column name for y-axis parameter
    metric     : column to plot as colour
    """
    if results_df.empty or param_x not in results_df or param_y not in results_df:
        logger.warning("Insufficient data for heatmap")
        return go.Figure()

    pivot = results_df.pivot_table(
        values=metric, index=param_y, columns=param_x, aggfunc="mean"
    )

    fig = go.Figure(data=go.Heatmap(
        z=pivot.values,
        x=[str(c) for c in pivot.columns],
        y=[str(r) for r in pivot.index],
        colorscale="RdYlGn",
        colorbar=dict(title=metric),
    ))

    fig.update_layout(
        title=f"{title}  |  {param_x} vs {param_y}",
        xaxis_title=param_x,
        yaxis_title=param_y,
        template="plotly_dark",
    )
    return _save(fig, save_name, show)


# ═══════════════════════════════════════════════════════════════════════════════
# 7. Full Dashboard
# ═══════════════════════════════════════════════════════════════════════════════

def plot_dashboard(
    equity: pd.Series,
    trades: pd.DataFrame,
    buy_hold_price: Optional[pd.Series] = None,
    timeframe: str = "1h",
    strategy_name: str = "Strategy",
    save_name: str = "dashboard",
    show: bool = True,
) -> go.Figure:
    """
    4-panel dashboard:
      [0,0] Equity curve vs buy-hold
      [0,1] Drawdown
      [1,0] Trade P&L distribution
      [1,1] Rolling Sharpe
    """
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=[
            "Equity Curve", "Drawdown",
            "Trade P&L Distribution", "Rolling Sharpe (252b)",
        ],
        vertical_spacing=0.12,
        horizontal_spacing=0.08,
    )

    # ── Equity ─────────────────────────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=equity.index, y=equity.values,
        name="Strategy", line=dict(color="#00b4d8", width=2),
    ), row=1, col=1)

    if buy_hold_price is not None:
        bh = INITIAL_CAPITAL * buy_hold_price / buy_hold_price.iloc[0]
        fig.add_trace(go.Scatter(
            x=bh.index, y=bh.values,
            name="Buy & Hold", line=dict(color="#adb5bd", width=1.5, dash="dash"),
        ), row=1, col=1)

    # ── Drawdown ───────────────────────────────────────────────────────────────
    dd = (equity - equity.cummax()) / equity.cummax() * 100
    fig.add_trace(go.Scatter(
        x=dd.index, y=dd.values,
        fill="tozeroy", name="Drawdown %",
        line=dict(color="#e63946", width=1.5),
        fillcolor="rgba(230,57,70,0.2)",
    ), row=1, col=2)

    # ── Trade histogram ────────────────────────────────────────────────────────
    if not trades.empty and "pnl" in trades.columns:
        pnl = trades["pnl"].dropna()
        wins = pnl[pnl > 0]
        losses = pnl[pnl <= 0]
        fig.add_trace(go.Histogram(
            x=wins.values, name="Wins", marker_color="#06d6a0",
            opacity=0.7, nbinsx=25,
        ), row=2, col=1)
        fig.add_trace(go.Histogram(
            x=losses.values, name="Losses", marker_color="#e63946",
            opacity=0.7, nbinsx=25,
        ), row=2, col=1)

    # ── Rolling Sharpe ─────────────────────────────────────────────────────────
    perf = PerformanceMetrics(timeframe=timeframe)
    rs = perf.rolling_sharpe(equity, window=252)
    fig.add_trace(go.Scatter(
        x=rs.index, y=rs.values,
        name="Rolling Sharpe", line=dict(color="#ffd166", width=2),
    ), row=2, col=2)
    fig.add_hline(y=1.5, line_dash="dash", line_color="#06d6a0", row=2, col=2)
    fig.add_hline(y=0,   line_dash="dot",  line_color="#adb5bd",  row=2, col=2)

    # ── Layout ─────────────────────────────────────────────────────────────────
    n_trades = len(trades) if not trades.empty else 0
    final_eq  = equity.iloc[-1]
    total_ret = (final_eq / INITIAL_CAPITAL - 1) * 100

    fig.update_layout(
        title=dict(
            text=(
                f"{strategy_name}  |  "
                f"Final: ${final_eq:,.0f}  |  "
                f"Return: {total_ret:+.1f}%  |  "
                f"Trades: {n_trades}"
            ),
            font=dict(size=14),
        ),
        template="plotly_dark",
        showlegend=False,
        barmode="overlay",
        height=750,
    )

    return _save(fig, save_name, show)
