"""
engine/performance.py — Performance metrics calculation.

Computes all standard quantitative finance metrics from an equity curve
and optional trade list.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, asdict, field
from typing import Optional

import numpy as np
import pandas as pd

from config import SCORE_SHARPE_W, SCORE_CAGR_W, SCORE_DRAWDOWN_W, SCORE_PF_W

# Annualisation factor per timeframe (bars per year)
BARS_PER_YEAR = {
    "1m": 525_960,
    "5m": 105_192,
    "15m": 35_064,
    "1h": 8_760,
    "4h": 2_190,
    "1d": 365,
}
RISK_FREE_RATE = 0.05   # 5% annual (T-bill proxy)


@dataclass
class Metrics:
    """All performance metrics for one backtest run."""

    sharpe:        float = 0.0
    sortino:       float = 0.0
    cagr:          float = 0.0
    max_drawdown:  float = 0.0
    win_rate:      float = 0.0
    profit_factor: float = 0.0
    n_trades:      int   = 0
    exposure:      float = 0.0   # fraction of bars in market
    avg_trade_dur: float = 0.0   # mean trade duration in bars
    avg_win:       float = 0.0
    avg_loss:      float = 0.0
    best_trade:    float = 0.0
    worst_trade:   float = 0.0
    calmar:        float = 0.0
    score:         float = 0.0   # composite score for leaderboard

    # Pass / fail anti-overfitting filters
    passes_filters: bool = True
    reject_reason:  str  = ""

    def to_dict(self) -> dict:
        return asdict(self)


class PerformanceMetrics:
    """
    Calculate performance metrics from equity curve and trade records.

    Parameters
    ----------
    timeframe : str — used to determine annualisation factor
    """

    def __init__(self, timeframe: str = "1h"):
        self.ann_factor = BARS_PER_YEAR.get(timeframe, 8_760)
        self.rfr_per_bar = (1 + RISK_FREE_RATE) ** (1 / self.ann_factor) - 1

    # ── Main entry point ───────────────────────────────────────────────────────

    def calculate(
        self,
        equity: pd.Series,
        trades: Optional[pd.DataFrame] = None,
        positions: Optional[pd.Series] = None,
    ) -> Metrics:
        """
        Compute all metrics.

        Parameters
        ----------
        equity    : portfolio value over time (USDT)
        trades    : DataFrame with columns [pnl, duration_bars, ...]
        positions : Series with values -1, 0, 1
        """
        m = Metrics()

        if equity is None or len(equity) < 2:
            m.passes_filters = False
            m.reject_reason = "insufficient_data"
            return m

        returns = equity.pct_change().dropna()

        m.sharpe        = self._sharpe(returns)
        m.sortino       = self._sortino(returns)
        m.cagr          = self._cagr(equity)
        m.max_drawdown  = self._max_drawdown(equity)
        m.calmar        = m.cagr / abs(m.max_drawdown) if m.max_drawdown != 0 else 0.0

        if trades is not None and len(trades) > 0:
            m = self._trade_stats(m, trades)

        if positions is not None:
            m.exposure = (positions.abs() > 0).mean()

        m.score = self._composite_score(m)
        m = self._apply_filters(m)

        return m

    # ── Individual metrics ────────────────────────────────────────────────────

    def _sharpe(self, returns: pd.Series) -> float:
        excess = returns - self.rfr_per_bar
        std = excess.std()
        if std == 0 or np.isnan(std):
            return 0.0
        sr = excess.mean() / std * np.sqrt(self.ann_factor)
        return float(np.clip(sr, -10, 20))

    def _sortino(self, returns: pd.Series) -> float:
        excess = returns - self.rfr_per_bar
        downside = excess[excess < 0]
        if len(downside) == 0:
            return 10.0   # no losing bars
        downside_std = np.sqrt((downside ** 2).mean())
        if downside_std == 0:
            return 0.0
        sr = excess.mean() / downside_std * np.sqrt(self.ann_factor)
        return float(np.clip(sr, -10, 30))

    def _cagr(self, equity: pd.Series) -> float:
        n_bars = len(equity)
        if n_bars < 2:
            return 0.0
        n_years = n_bars / self.ann_factor
        if n_years <= 0:
            return 0.0
        start = equity.iloc[0]
        end = equity.iloc[-1]
        if start <= 0 or end <= 0:
            return 0.0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cagr = (end / start) ** (1 / n_years) - 1
        return float(np.clip(cagr, -1.0, 100.0))

    def _max_drawdown(self, equity: pd.Series) -> float:
        roll_max = equity.cummax()
        drawdown = (equity - roll_max) / roll_max
        return float(drawdown.min())   # negative value

    @staticmethod
    def _trade_stats(m: Metrics, trades: pd.DataFrame) -> Metrics:
        pnl = trades["pnl"].dropna()
        if len(pnl) == 0:
            return m

        m.n_trades = len(pnl)
        wins = pnl[pnl > 0]
        losses = pnl[pnl <= 0]

        m.win_rate = len(wins) / len(pnl) if len(pnl) > 0 else 0.0
        m.avg_win  = float(wins.mean()) if len(wins) > 0 else 0.0
        m.avg_loss = float(losses.mean()) if len(losses) > 0 else 0.0
        m.best_trade  = float(pnl.max())
        m.worst_trade = float(pnl.min())

        gross_profit = wins.sum()
        gross_loss = abs(losses.sum())
        m.profit_factor = (
            gross_profit / gross_loss if gross_loss > 0 else float("inf")
        )
        if "duration_bars" in trades.columns:
            m.avg_trade_dur = float(trades["duration_bars"].mean())

        return m

    @staticmethod
    def _composite_score(m: Metrics) -> float:
        """
        score = Sharpe*0.4 + CAGR*0.3 - |DrawDown|*0.2 + ProfitFactor*0.1
        """
        pf = min(m.profit_factor, 5.0)   # cap PF at 5 to avoid distortion
        return (
            m.sharpe * SCORE_SHARPE_W
            + m.cagr * SCORE_CAGR_W
            - abs(m.max_drawdown) * SCORE_DRAWDOWN_W
            + pf * SCORE_PF_W
        )

    @staticmethod
    def _apply_filters(m: Metrics) -> Metrics:
        """Apply anti-overfitting rejection rules."""
        from config import MIN_SHARPE, MAX_DRAWDOWN_FILTER, MIN_TRADES, MIN_PROFIT_FACTOR

        if m.sharpe < MIN_SHARPE:
            m.passes_filters = False
            m.reject_reason = f"sharpe={m.sharpe:.2f} < {MIN_SHARPE}"
        elif abs(m.max_drawdown) > MAX_DRAWDOWN_FILTER:
            m.passes_filters = False
            m.reject_reason = f"max_dd={m.max_drawdown:.2%} > {MAX_DRAWDOWN_FILTER:.0%}"
        elif m.n_trades < MIN_TRADES:
            m.passes_filters = False
            m.reject_reason = f"n_trades={m.n_trades} < {MIN_TRADES}"
        elif m.profit_factor < MIN_PROFIT_FACTOR:
            m.passes_filters = False
            m.reject_reason = f"profit_factor={m.profit_factor:.2f} < {MIN_PROFIT_FACTOR}"

        return m

    # ── Drawdown series ────────────────────────────────────────────────────────

    @staticmethod
    def drawdown_series(equity: pd.Series) -> pd.Series:
        roll_max = equity.cummax()
        return (equity - roll_max) / roll_max

    # ── Rolling Sharpe ────────────────────────────────────────────────────────

    def rolling_sharpe(self, equity: pd.Series, window: int = 252) -> pd.Series:
        returns = equity.pct_change()
        excess = returns - self.rfr_per_bar
        rs = excess.rolling(window).mean() / excess.rolling(window).std()
        return rs * np.sqrt(self.ann_factor)

    # ── Monte Carlo ───────────────────────────────────────────────────────────

    @staticmethod
    def monte_carlo(
        returns: pd.Series,
        n_sims: int = 500,
        initial_capital: float = 10_000,
    ) -> pd.DataFrame:
        """
        Shuffle trade returns N times to estimate performance distribution.

        Returns DataFrame of shape (n_bars, n_sims) — equity curves.
        """
        vals = returns.dropna().values
        n = len(vals)
        sims = []
        rng = np.random.default_rng(42)
        for _ in range(n_sims):
            shuffled = rng.permutation(vals)
            equity = initial_capital * (1 + shuffled).cumprod()
            sims.append(equity)
        return pd.DataFrame(sims).T
