"""
engine/position_sizing.py — Position sizing module.

Methods:
  1. fixed_fraction    — fixed % of equity per trade
  2. kelly             — Kelly criterion (capped)
  3. volatility_adj    — risk a fixed % per trade, sized by ATR

All methods return a position SIZE as a fraction of current equity
(before leverage). The backtester then applies leverage separately.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import RISK_PER_TRADE, KELLY_CAP


class PositionSizer:
    """
    Computes position size as a fraction of portfolio equity.

    The returned fraction f means:
        notional_position = equity * f * leverage

    The fraction f is BEFORE leverage, so typical values are 0.05 – 0.5.
    """

    def __init__(
        self,
        method: str = "fixed",
        risk_per_trade: float = RISK_PER_TRADE,
        kelly_cap: float = KELLY_CAP,
    ):
        valid = {"fixed", "kelly", "volatility_adj"}
        if method not in valid:
            raise ValueError(f"method must be one of {valid}")
        self.method = method
        self.risk_per_trade = risk_per_trade
        self.kelly_cap = kelly_cap

    # ── Public API ─────────────────────────────────────────────────────────────

    def compute(
        self,
        equity: float,
        price: float,
        atr: float | None = None,
        win_rate: float | None = None,
        avg_win: float | None = None,
        avg_loss: float | None = None,
        stop_loss_pct: float | None = None,
    ) -> float:
        """
        Compute the position fraction [0, 1] for one trade.

        Parameters
        ----------
        equity       : current portfolio equity in USDT
        price        : current asset price
        atr          : current ATR value (required for volatility_adj)
        win_rate     : historical win rate (required for kelly)
        avg_win      : average winning trade return (required for kelly)
        avg_loss     : average losing trade return  (required for kelly)
        stop_loss_pct: stop loss % from entry (for fixed & vol methods)

        Returns
        -------
        float : fraction of equity to commit [0, max 1]
        """
        if self.method == "fixed":
            return self._fixed(stop_loss_pct)
        elif self.method == "kelly":
            return self._kelly(win_rate, avg_win, avg_loss)
        elif self.method == "volatility_adj":
            return self._volatility_adj(price, atr, stop_loss_pct)
        return self.risk_per_trade

    def compute_series(
        self,
        equity: pd.Series,
        price: pd.Series,
        atr: pd.Series | None = None,
        stop_loss_pct: float | None = None,
        win_rate: float = 0.5,
        avg_win: float = 0.02,
        avg_loss: float = 0.01,
    ) -> pd.Series:
        """
        Vectorised version: returns a Series of position fractions.
        Used by the backtester for pre-computing sizes.
        """
        if self.method == "fixed":
            frac = self._fixed(stop_loss_pct)
            return pd.Series(frac, index=equity.index)

        elif self.method == "kelly":
            frac = min(self._kelly(win_rate, avg_win, avg_loss), self.kelly_cap)
            return pd.Series(frac, index=equity.index)

        elif self.method == "volatility_adj":
            if atr is None:
                return pd.Series(self.risk_per_trade, index=equity.index)
            dollar_risk = equity * self.risk_per_trade
            sl_dollars = price * (stop_loss_pct or 0.02)
            # Avoid division by zero
            sl_dollars = sl_dollars.replace(0, np.nan).fillna(price * 0.02)
            fracs = (dollar_risk / sl_dollars).clip(0.01, 1.0)
            return fracs

        return pd.Series(self.risk_per_trade, index=equity.index)

    # ── Private methods ────────────────────────────────────────────────────────

    def _fixed(self, stop_loss_pct: float | None) -> float:
        """
        Simple fixed-fraction sizing.
        If stop_loss_pct given: size so that a full stop-out risks risk_per_trade.
        """
        if stop_loss_pct and stop_loss_pct > 0:
            return min(self.risk_per_trade / stop_loss_pct, 1.0)
        return self.risk_per_trade

    def _kelly(
        self,
        win_rate: float | None,
        avg_win: float | None,
        avg_loss: float | None,
    ) -> float:
        """
        Kelly criterion: f* = (p * b - q) / b
        where b = avg_win / avg_loss, p = win_rate, q = 1 - p.
        Capped at self.kelly_cap.
        """
        if win_rate is None or avg_win is None or avg_loss is None:
            return self.risk_per_trade
        if avg_loss <= 0 or avg_win <= 0:
            return self.risk_per_trade

        p = win_rate
        q = 1 - p
        b = avg_win / avg_loss
        kelly = (p * b - q) / b
        return float(np.clip(kelly, 0.0, self.kelly_cap))

    def _volatility_adj(
        self,
        price: float,
        atr: float | None,
        stop_loss_pct: float | None,
    ) -> float:
        """
        Size position so that an ATR-multiple stop-loss costs risk_per_trade.
        stop_loss_pct is used as fallback when atr is None.
        """
        if atr is None or atr <= 0 or price <= 0:
            return self._fixed(stop_loss_pct)
        # Volatility-normalised risk: stop is 1 ATR away
        stop_dist_pct = atr / price
        return min(self.risk_per_trade / stop_dist_pct, 1.0)
