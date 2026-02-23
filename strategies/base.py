"""
strategies/base.py — Abstract base class for all trading strategies.

Every strategy must:
  1. generate_signals(data, params) → pd.Series of {-1, 0, 1}
  2. required_indicators()          → list[str]   (informational)
  3. parameter_space()              → dict          (for Optuna)

Signal convention:
   1  = go long  (or stay long)
  -1  = go short (or stay short)
   0  = flat / exit all positions

No look-ahead: signals are computed at bar-t close and should be executed
at bar-(t+1) open. The backtester handles the 1-bar shift internally.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import pandas as pd


class SignalType:
    LONG = 1
    SHORT = -1
    FLAT = 0


class BaseStrategy(ABC):
    """Abstract base for all strategy implementations."""

    name: str = "base"

    # ── Subclass interface ────────────────────────────────────────────────────

    @abstractmethod
    def generate_signals(
        self, data: pd.DataFrame, params: dict[str, Any]
    ) -> pd.Series:
        """
        Compute entry/exit signals from OHLCV data.

        Parameters
        ----------
        data : pd.DataFrame
            OHLCV DataFrame with DatetimeIndex (no future leakage).
        params : dict
            Strategy hyperparameters drawn from parameter_space().

        Returns
        -------
        pd.Series[int]
            Integer series aligned to data.index with values -1, 0, 1.
            NaN values are treated as 0 (flat) by the backtester.
        """

    @abstractmethod
    def required_indicators(self) -> list[str]:
        """
        List indicator names this strategy uses (informational / docs).
        Example: ["ema_fast", "ema_slow", "atr"]
        """

    @abstractmethod
    def parameter_space(self) -> dict[str, Any]:
        """
        Define the hyperparameter search space for Optuna.

        Returns a dict where each key is a param name and the value is a
        tuple describing the type and bounds:
          ('int',   low, high)
          ('float', low, high)
          ('float', low, high, log=True)   ← log-uniform
          ('categorical', [v1, v2, ...])

        Example:
            {
                'fast_period': ('int', 5, 50),
                'slow_period': ('int', 20, 200),
                'threshold':   ('float', 0.0, 1.0),
            }
        """

    # ── Shared utilities ──────────────────────────────────────────────────────

    @staticmethod
    def _clean_signals(signals: pd.Series) -> pd.Series:
        """Fill NaN → 0, clip to {-1, 0, 1}."""
        return signals.fillna(0).clip(-1, 1).astype(int)

    @staticmethod
    def _apply_min_hold(signals: pd.Series, min_hold: int) -> pd.Series:
        """
        Throttle position changes so we never flip sooner than min_hold bars
        after the previous change.  Primary defence against fee-destroying
        over-trading.  Example: min_hold=24 on 1h data = at most 1 trade/day.
        """
        if min_hold <= 1:
            return signals

        vals = signals.values.copy().astype(int)
        n = len(vals)
        last_change = -(min_hold + 1)   # allow first trade immediately
        current_pos = 0

        for i in range(n):
            desired = int(vals[i])
            if desired != current_pos:
                if i - last_change >= min_hold:
                    current_pos = desired
                    last_change = i
                else:
                    vals[i] = current_pos   # too soon — hold current position

        return pd.Series(vals, index=signals.index, dtype=int)

    @staticmethod
    def _crossover(fast: pd.Series, slow: pd.Series) -> pd.Series:
        """Return 1 where fast crosses above slow, -1 where it crosses below."""
        above = (fast > slow).astype(int)
        cross = above.diff()
        signal = pd.Series(0, index=fast.index, dtype=int)
        signal[cross == 1] = 1    # bullish crossover
        signal[cross == -1] = -1  # bearish crossover
        return signal

    @staticmethod
    def _position_from_signal(signal: pd.Series) -> pd.Series:
        """
        Convert event-based signal (crossover events) to full position series
        by forward-filling the last non-zero signal.
        """
        pos = signal.copy().astype(float)
        pos[pos == 0] = float("nan")
        pos = pos.ffill().fillna(0)
        return pos.astype(int)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r})"
