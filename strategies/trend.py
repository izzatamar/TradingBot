"""
strategies/trend.py — Trend-following strategies.

Strategies:
  1. EMACrossover   — fast/slow exponential moving average crossover
  2. Supertrend     — ATR-based trend-following indicator

Both support long and short signals.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import ta

from .base import BaseStrategy


# ═══════════════════════════════════════════════════════════════════════════════
# 1. EMA Crossover
# ═══════════════════════════════════════════════════════════════════════════════

class EMACrossover(BaseStrategy):
    """
    Classic dual EMA trend strategy.

    Entry rules:
      Long  → fast EMA crosses above slow EMA  (and optional ADX filter)
      Short → fast EMA crosses below slow EMA

    Optional RSI filter prevents entering into exhausted trends.
    """

    name = "ema_crossover"

    def generate_signals(
        self, data: pd.DataFrame, params: dict[str, Any]
    ) -> pd.Series:
        fast = params.get("fast_period", 12)
        slow = params.get("slow_period", 26)
        adx_threshold = params.get("adx_threshold", 20)
        rsi_long_max = params.get("rsi_long_max", 70)
        rsi_short_min = params.get("rsi_short_min", 30)
        use_adx = params.get("use_adx", True)
        use_rsi_filter = params.get("use_rsi_filter", False)

        close = data["close"]

        ema_fast = ta.trend.EMAIndicator(close=close, window=fast).ema_indicator()
        ema_slow = ta.trend.EMAIndicator(close=close, window=slow).ema_indicator()

        # ADX trend-strength filter
        adx = None
        if use_adx:
            adx = ta.trend.ADXIndicator(
                high=data["high"], low=data["low"], close=close, window=14
            ).adx()

        # Optional RSI overbought/oversold filter
        rsi = None
        if use_rsi_filter:
            rsi = ta.momentum.RSIIndicator(close=close, window=14).rsi()

        # Raw crossover signal: 1 = long, -1 = short, 0 = no change
        position = pd.Series(0, index=data.index, dtype=int)
        above = ema_fast > ema_slow

        # Carry the last position state forward (trend-following: stay in)
        current_pos = 0
        signals = []
        for i in range(len(data)):
            ab = above.iloc[i]
            if pd.isna(ab):
                signals.append(0)
                continue

            desired = 1 if ab else -1

            # ADX gate
            if use_adx and adx is not None and not pd.isna(adx.iloc[i]):
                if adx.iloc[i] < adx_threshold:
                    desired = 0

            # RSI gate
            if use_rsi_filter and rsi is not None and not pd.isna(rsi.iloc[i]):
                if desired == 1 and rsi.iloc[i] > rsi_long_max:
                    desired = 0
                elif desired == -1 and rsi.iloc[i] < rsi_short_min:
                    desired = 0

            current_pos = desired if desired != 0 else current_pos
            signals.append(current_pos if desired != 0 else current_pos)

        position = pd.Series(signals, index=data.index, dtype=int)
        return self._clean_signals(position)

    def required_indicators(self) -> list[str]:
        return ["ema_fast", "ema_slow", "adx", "rsi"]

    def parameter_space(self) -> dict[str, Any]:
        return {
            "fast_period":    ("int", 5, 50),
            "slow_period":    ("int", 20, 200),
            "adx_threshold":  ("float", 10.0, 35.0),
            "rsi_long_max":   ("float", 60.0, 80.0),
            "rsi_short_min":  ("float", 20.0, 40.0),
            "use_adx":        ("categorical", [True, False]),
            "use_rsi_filter": ("categorical", [True, False]),
        }


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Supertrend
# ═══════════════════════════════════════════════════════════════════════════════

def _compute_supertrend(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    atr_period: int = 14,
    multiplier: float = 3.0,
) -> pd.Series:
    """
    Compute Supertrend direction series.

    Returns pd.Series with values:
        1  → price is above Supertrend line (uptrend → long)
       -1  → price is below Supertrend line (downtrend → short)
    """
    atr = ta.volatility.AverageTrueRange(
        high=high, low=low, close=close, window=atr_period
    ).average_true_range()

    hl2 = (high + low) / 2.0
    basic_upper = hl2 + multiplier * atr
    basic_lower = hl2 - multiplier * atr

    n = len(close)
    upper = basic_upper.copy()
    lower = basic_lower.copy()
    st = pd.Series(0.0, index=close.index)
    direction = pd.Series(1, index=close.index, dtype=int)

    for i in range(1, n):
        prev_upper = upper.iloc[i - 1]
        prev_lower = lower.iloc[i - 1]
        cur_upper = basic_upper.iloc[i]
        cur_lower = basic_lower.iloc[i]
        prev_close = close.iloc[i - 1]

        # Final upper band
        if cur_upper < prev_upper or prev_close > prev_upper:
            upper.iloc[i] = cur_upper
        else:
            upper.iloc[i] = prev_upper

        # Final lower band
        if cur_lower > prev_lower or prev_close < prev_lower:
            lower.iloc[i] = cur_lower
        else:
            lower.iloc[i] = prev_lower

        prev_st = st.iloc[i - 1]

        if prev_st == upper.iloc[i - 1]:
            if close.iloc[i] <= upper.iloc[i]:
                st.iloc[i] = upper.iloc[i]
                direction.iloc[i] = -1
            else:
                st.iloc[i] = lower.iloc[i]
                direction.iloc[i] = 1
        else:
            if close.iloc[i] >= lower.iloc[i]:
                st.iloc[i] = lower.iloc[i]
                direction.iloc[i] = 1
            else:
                st.iloc[i] = upper.iloc[i]
                direction.iloc[i] = -1

    return direction


class Supertrend(BaseStrategy):
    """
    ATR-based Supertrend trend-following strategy.

    Long  → price crosses above Supertrend line
    Short → price crosses below Supertrend line
    """

    name = "supertrend"

    def generate_signals(
        self, data: pd.DataFrame, params: dict[str, Any]
    ) -> pd.Series:
        atr_period = params.get("atr_period", 10)
        multiplier = params.get("multiplier", 3.0)
        confirm_bars = params.get("confirm_bars", 1)  # bars direction must hold

        direction = _compute_supertrend(
            data["high"], data["low"], data["close"],
            atr_period=atr_period, multiplier=multiplier,
        )

        if confirm_bars > 1:
            # Require 'confirm_bars' consecutive bars in same direction
            confirmed = direction.copy()
            for i in range(confirm_bars - 1, len(direction)):
                window = direction.iloc[i - confirm_bars + 1 : i + 1]
                if window.nunique() > 1:
                    confirmed.iloc[i] = 0  # mixed → stay flat
            direction = confirmed

        return self._clean_signals(direction)

    def required_indicators(self) -> list[str]:
        return ["atr", "supertrend_line"]

    def parameter_space(self) -> dict[str, Any]:
        return {
            "atr_period":    ("int", 7, 21),
            "multiplier":    ("float", 2.0, 5.0),
            "confirm_bars":  ("int", 1, 3),
        }
