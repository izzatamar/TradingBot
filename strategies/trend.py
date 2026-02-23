"""
strategies/trend.py — Trend-following strategies.

Strategies:
  1. EMACrossover — fast/slow EMA crossover with ADX filter + min_hold
  2. Supertrend   — ATR-based dynamic support/resistance + min_hold

min_hold_bars is the primary lever against fee-killing over-trading.
"""

from __future__ import annotations
from typing import Any

import pandas as pd
import ta

from .base import BaseStrategy


# ═══════════════════════════════════════════════════════════════════════════════
# 1. EMA Crossover
# ═══════════════════════════════════════════════════════════════════════════════

class EMACrossover(BaseStrategy):
    """
    Dual EMA trend strategy with ADX strength filter.

    Signal logic:
      - fast EMA > slow EMA AND ADX >= threshold → LONG
      - fast EMA < slow EMA AND ADX >= threshold → SHORT
      - ADX < threshold                          → FLAT

    min_hold_bars prevents flipping more frequently than once per N bars,
    which is the primary control over trade frequency and cumulative fees.
    """

    name = "ema_crossover"

    def generate_signals(
        self, data: pd.DataFrame, params: dict[str, Any]
    ) -> pd.Series:
        fast          = params.get("fast_period", 21)
        slow          = params.get("slow_period", 55)
        adx_period    = params.get("adx_period", 14)
        adx_threshold = params.get("adx_threshold", 20.0)
        use_adx       = params.get("use_adx", True)
        min_hold      = params.get("min_hold_bars", 48)
        long_only     = params.get("long_only", False)

        close = data["close"]

        ema_fast = ta.trend.EMAIndicator(close=close, window=fast).ema_indicator()
        ema_slow = ta.trend.EMAIndicator(close=close, window=slow).ema_indicator()
        adx = ta.trend.ADXIndicator(
            high=data["high"], low=data["low"], close=close, window=adx_period
        ).adx() if use_adx else None

        signals = []
        pos = 0

        for i in range(len(data)):
            ef = ema_fast.iloc[i]
            es = ema_slow.iloc[i]
            if pd.isna(ef) or pd.isna(es):
                signals.append(0)
                continue

            desired = 1 if ef > es else -1
            if long_only and desired == -1:
                desired = 0

            # ADX gate: go flat when there is no trend
            if use_adx and adx is not None:
                adx_val = adx.iloc[i]
                if not pd.isna(adx_val) and adx_val < adx_threshold:
                    desired = 0

            pos = desired
            signals.append(pos)

        raw = pd.Series(signals, index=data.index, dtype=int)
        raw = self._apply_min_hold(raw, min_hold)
        return self._clean_signals(raw)

    def required_indicators(self) -> list[str]:
        return ["ema_fast", "ema_slow", "adx"]

    def parameter_space(self) -> dict[str, Any]:
        return {
            "fast_period":    ("int",   10,   80),
            "slow_period":    ("int",   50,  300),
            "adx_period":     ("int",   10,   20),
            "adx_threshold":  ("float", 15.0, 35.0),
            "use_adx":        ("categorical", [True, False]),
            "min_hold_bars":  ("int",   24,  72),
            "long_only":      ("categorical", [True, False]),
        }


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Supertrend
# ═══════════════════════════════════════════════════════════════════════════════

def _compute_supertrend(high, low, close, atr_period=14, multiplier=3.0):
    """
    Supertrend indicator.  Returns pd.Series of 1 (uptrend) / -1 (downtrend).
    """
    atr = ta.volatility.AverageTrueRange(
        high=high, low=low, close=close, window=atr_period
    ).average_true_range()

    hl2         = (high + low) / 2.0
    basic_upper = hl2 + multiplier * atr
    basic_lower = hl2 - multiplier * atr

    n         = len(close)
    upper     = basic_upper.copy()
    lower     = basic_lower.copy()
    st        = pd.Series(0.0, index=close.index)
    direction = pd.Series(1, index=close.index, dtype=int)

    for i in range(1, n):
        pu = upper.iloc[i - 1]
        pl = lower.iloc[i - 1]
        cu = basic_upper.iloc[i]
        cl = basic_lower.iloc[i]
        pc = close.iloc[i - 1]

        upper.iloc[i] = cu if (cu < pu or pc > pu) else pu
        lower.iloc[i] = cl if (cl > pl or pc < pl) else pl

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
    ATR-based Supertrend: trades in the direction of the dynamic trend line.

    Naturally produces fewer trades than EMA crossover because the band has
    memory — it only flips when price convincingly crosses to the other side.
    """

    name = "supertrend"

    def generate_signals(
        self, data: pd.DataFrame, params: dict[str, Any]
    ) -> pd.Series:
        atr_period = params.get("atr_period", 14)
        multiplier = params.get("multiplier", 3.0)
        min_hold   = params.get("min_hold_bars", 48)
        long_only  = params.get("long_only", False)

        direction = _compute_supertrend(
            data["high"], data["low"], data["close"],
            atr_period=atr_period, multiplier=multiplier,
        )

        if long_only:
            direction = direction.clip(lower=0)

        direction = self._apply_min_hold(direction, min_hold)
        return self._clean_signals(direction)

    def required_indicators(self) -> list[str]:
        return ["atr", "supertrend_line"]

    def parameter_space(self) -> dict[str, Any]:
        return {
            "atr_period":    ("int",   7,   28),
            "multiplier":    ("float", 2.0,  5.0),
            "min_hold_bars": ("int",   24,  72),
            "long_only":     ("categorical", [True, False]),
        }
