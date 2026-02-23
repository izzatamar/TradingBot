"""
strategies/volatility.py — ATR volatility breakout with min_hold.
"""

from __future__ import annotations
from typing import Any

import pandas as pd
import ta

from .base import BaseStrategy


class ATRBreakout(BaseStrategy):
    """
    ATR Volatility Breakout.

    Enters when price breaks out of an ATR band built around a rolling SMA.
    The 'quiet period' filter ensures we only enter after low-volatility
    compression — catching genuine breakouts rather than noisy whipsaws.
    """

    name = "atr_breakout"

    def generate_signals(self, data: pd.DataFrame, params: dict[str, Any]) -> pd.Series:
        atr_period       = params.get("atr_period", 14)
        atr_mult         = params.get("atr_mult", 2.0)
        ref_period       = params.get("ref_period", 20)
        require_quiet    = params.get("require_quiet", True)
        quiet_percentile = params.get("quiet_percentile", 40.0)
        exit_on_reenter  = params.get("exit_on_reenter", True)
        min_hold         = params.get("min_hold_bars", 48)

        close = data["close"]
        high  = data["high"]
        low   = data["low"]

        atr     = ta.volatility.AverageTrueRange(
            high=high, low=low, close=close, window=atr_period
        ).average_true_range()
        ref     = ta.trend.SMAIndicator(close=close, window=ref_period).sma_indicator()
        upper   = ref + atr_mult * atr
        lower   = ref - atr_mult * atr
        atr_pct = atr.rolling(100).rank(pct=True) * 100

        signals  = []
        position = 0

        for i in range(len(data)):
            c  = close.iloc[i]
            u  = upper.iloc[i]
            l  = lower.iloc[i]
            ap = atr_pct.iloc[i]

            if pd.isna(u) or pd.isna(l):
                signals.append(0)
                continue

            is_quiet = (not require_quiet) or (not pd.isna(ap) and ap < quiet_percentile)

            if position == 0:
                if c > u and is_quiet:
                    position = 1
                elif c < l and is_quiet:
                    position = -1
            elif position == 1:
                if exit_on_reenter and c < ref.iloc[i]:
                    position = 0
            elif position == -1:
                if exit_on_reenter and c > ref.iloc[i]:
                    position = 0

            signals.append(position)

        raw = pd.Series(signals, index=data.index, dtype=int)
        raw = self._apply_min_hold(raw, min_hold)
        return self._clean_signals(raw)

    def required_indicators(self) -> list[str]:
        return ["atr", "sma_ref", "atr_upper", "atr_lower"]

    def parameter_space(self) -> dict[str, Any]:
        return {
            "atr_period":       ("int",   7,  28),
            "atr_mult":         ("float", 1.0, 4.0),
            "ref_period":       ("int",   10,  60),
            "require_quiet":    ("categorical", [True, False]),
            "quiet_percentile": ("float", 20.0, 60.0),
            "exit_on_reenter":  ("categorical", [True, False]),
            "min_hold_bars":    ("int",   24, 72),
        }
