"""
strategies/market_structure.py — Higher-high / lower-low market structure with min_hold.
"""

from __future__ import annotations
from typing import Any

import pandas as pd
import ta

from .base import BaseStrategy


def _find_pivots(high: pd.Series, low: pd.Series, left: int, right: int):
    """
    Pivot detection with right-bar confirmation (no look-ahead).
    Pivot highs/lows are marked at bar i+right (the confirmation bar).
    """
    n  = len(high)
    ph = pd.Series(False, index=high.index)
    pl = pd.Series(False, index=low.index)

    for i in range(left, n - right):
        win_h = high.iloc[i - left : i + right + 1]
        win_l = low.iloc[i - left : i + right + 1]
        if high.iloc[i] == win_h.max():
            ph.iloc[i + right] = True
        if low.iloc[i] == win_l.min():
            pl.iloc[i + right] = True

    return ph, pl


class MarketStructure(BaseStrategy):
    """
    Market Structure Trend Strategy.

    Uptrend  (HH+HL): Higher Highs + Higher Lows → Long
    Downtrend(LL+LH): Lower Lows  + Lower Highs  → Short

    Pivots are confirmed only after right_bars bars, preventing look-ahead.
    """

    name = "market_structure"

    def generate_signals(self, data: pd.DataFrame, params: dict[str, Any]) -> pd.Series:
        left             = params.get("left_bars", 5)
        right            = params.get("right_bars", 5)
        require_confirm  = params.get("require_confirm", 2)
        min_hold         = params.get("min_hold_bars", 48)

        high = data["high"]
        low  = data["low"]

        pivot_highs, pivot_lows = _find_pivots(high, low, left, right)

        recent_ph: list = []
        recent_pl: list = []
        signals        = []
        position       = 0
        struct_count   = 0

        for i in range(len(data)):
            if pivot_highs.iloc[i]:
                price = high.iloc[max(0, i - right)]
                recent_ph.append(price)
                recent_ph = recent_ph[-4:]

            if pivot_lows.iloc[i]:
                price = low.iloc[max(0, i - right)]
                recent_pl.append(price)
                recent_pl = recent_pl[-4:]

            if len(recent_ph) < 2 or len(recent_pl) < 2:
                signals.append(position)
                continue

            hh = recent_ph[-1] > recent_ph[-2]
            hl = recent_pl[-1] > recent_pl[-2]
            ll = recent_pl[-1] < recent_pl[-2]
            lh = recent_ph[-1] < recent_ph[-2]

            uptrend   = hh and hl
            downtrend = ll and lh

            if uptrend:
                struct_count = struct_count + 1 if position == 1 else 1
                if struct_count >= require_confirm:
                    position = 1
            elif downtrend:
                struct_count = struct_count + 1 if position == -1 else 1
                if struct_count >= require_confirm:
                    position = -1
            else:
                struct_count = 0
                position = 0

            signals.append(position)

        raw = pd.Series(signals, index=data.index, dtype=int)
        raw = self._apply_min_hold(raw, min_hold)
        return self._clean_signals(raw)

    def required_indicators(self) -> list[str]:
        return ["pivot_highs", "pivot_lows"]

    def parameter_space(self) -> dict[str, Any]:
        return {
            "left_bars":       ("int", 3, 15),
            "right_bars":      ("int", 3, 15),
            "require_confirm": ("int", 1,  4),
            "min_hold_bars":   ("int", 24, 72),
        }
