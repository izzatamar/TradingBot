"""
strategies/market_structure.py — Higher-high / lower-low market structure.

Strategy:
  MarketStructure — detects swing pivots and classifies the market as
  uptrend (HH+HL) or downtrend (LH+LL), then trades in that direction.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import ta

from .base import BaseStrategy


def _find_pivots(high: pd.Series, low: pd.Series, left: int, right: int):
    """
    Detect swing highs and lows using a left+right confirmation window.

    A pivot high at bar i: high[i] is the maximum in [i-left, i+right].
    A pivot low  at bar i: low[i]  is the minimum in [i-left, i+right].

    Returns two boolean Series (pivot_highs, pivot_lows).
    Note: there will be a look-ahead of `right` bars in signal detection,
    BUT we handle this by only using pivots confirmed at bar i+right
    to generate signals — no future leakage in the backtest.
    """
    n = len(high)
    ph = pd.Series(False, index=high.index)
    pl = pd.Series(False, index=low.index)

    for i in range(left, n - right):
        window_high = high.iloc[i - left : i + right + 1]
        window_low = low.iloc[i - left : i + right + 1]

        if high.iloc[i] == window_high.max():
            # This pivot high is confirmed at bar i+right (no look-ahead)
            ph.iloc[i + right] = True   # mark at confirmation bar

        if low.iloc[i] == window_low.min():
            pl.iloc[i + right] = True

    return ph, pl


class MarketStructure(BaseStrategy):
    """
    Market Structure Trend Strategy.

    Uptrend:   sequence of Higher Highs (HH) and Higher Lows (HL) → Long
    Downtrend: sequence of Lower Lows  (LL) and Lower Highs (LH)  → Short
    Flat/break: mixed structure → exit

    Uses a look-back of 2 pivot points to classify structure.
    All pivot signals are "confirmed" right bars after the actual pivot —
    this is the correct way to avoid look-ahead in pivot-based strategies.
    """

    name = "market_structure"

    def generate_signals(
        self, data: pd.DataFrame, params: dict[str, Any]
    ) -> pd.Series:
        left = params.get("left_bars", 5)
        right = params.get("right_bars", 5)
        require_confirm = params.get("require_confirm", 2)  # consecutive same struct
        use_volume_confirm = params.get("use_volume_confirm", False)
        vol_period = params.get("vol_period", 20)

        high = data["high"]
        low = data["low"]
        close = data["close"]
        volume = data["volume"]

        pivot_highs, pivot_lows = _find_pivots(high, low, left, right)

        avg_vol = volume.rolling(vol_period).mean() if use_volume_confirm else None

        # Track recent pivot highs and lows
        recent_ph = []   # (bar_idx, price)
        recent_pl = []   # (bar_idx, price)
        signals = []
        position = 0
        structure_count = 0   # consecutive bars in same structure

        for i in range(len(data)):
            if pivot_highs.iloc[i]:
                recent_ph.append((i, high.iloc[i - right] if i >= right else high.iloc[i]))
                recent_ph = recent_ph[-4:]   # keep last 4 pivots

            if pivot_lows.iloc[i]:
                recent_pl.append((i, low.iloc[i - right] if i >= right else low.iloc[i]))
                recent_pl = recent_pl[-4:]

            # Need at least 2 of each to determine structure
            if len(recent_ph) < 2 or len(recent_pl) < 2:
                signals.append(position)
                continue

            ph_prices = [p[1] for p in recent_ph[-2:]]
            pl_prices = [p[1] for p in recent_pl[-2:]]

            hh = ph_prices[-1] > ph_prices[-2]
            hl = pl_prices[-1] > pl_prices[-2]
            ll = pl_prices[-1] < pl_prices[-2]
            lh = ph_prices[-1] < ph_prices[-2]

            uptrend = hh and hl
            downtrend = ll and lh

            vol_ok = True
            if use_volume_confirm and avg_vol is not None:
                av = avg_vol.iloc[i]
                v = volume.iloc[i]
                vol_ok = not pd.isna(av) and v >= av

            if uptrend:
                if vol_ok:
                    if position != 1:
                        structure_count = 0
                    structure_count += 1
                    if structure_count >= require_confirm:
                        position = 1
            elif downtrend:
                if vol_ok:
                    if position != -1:
                        structure_count = 0
                    structure_count += 1
                    if structure_count >= require_confirm:
                        position = -1
            else:
                structure_count = 0
                position = 0

            signals.append(position)

        return self._clean_signals(pd.Series(signals, index=data.index))

    def required_indicators(self) -> list[str]:
        return ["pivot_highs", "pivot_lows", "market_structure"]

    def parameter_space(self) -> dict[str, Any]:
        return {
            "left_bars":          ("int", 3, 15),
            "right_bars":         ("int", 3, 15),
            "require_confirm":    ("int", 1, 4),
            "use_volume_confirm": ("categorical", [True, False]),
            "vol_period":         ("int", 10, 30),
        }
