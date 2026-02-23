"""
strategies/mean_reversion.py — Mean reversion strategies.

Strategies:
  1. RSIMeanReversion      — RSI overbought/oversold with trend filter
  2. BollingerBandReversion — BB band touch + squeeze confirmation
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import ta

from .base import BaseStrategy


# ═══════════════════════════════════════════════════════════════════════════════
# 1. RSI Mean Reversion
# ═══════════════════════════════════════════════════════════════════════════════

class RSIMeanReversion(BaseStrategy):
    """
    RSI-based mean reversion.

    Long  → RSI < oversold threshold  (expect price to bounce up)
    Short → RSI > overbought threshold (expect price to revert down)

    Optional trend filter: only trade in direction of the slow EMA slope.
    Exit when RSI crosses back through the midline (50) or a take-profit
    level is reached.
    """

    name = "rsi_mean_reversion"

    def generate_signals(
        self, data: pd.DataFrame, params: dict[str, Any]
    ) -> pd.Series:
        rsi_period = params.get("rsi_period", 14)
        oversold = params.get("oversold", 30.0)
        overbought = params.get("overbought", 70.0)
        exit_mid = params.get("exit_mid", 50.0)
        trend_period = params.get("trend_period", 100)
        use_trend = params.get("use_trend", True)

        close = data["close"]
        rsi = ta.momentum.RSIIndicator(close=close, window=rsi_period).rsi()
        trend_ema = ta.trend.EMAIndicator(close=close, window=trend_period).ema_indicator()

        signals = []
        position = 0

        for i in range(len(data)):
            r = rsi.iloc[i]
            c = close.iloc[i]
            t = trend_ema.iloc[i]

            if pd.isna(r) or pd.isna(t):
                signals.append(0)
                continue

            uptrend = c > t
            downtrend = c < t

            if position == 0:
                # Entry logic
                if r < oversold:
                    if not use_trend or uptrend:
                        position = 1
                elif r > overbought:
                    if not use_trend or downtrend:
                        position = -1
            elif position == 1:
                # Exit long when RSI recovers above mid
                if r >= exit_mid:
                    position = 0
            elif position == -1:
                # Exit short when RSI recovers below mid
                if r <= exit_mid:
                    position = 0

            signals.append(position)

        return self._clean_signals(pd.Series(signals, index=data.index))

    def required_indicators(self) -> list[str]:
        return ["rsi", "ema_trend"]

    def parameter_space(self) -> dict[str, Any]:
        return {
            "rsi_period":    ("int", 7, 21),
            "oversold":      ("float", 20.0, 40.0),
            "overbought":    ("float", 60.0, 80.0),
            "exit_mid":      ("float", 45.0, 55.0),
            "trend_period":  ("int", 50, 200),
            "use_trend":     ("categorical", [True, False]),
        }


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Bollinger Band Mean Reversion
# ═══════════════════════════════════════════════════════════════════════════════

class BollingerBandReversion(BaseStrategy):
    """
    Bollinger Band mean reversion.

    Long  → price touches / breaches lower band  (oversold)
    Short → price touches / breaches upper band  (overbought)

    Additional squeeze filter: only enter when the band width recently
    compressed (low volatility) and is now expanding — a "squeeze breakout"
    variant (but reversed: fade the breakout).

    Exit when price returns to the middle band.
    """

    name = "bollinger_reversion"

    def generate_signals(
        self, data: pd.DataFrame, params: dict[str, Any]
    ) -> pd.Series:
        bb_period = params.get("bb_period", 20)
        bb_std = params.get("bb_std", 2.0)
        squeeze_lookback = params.get("squeeze_lookback", 20)
        use_squeeze = params.get("use_squeeze", False)
        exit_on_middle = params.get("exit_on_middle", True)

        close = data["close"]
        bb = ta.volatility.BollingerBands(
            close=close, window=bb_period, window_dev=bb_std
        )
        upper = bb.bollinger_hband()
        lower = bb.bollinger_lband()
        middle = bb.bollinger_mavg()
        pband = bb.bollinger_pband()        # (price - lower) / (upper - lower)
        bandwidth = bb.bollinger_wband()    # (upper - lower) / middle

        # Squeeze: bandwidth below its recent minimum → compression
        squeeze_active = bandwidth < bandwidth.rolling(squeeze_lookback).min().shift(1) if use_squeeze else pd.Series(False, index=data.index)

        signals = []
        position = 0

        for i in range(len(data)):
            c = close.iloc[i]
            pb = pband.iloc[i]
            mid = middle.iloc[i]

            if pd.isna(pb) or pd.isna(mid):
                signals.append(0)
                continue

            if position == 0:
                in_squeeze = squeeze_active.iloc[i] if use_squeeze else True
                if pb <= 0.0:                      # price at or below lower band
                    if in_squeeze:
                        position = 1
                elif pb >= 1.0:                    # price at or above upper band
                    if in_squeeze:
                        position = -1
            elif position == 1:
                if exit_on_middle and c >= mid:
                    position = 0
                elif not exit_on_middle and pb >= 0.5:
                    position = 0
            elif position == -1:
                if exit_on_middle and c <= mid:
                    position = 0
                elif not exit_on_middle and pb <= 0.5:
                    position = 0

            signals.append(position)

        return self._clean_signals(pd.Series(signals, index=data.index))

    def required_indicators(self) -> list[str]:
        return ["bollinger_upper", "bollinger_lower", "bollinger_mid", "bb_bandwidth"]

    def parameter_space(self) -> dict[str, Any]:
        return {
            "bb_period":        ("int", 10, 50),
            "bb_std":           ("float", 1.5, 3.0),
            "squeeze_lookback": ("int", 10, 40),
            "use_squeeze":      ("categorical", [True, False]),
            "exit_on_middle":   ("categorical", [True, False]),
        }
