"""
strategies/mean_reversion.py — Mean reversion strategies with min_hold.
"""

from __future__ import annotations
from typing import Any

import pandas as pd
import ta

from .base import BaseStrategy


class RSIMeanReversion(BaseStrategy):
    """RSI oversold/overbought with optional trend filter."""

    name = "rsi_mean_reversion"

    def generate_signals(self, data: pd.DataFrame, params: dict[str, Any]) -> pd.Series:
        rsi_period   = params.get("rsi_period", 14)
        oversold     = params.get("oversold", 30.0)
        overbought   = params.get("overbought", 70.0)
        exit_mid     = params.get("exit_mid", 50.0)
        trend_period = params.get("trend_period", 100)
        use_trend    = params.get("use_trend", True)
        min_hold     = params.get("min_hold_bars", 48)

        close     = data["close"]
        rsi       = ta.momentum.RSIIndicator(close=close, window=rsi_period).rsi()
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

            uptrend   = c > t
            downtrend = c < t

            if position == 0:
                if r < oversold and (not use_trend or uptrend):
                    position = 1
                elif r > overbought and (not use_trend or downtrend):
                    position = -1
            elif position == 1:
                if r >= exit_mid:
                    position = 0
            elif position == -1:
                if r <= exit_mid:
                    position = 0

            signals.append(position)

        raw = pd.Series(signals, index=data.index, dtype=int)
        raw = self._apply_min_hold(raw, min_hold)
        return self._clean_signals(raw)

    def required_indicators(self) -> list[str]:
        return ["rsi", "ema_trend"]

    def parameter_space(self) -> dict[str, Any]:
        return {
            "rsi_period":    ("int",   7,  21),
            "oversold":      ("float", 15.0, 35.0),
            "overbought":    ("float", 65.0, 85.0),
            "exit_mid":      ("float", 45.0, 55.0),
            "trend_period":  ("int",   50, 200),
            "use_trend":     ("categorical", [True, False]),
            "min_hold_bars": ("int",   24, 72),
        }


class BollingerBandReversion(BaseStrategy):
    """Bollinger Band touch + optional squeeze confirmation."""

    name = "bollinger_reversion"

    def generate_signals(self, data: pd.DataFrame, params: dict[str, Any]) -> pd.Series:
        bb_period        = params.get("bb_period", 20)
        bb_std           = params.get("bb_std", 2.0)
        squeeze_lookback = params.get("squeeze_lookback", 20)
        use_squeeze      = params.get("use_squeeze", False)
        exit_on_middle   = params.get("exit_on_middle", True)
        min_hold         = params.get("min_hold_bars", 12)

        close = data["close"]
        bb    = ta.volatility.BollingerBands(close=close, window=bb_period, window_dev=bb_std)
        upper     = bb.bollinger_hband()
        lower     = bb.bollinger_lband()
        middle    = bb.bollinger_mavg()
        pband     = bb.bollinger_pband()
        bandwidth = bb.bollinger_wband()

        squeeze_active = (
            bandwidth < bandwidth.rolling(squeeze_lookback).min().shift(1)
            if use_squeeze else pd.Series(True, index=data.index)
        )

        signals  = []
        position = 0

        for i in range(len(data)):
            c   = close.iloc[i]
            pb  = pband.iloc[i]
            mid = middle.iloc[i]

            if pd.isna(pb) or pd.isna(mid):
                signals.append(0)
                continue

            in_squeeze = squeeze_active.iloc[i] if use_squeeze else True

            if position == 0:
                if pb <= 0.0 and in_squeeze:
                    position = 1
                elif pb >= 1.0 and in_squeeze:
                    position = -1
            elif position == 1:
                if (exit_on_middle and c >= mid) or (not exit_on_middle and pb >= 0.5):
                    position = 0
            elif position == -1:
                if (exit_on_middle and c <= mid) or (not exit_on_middle and pb <= 0.5):
                    position = 0

            signals.append(position)

        raw = pd.Series(signals, index=data.index, dtype=int)
        raw = self._apply_min_hold(raw, min_hold)
        return self._clean_signals(raw)

    def required_indicators(self) -> list[str]:
        return ["bb_upper", "bb_lower", "bb_mid", "bb_bandwidth"]

    def parameter_space(self) -> dict[str, Any]:
        return {
            "bb_period":        ("int",   10,  50),
            "bb_std":           ("float", 1.5,  3.0),
            "squeeze_lookback": ("int",   10,  40),
            "use_squeeze":      ("categorical", [True, False]),
            "exit_on_middle":   ("categorical", [True, False]),
            "min_hold_bars":    ("int",   8,  72),
        }
