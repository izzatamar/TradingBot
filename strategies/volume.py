"""
strategies/volume.py — OBV trend strategy with min_hold.
"""

from __future__ import annotations
from typing import Any

import pandas as pd
import ta

from .base import BaseStrategy


class OBVStrategy(BaseStrategy):
    """
    OBV (On-Balance Volume) dual-EMA crossover with price trend confirmation.

    OBV captures cumulative volume pressure.  When OBV fast EMA > slow EMA,
    buying pressure dominates — we go long.  Volume spike filter ensures the
    signal comes with meaningful participation.
    """

    name = "obv_strategy"

    def generate_signals(self, data: pd.DataFrame, params: dict[str, Any]) -> pd.Series:
        obv_fast          = params.get("obv_fast", 10)
        obv_slow          = params.get("obv_slow", 30)
        price_period      = params.get("price_period", 50)
        use_price_confirm = params.get("use_price_confirm", True)
        use_vol_filter    = params.get("use_vol_filter", False)
        vol_mult          = params.get("vol_mult", 1.0)
        min_hold          = params.get("min_hold_bars", 48)

        close  = data["close"]
        volume = data["volume"]

        obv          = ta.volume.OnBalanceVolumeIndicator(close=close, volume=volume).on_balance_volume()
        obv_ema_fast = ta.trend.EMAIndicator(close=obv, window=obv_fast).ema_indicator()
        obv_ema_slow = ta.trend.EMAIndicator(close=obv, window=obv_slow).ema_indicator()
        price_ema    = ta.trend.EMAIndicator(close=close, window=price_period).ema_indicator()
        avg_vol      = volume.rolling(20).mean()

        signals  = []
        position = 0

        for i in range(len(data)):
            of = obv_ema_fast.iloc[i]
            os = obv_ema_slow.iloc[i]
            pe = price_ema.iloc[i]
            c  = close.iloc[i]
            v  = volume.iloc[i]
            av = avg_vol.iloc[i]

            if pd.isna(of) or pd.isna(os) or pd.isna(pe):
                signals.append(0)
                continue

            vol_ok   = (not use_vol_filter) or (not pd.isna(av) and v >= vol_mult * av)
            obv_bull = of > os
            price_bull = c > pe

            desired = 0
            if obv_bull:
                desired = 1 if (not use_price_confirm or price_bull) else 0
            else:
                desired = -1 if (not use_price_confirm or not price_bull) else 0

            if desired != 0 and vol_ok:
                position = desired
            elif desired == 0 and position != 0:
                position = 0

            signals.append(position)

        raw = pd.Series(signals, index=data.index, dtype=int)
        raw = self._apply_min_hold(raw, min_hold)
        return self._clean_signals(raw)

    def required_indicators(self) -> list[str]:
        return ["obv", "obv_ema_fast", "obv_ema_slow", "price_ema", "avg_volume"]

    def parameter_space(self) -> dict[str, Any]:
        return {
            "obv_fast":           ("int",   5,  30),
            "obv_slow":           ("int",   15, 80),
            "price_period":       ("int",   20, 100),
            "use_price_confirm":  ("categorical", [True, False]),
            "use_vol_filter":     ("categorical", [True, False]),
            "vol_mult":           ("float", 0.8, 2.5),
            "min_hold_bars":      ("int",   24, 72),
        }
