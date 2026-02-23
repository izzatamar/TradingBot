"""
strategies/volume.py — Volume-based strategy.

Strategy:
  OBVStrategy — On-Balance Volume divergence / trend confirmation.
  Uses OBV trend direction as a filter or primary signal,
  combined with a price momentum indicator.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import ta

from .base import BaseStrategy


class OBVStrategy(BaseStrategy):
    """
    OBV (On-Balance Volume) Trend Strategy.

    Concept:
      OBV measures cumulative buying/selling pressure.
      We smooth OBV with two EMAs and use the crossover as the signal.
      Optional: require price to be above/below its own EMA for confirmation.

    Long  → OBV fast EMA > OBV slow EMA (and price trending up)
    Short → OBV fast EMA < OBV slow EMA (and price trending down)

    Volume spike filter: require volume to be above its N-bar average
    at the time of signal, ensuring the breakout has participation.
    """

    name = "obv_strategy"

    def generate_signals(
        self, data: pd.DataFrame, params: dict[str, Any]
    ) -> pd.Series:
        obv_fast = params.get("obv_fast", 10)
        obv_slow = params.get("obv_slow", 30)
        price_period = params.get("price_period", 50)
        vol_mult = params.get("vol_mult", 1.0)   # volume must be >= vol_mult * avg_vol
        use_price_confirm = params.get("use_price_confirm", True)
        use_vol_filter = params.get("use_vol_filter", True)

        close = data["close"]
        volume = data["volume"]

        obv = ta.volume.OnBalanceVolumeIndicator(
            close=close, volume=volume
        ).on_balance_volume()

        obv_ema_fast = ta.trend.EMAIndicator(close=obv, window=obv_fast).ema_indicator()
        obv_ema_slow = ta.trend.EMAIndicator(close=obv, window=obv_slow).ema_indicator()
        price_ema = ta.trend.EMAIndicator(close=close, window=price_period).ema_indicator()
        avg_vol = volume.rolling(20).mean()

        signals = []
        position = 0

        for i in range(len(data)):
            of = obv_ema_fast.iloc[i]
            os = obv_ema_slow.iloc[i]
            pe = price_ema.iloc[i]
            c = close.iloc[i]
            v = volume.iloc[i]
            av = avg_vol.iloc[i]

            if pd.isna(of) or pd.isna(os) or pd.isna(pe):
                signals.append(0)
                continue

            vol_ok = (not use_vol_filter) or (not pd.isna(av) and v >= vol_mult * av)

            obv_bull = of > os
            price_bull = c > pe

            desired = 0
            if obv_bull:
                if not use_price_confirm or price_bull:
                    desired = 1
            else:
                if not use_price_confirm or not price_bull:
                    desired = -1

            if desired != 0 and vol_ok:
                position = desired
            elif desired == 0 and position != 0:
                # OBV crossed back → exit
                position = 0

            signals.append(position)

        return self._clean_signals(pd.Series(signals, index=data.index))

    def required_indicators(self) -> list[str]:
        return ["obv", "obv_ema_fast", "obv_ema_slow", "price_ema", "avg_volume"]

    def parameter_space(self) -> dict[str, Any]:
        return {
            "obv_fast":           ("int", 5, 30),
            "obv_slow":           ("int", 15, 80),
            "price_period":       ("int", 20, 100),
            "vol_mult":           ("float", 0.8, 2.5),
            "use_price_confirm":  ("categorical", [True, False]),
            "use_vol_filter":     ("categorical", [True, False]),
        }
