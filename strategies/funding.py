"""
strategies/funding.py — Funding rate bias strategy.

Concept:
  In perpetual futures, very positive funding rates mean longs are paying
  shorts. This creates incentive for the market to push prices DOWN (shorts
  profit, demand for shorts increases). Consistently negative funding means
  the market is bearish-biased.

  We fade extreme funding: short when funding is very high (longs crowded),
  long when funding is very negative (shorts crowded).

  Funding data can be fetched separately; if unavailable, this strategy
  falls back to a synthetic proxy using price vs. spot (not implemented here)
  or can be combined with another signal as a filter.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .base import BaseStrategy


class FundingRateBias(BaseStrategy):
    """
    Funding Rate Mean Reversion Strategy.

    Expects an optional column 'funding_rate' in the OHLCV DataFrame.
    If absent, the strategy generates flat signals (no trades).

    Long  → funding rate is very negative (extreme bearish sentiment → fade)
    Short → funding rate is very positive (extreme bullish sentiment → fade)

    We also apply a z-score normalisation over a rolling window to compare
    current funding to its recent history.
    """

    name = "funding_bias"

    def generate_signals(
        self, data: pd.DataFrame, params: dict[str, Any]
    ) -> pd.Series:
        if "funding_rate" not in data.columns:
            # No funding data — return flat signals
            return pd.Series(0, index=data.index, dtype=int)

        window = params.get("zscore_window", 168)          # 1 week of 1h bars
        long_threshold = params.get("long_threshold", -2.0)  # z-score below this -> long
        short_threshold = params.get("short_threshold", 2.0) # z-score above this -> short
        hold_bars = params.get("hold_bars", 8)               # hold for N bars then re-evaluate
        use_smoothing = params.get("use_smoothing", True)
        smooth_period = params.get("smooth_period", 3)
        min_hold = params.get("min_hold_bars", 48)

        fr = data["funding_rate"].copy()
        if use_smoothing:
            fr = fr.rolling(smooth_period, min_periods=1).mean()

        fr_roll_mean = fr.rolling(window, min_periods=window // 2).mean()
        fr_roll_std = fr.rolling(window, min_periods=window // 2).std()
        zscore = (fr - fr_roll_mean) / (fr_roll_std + 1e-12)

        signals = []
        position = 0
        bars_in_trade = 0

        for i in range(len(data)):
            z = zscore.iloc[i]
            if pd.isna(z):
                signals.append(0)
                continue

            if position != 0:
                bars_in_trade += 1
                if bars_in_trade >= hold_bars:
                    position = 0
                    bars_in_trade = 0

            if position == 0:
                if z < long_threshold:
                    position = 1
                    bars_in_trade = 0
                elif z > short_threshold:
                    position = -1
                    bars_in_trade = 0

            signals.append(position)

        raw = pd.Series(signals, index=data.index, dtype=int)
        raw = self._apply_min_hold(raw, min_hold)
        return self._clean_signals(raw)

    def required_indicators(self) -> list[str]:
        return ["funding_rate", "funding_zscore"]

    def parameter_space(self) -> dict[str, Any]:
        return {
            "zscore_window":   ("int", 48, 336),
            "long_threshold":  ("float", -3.0, -1.0),
            "short_threshold": ("float", 1.0, 3.0),
            "hold_bars":       ("int", 4, 48),
            "use_smoothing":   ("categorical", [True, False]),
            "smooth_period":   ("int", 2, 8),
            "min_hold_bars":   ("int", 24, 72),
        }
