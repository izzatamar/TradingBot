"""
evolution/regime.py — Market regime detection.

Classifies each bar into one of several market regimes:
  0 = Trending Up   (high ADX, positive trend)
  1 = Trending Down (high ADX, negative trend)
  2 = Ranging       (low ADX, low volatility)
  3 = High Volatility / Choppy

Used by the evolution engine to:
  - Select strategy best suited for current regime
  - Filter trades to regime-appropriate periods
  - Train regime-conditional ensembles
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import ta


# ── Regime labels ──────────────────────────────────────────────────────────────
TREND_UP   = 0
TREND_DOWN = 1
RANGING    = 2
VOLATILE   = 3

REGIME_NAMES = {
    TREND_UP:   "Trending Up",
    TREND_DOWN: "Trending Down",
    RANGING:    "Ranging",
    VOLATILE:   "Volatile/Choppy",
}


@dataclass
class RegimeConfig:
    adx_period:     int   = 14
    adx_trend_thr:  float = 25.0   # ADX above this → trending
    vol_period:     int   = 20
    vol_high_pct:   float = 80.0   # rolling vol percentile → volatile
    vol_low_pct:    float = 30.0   # rolling vol percentile → ranging
    trend_period:   int   = 50     # EMA for trend direction


class RegimeDetector:
    """
    Detects market regime using ADX + volatility percentile.

    Algorithm:
      1. Compute ADX (trend strength).
      2. Compute normalised ATR (volatility).
      3. Classify:
           - ADX >= threshold AND EMA positive slope → TREND_UP
           - ADX >= threshold AND EMA negative slope → TREND_DOWN
           - Normalised ATR >= high_pct              → VOLATILE
           - else                                    → RANGING
    """

    def __init__(self, config: Optional[RegimeConfig] = None):
        self.cfg = config or RegimeConfig()

    def detect(self, data: pd.DataFrame) -> pd.Series:
        """
        Returns integer Series with regime labels aligned to data.index.
        """
        cfg = self.cfg
        close = data["close"]
        high = data["high"]
        low = data["low"]

        adx_ind = ta.trend.ADXIndicator(
            high=high, low=low, close=close, window=cfg.adx_period
        )
        adx = adx_ind.adx()
        di_plus  = adx_ind.adx_pos()
        di_minus = adx_ind.adx_neg()

        atr = ta.volatility.AverageTrueRange(
            high=high, low=low, close=close, window=cfg.vol_period
        ).average_true_range()

        # Normalise ATR by price (%)
        norm_atr = atr / close * 100

        # Rolling percentile of norm_atr (0–100)
        atr_pct = norm_atr.rolling(200, min_periods=50).rank(pct=True) * 100

        ema_trend = ta.trend.EMAIndicator(
            close=close, window=cfg.trend_period
        ).ema_indicator()
        ema_slope = ema_trend.diff()

        regimes = pd.Series(RANGING, index=data.index, dtype=int)

        for i in range(len(data)):
            adx_v  = adx.iloc[i]
            atr_p  = atr_pct.iloc[i]
            slope  = ema_slope.iloc[i]
            dip    = di_plus.iloc[i]
            dim    = di_minus.iloc[i]

            if pd.isna(adx_v) or pd.isna(atr_p):
                regimes.iloc[i] = RANGING
                continue

            if atr_p >= cfg.vol_high_pct:
                regimes.iloc[i] = VOLATILE
            elif adx_v >= cfg.adx_trend_thr:
                if not pd.isna(slope) and slope > 0:
                    regimes.iloc[i] = TREND_UP
                else:
                    regimes.iloc[i] = TREND_DOWN
            else:
                regimes.iloc[i] = RANGING

        return regimes

    def regime_stats(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Return summary statistics per regime.
        """
        regimes = self.detect(data)
        returns = data["close"].pct_change()
        df = pd.DataFrame({"regime": regimes, "return": returns})
        stats = df.groupby("regime")["return"].agg(
            ["mean", "std", "count"]
        )
        stats.index = [REGIME_NAMES.get(i, str(i)) for i in stats.index]
        stats["sharpe_proxy"] = stats["mean"] / (stats["std"] + 1e-10) * np.sqrt(8760)
        return stats

    @staticmethod
    def filter_by_regime(
        signals: pd.Series,
        regimes: pd.Series,
        allowed_regimes: list[int],
    ) -> pd.Series:
        """
        Zero out signals in bars that are not in allowed_regimes.
        """
        mask = regimes.isin(allowed_regimes)
        filtered = signals.copy()
        filtered[~mask] = 0
        return filtered
