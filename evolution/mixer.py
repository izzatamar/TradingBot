"""
evolution/mixer.py — Strategy signal combination and ensemble building.

Methods:
  1. Majority voting   — take the majority direction across strategies
  2. Weighted average  — weighted sum of signals, threshold to ±1
  3. Stacked ensemble  — train a logistic regressor on strategy signals
  4. Regime routing    — select best strategy per market regime

The EnsembleBuilder wraps the above and presents a strategy-compatible
interface (generate_signals / parameter_space) so it can be optimised
and backtested like any individual strategy.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from strategies.base import BaseStrategy
from evolution.regime import RegimeDetector, TREND_UP, TREND_DOWN, RANGING, VOLATILE

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# Signal mixing utilities
# ═══════════════════════════════════════════════════════════════════════════════

class SignalMixer:
    """Low-level utilities for combining multiple signal series."""

    @staticmethod
    def majority_vote(
        signals: list[pd.Series],
        weights: Optional[list[float]] = None,
        threshold: float = 0.5,
    ) -> pd.Series:
        """
        Combine signals by weighted majority vote.

        Returns 1 if weighted long votes > threshold,
               -1 if weighted short votes > threshold,
                0 otherwise (disagreement / neutral).

        Parameters
        ----------
        signals   : list of int Series with values {-1, 0, 1}
        weights   : optional list of floats (must sum > 0), default uniform
        threshold : fraction of total weight needed to decide direction
        """
        if not signals:
            raise ValueError("Empty signals list")

        n = len(signals)
        if weights is None:
            weights = [1.0 / n] * n
        else:
            total = sum(weights)
            weights = [w / total for w in weights]

        # Align all series to the first index
        idx = signals[0].index
        arr = np.column_stack([s.reindex(idx).fillna(0).values for s in signals])
        w = np.array(weights)

        long_score  = ((arr == 1)  * w).sum(axis=1)
        short_score = ((arr == -1) * w).sum(axis=1)

        result = np.zeros(len(idx), dtype=int)
        result[long_score  > threshold] =  1
        result[short_score > threshold] = -1

        return pd.Series(result, index=idx)

    @staticmethod
    def weighted_average(
        signals: list[pd.Series],
        weights: list[float],
        long_thr: float = 0.3,
        short_thr: float = -0.3,
    ) -> pd.Series:
        """
        Weighted average of signals, thresholded to produce {-1, 0, 1}.
        """
        idx = signals[0].index
        arr = np.column_stack([s.reindex(idx).fillna(0).values for s in signals])
        w = np.array(weights) / sum(weights)
        avg = arr @ w

        result = np.zeros(len(idx), dtype=int)
        result[avg >= long_thr]  =  1
        result[avg <= short_thr] = -1
        return pd.Series(result, index=idx)

    @staticmethod
    def intersect(signals: list[pd.Series]) -> pd.Series:
        """
        Only trade when ALL strategies agree on the same direction.
        Very conservative — fewer trades but higher precision.
        """
        idx = signals[0].index
        arr = np.column_stack([s.reindex(idx).fillna(0).values for s in signals])
        result = np.zeros(len(idx), dtype=int)
        all_long  = (arr == 1).all(axis=1)
        all_short = (arr == -1).all(axis=1)
        result[all_long]  =  1
        result[all_short] = -1
        return pd.Series(result, index=idx)


# ═══════════════════════════════════════════════════════════════════════════════
# Ensemble Builder (strategy-compatible)
# ═══════════════════════════════════════════════════════════════════════════════

class EnsembleStrategy(BaseStrategy):
    """
    An ensemble of multiple strategies that acts as a single strategy.
    Compatible with the optimiser and backtester.
    """

    name = "ensemble"

    def __init__(
        self,
        strategies: list[BaseStrategy],
        params_list: list[dict],
        method: str = "majority_vote",
        weights: Optional[list[float]] = None,
    ):
        self.strategies = strategies
        self.params_list = params_list
        self.method = method
        self._weights = weights or [1.0] * len(strategies)
        self.name = f"ensemble_{method}_{len(strategies)}x"

    def generate_signals(
        self, data: pd.DataFrame, params: dict[str, Any]
    ) -> pd.Series:
        weight_keys = [f"w_{i}" for i in range(len(self.strategies))]
        weights = [params.get(k, self._weights[i]) for i, k in enumerate(weight_keys)]
        long_thr  = params.get("long_thr", 0.3)
        short_thr = params.get("short_thr", -0.3)

        sub_signals = []
        for strat, sp in zip(self.strategies, self.params_list):
            try:
                sig = strat.generate_signals(data, sp)
                sub_signals.append(sig)
            except Exception as exc:
                logger.warning("Strategy %s failed: %s", strat.name, exc)

        if not sub_signals:
            return pd.Series(0, index=data.index, dtype=int)

        if self.method == "majority_vote":
            return SignalMixer.majority_vote(sub_signals, weights)
        elif self.method == "weighted_average":
            return SignalMixer.weighted_average(sub_signals, weights, long_thr, short_thr)
        elif self.method == "intersect":
            return SignalMixer.intersect(sub_signals)
        else:
            return SignalMixer.majority_vote(sub_signals, weights)

    def required_indicators(self) -> list[str]:
        inds = []
        for s in self.strategies:
            inds.extend(s.required_indicators())
        return list(dict.fromkeys(inds))

    def parameter_space(self) -> dict[str, Any]:
        space: dict = {}
        for i in range(len(self.strategies)):
            space[f"w_{i}"] = ("float", 0.1, 2.0)
        space["long_thr"]  = ("float", 0.2, 0.6)
        space["short_thr"] = ("float", -0.6, -0.2)
        return space


# ═══════════════════════════════════════════════════════════════════════════════
# Regime-Routing Ensemble
# ═══════════════════════════════════════════════════════════════════════════════

class RegimeRoutingStrategy(BaseStrategy):
    """
    Routes to the best strategy for each regime.

    regime_map: {regime_id: (strategy, params)}
    """

    name = "regime_routing"

    def __init__(
        self,
        regime_map: dict[int, tuple[BaseStrategy, dict]],
        detector_config=None,
    ):
        self.regime_map = regime_map
        self.detector = RegimeDetector(detector_config)

    def generate_signals(
        self, data: pd.DataFrame, params: dict[str, Any]
    ) -> pd.Series:
        regimes = self.detector.detect(data)
        result = pd.Series(0, index=data.index, dtype=int)

        for regime_id, (strat, sp) in self.regime_map.items():
            mask = regimes == regime_id
            if not mask.any():
                continue
            regime_data = data[mask]
            try:
                sig = strat.generate_signals(data, sp)  # generate on full data for warmup
                result[mask] = sig.reindex(data.index).fillna(0)[mask]
            except Exception as exc:
                logger.warning("Regime %d strategy failed: %s", regime_id, exc)

        return self._clean_signals(result)

    def required_indicators(self) -> list[str]:
        return ["adx", "regime"]

    def parameter_space(self) -> dict[str, Any]:
        return {}  # Routing is fixed; inner strategies have their own spaces


# ═══════════════════════════════════════════════════════════════════════════════
# EnsembleBuilder — builds ensembles from a leaderboard
# ═══════════════════════════════════════════════════════════════════════════════

class EnsembleBuilder:
    """
    Constructs ensembles from the top-N strategies in the leaderboard.
    """

    @staticmethod
    def build_majority(
        top_entries: list[dict],
        strategy_registry: dict,
    ) -> EnsembleStrategy:
        """
        Build a majority-vote ensemble from leaderboard entries.

        Parameters
        ----------
        top_entries       : list of dicts from ExperimentLogger.leaderboard()
        strategy_registry : {name: StrategyClass} mapping
        """
        strategies = []
        params_list = []
        weights = []

        for entry in top_entries:
            sname = entry.get("strategy")
            if sname not in strategy_registry:
                continue
            strat = strategy_registry[sname]()
            strategies.append(strat)
            params_list.append(entry.get("params", {}))
            weights.append(max(entry.get("score", 1.0), 0.1))

        if not strategies:
            raise ValueError("No valid strategies to build ensemble")

        return EnsembleStrategy(
            strategies=strategies,
            params_list=params_list,
            method="majority_vote",
            weights=weights,
        )

    @staticmethod
    def build_weighted(
        top_entries: list[dict],
        strategy_registry: dict,
        long_thr: float = 0.3,
        short_thr: float = -0.3,
    ) -> EnsembleStrategy:
        """Build a weighted-average ensemble."""
        strategies = []
        params_list = []
        weights = []

        for entry in top_entries:
            sname = entry.get("strategy")
            if sname not in strategy_registry:
                continue
            strat = strategy_registry[sname]()
            strategies.append(strat)
            params_list.append(entry.get("params", {}))
            weights.append(max(entry.get("score", 1.0), 0.1))

        ens = EnsembleStrategy(
            strategies=strategies,
            params_list=params_list,
            method="weighted_average",
            weights=weights,
        )
        return ens
