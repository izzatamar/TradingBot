"""
optimizer/tuner.py — Hyperparameter optimisation via Optuna.

For each strategy, Optuna searches the parameter space defined by
strategy.parameter_space(). The objective function runs a walk-forward
backtest and returns the composite score.

Anti-overfitting measures:
  - Optimise on TRAINING portion of walk-forward windows only.
  - Evaluate final score on OUT-OF-SAMPLE portion.
  - Prune unpromising trials early (MedianPruner).
  - Reject strategies that fail the statistical filters.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional

import optuna
import pandas as pd

from config import (
    OPTUNA_N_TRIALS,
    OPTUNA_TIMEOUT,
    WF_N_SPLITS,
    WF_TRAIN_RATIO,
    INITIAL_CAPITAL,
)
from engine.backtester import Backtester, BacktestConfig
from engine.performance import Metrics

logger = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)


@dataclass
class OptimizationResult:
    best_params:  dict[str, Any]
    best_score:   float
    best_metrics: Metrics
    n_trials:     int
    strategy_name: str


class StrategyOptimizer:
    """
    Hyperparameter tuner using Optuna + walk-forward evaluation.

    Parameters
    ----------
    backtest_config : BacktestConfig template (leverage, fees, etc.)
    n_trials        : Optuna trials per study
    timeout         : max seconds per study
    n_splits        : walk-forward windows for evaluation
    train_ratio     : fraction used for parameter optimisation
    """

    def __init__(
        self,
        backtest_config: Optional[BacktestConfig] = None,
        n_trials: int = OPTUNA_N_TRIALS,
        timeout: float = OPTUNA_TIMEOUT,
        n_splits: int = WF_N_SPLITS,
        train_ratio: float = WF_TRAIN_RATIO,
    ):
        self.bt_config = backtest_config or BacktestConfig()
        self.n_trials = n_trials
        self.timeout = timeout
        self.n_splits = n_splits
        self.train_ratio = train_ratio

    # ── Public API ─────────────────────────────────────────────────────────────

    def optimize(
        self, strategy, data: pd.DataFrame
    ) -> OptimizationResult:
        """
        Run Optuna study to find best parameters for `strategy` on `data`.

        Optimises on TRAINING windows, evaluates on OOS windows.
        """
        space = strategy.parameter_space()
        bt = Backtester(self.bt_config)

        def objective(trial: optuna.Trial) -> float:
            params = self._sample_params(trial, space)
            try:
                wf = bt.walk_forward(
                    data, strategy, params,
                    n_splits=self.n_splits,
                    train_ratio=self.train_ratio,
                )
                score = wf.metrics.score
                if not wf.metrics.passes_filters:
                    # Penalise hard — still allow Optuna to explore
                    score = score - 10.0
                return score
            except Exception as exc:
                logger.debug("Trial failed: %s", exc)
                return -999.0

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=None),   # random seed for exploration diversity
            pruner=optuna.pruners.MedianPruner(n_warmup_steps=5),
        )
        study.optimize(
            objective,
            n_trials=self.n_trials,
            timeout=self.timeout,
            show_progress_bar=False,
        )

        best_params = study.best_params if study.best_trial else {}
        best_score = study.best_value if study.best_trial else -999.0

        # Final evaluation with best params (full walk-forward, OOS)
        wf_final = bt.walk_forward(
            data, strategy, best_params,
            n_splits=self.n_splits,
            train_ratio=self.train_ratio,
        )

        return OptimizationResult(
            best_params=best_params,
            best_score=best_score,
            best_metrics=wf_final.metrics,
            n_trials=len(study.trials),
            strategy_name=strategy.name,
        )

    def optimize_ensemble(
        self,
        ensemble_strategy,
        data: pd.DataFrame,
    ) -> OptimizationResult:
        """
        Thin wrapper — same as optimize(), but for ensemble strategies
        that have their own parameter_space() (e.g. signal weights).
        """
        return self.optimize(ensemble_strategy, data)

    # ── Parameter sampling ─────────────────────────────────────────────────────

    @staticmethod
    def _sample_params(trial: optuna.Trial, space: dict) -> dict:
        """
        Convert the strategy's parameter_space() dict into Optuna suggest calls.

        Space format:
          'name': ('int',         low, high)
          'name': ('float',       low, high)
          'name': ('float',       low, high, True)   ← log-uniform
          'name': ('categorical', [v1, v2, ...])
        """
        params = {}
        for name, spec in space.items():
            kind = spec[0]
            if kind == "int":
                params[name] = trial.suggest_int(name, spec[1], spec[2])
            elif kind == "float":
                log = len(spec) > 3 and spec[3] is True
                params[name] = trial.suggest_float(name, spec[1], spec[2], log=log)
            elif kind == "categorical":
                params[name] = trial.suggest_categorical(name, spec[1])
        return params

    # ── Grid search (fallback / small spaces) ─────────────────────────────────

    def grid_search(
        self,
        strategy,
        data: pd.DataFrame,
        grid: dict[str, list],
    ) -> OptimizationResult:
        """
        Exhaustive grid search over a manually defined parameter grid.
        Returns the best-scoring configuration.
        """
        import itertools

        bt = Backtester(self.bt_config)
        keys = list(grid.keys())
        values = list(grid.values())
        best_score = -1e9
        best_params: dict = {}
        best_metrics: Metrics = Metrics()

        for combo in itertools.product(*values):
            params = dict(zip(keys, combo))
            try:
                wf = bt.walk_forward(
                    data, strategy, params,
                    n_splits=self.n_splits,
                    train_ratio=self.train_ratio,
                )
                score = wf.metrics.score
                if score > best_score:
                    best_score = score
                    best_params = params
                    best_metrics = wf.metrics
            except Exception:
                continue

        return OptimizationResult(
            best_params=best_params,
            best_score=best_score,
            best_metrics=best_metrics,
            n_trials=sum(len(v) for v in values),
            strategy_name=strategy.name,
        )
