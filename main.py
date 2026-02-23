"""
main.py — Evolution Engine Orchestrator.

Runs the full research loop:

  For each generation:
    1. Select a strategy from the population
    2. Optimise its hyperparameters (Optuna + walk-forward)
    3. Backtest on full dataset
    4. Apply anti-overfitting filters
    5. Log results to SQLite
    6. Build ensemble from top-N strategies
    7. Evaluate ensemble
    8. Update leaderboard
    9. Plot results
    10. Repeat until patience exceeded or max_generations reached

Usage:
    python main.py --symbol BTC/USDT:USDT --timeframe 1h \
                   --start 2022-01-01 --end 2024-01-01 \
                   --generations 10 --capital 10000 --leverage 3
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from dataclasses import dataclass
from typing import Optional

import pandas as pd
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

import config
from config import (
    INITIAL_CAPITAL,
    DEFAULT_LEVERAGE,
    DEFAULT_TIMEFRAME,
    EVOLUTION_MAX_GENERATIONS,
    EVOLUTION_PATIENCE,
    ENSEMBLE_TOP_N,
    LEADERBOARD_SIZE,
    OPTUNA_N_TRIALS,
)
from data.downloader import DataDownloader
from engine.backtester import Backtester, BacktestConfig
from engine.performance import PerformanceMetrics
from experiments.logger import ExperimentLogger
from optimizer.tuner import StrategyOptimizer
from evolution.mixer import EnsembleBuilder, EnsembleStrategy
from strategies import STRATEGY_REGISTRY
from visualization.charts import plot_dashboard, plot_monte_carlo

console = Console()
logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s  %(levelname)-8s  %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# Evolution Engine
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class EvolutionConfig:
    symbol:       str   = "BTC/USDT:USDT"
    timeframe:    str   = DEFAULT_TIMEFRAME
    start:        str   = "2022-01-01"
    end:          str   = "2024-12-31"
    capital:      float = INITIAL_CAPITAL
    leverage:     float = DEFAULT_LEVERAGE
    max_gen:      int   = EVOLUTION_MAX_GENERATIONS
    patience:     int   = EVOLUTION_PATIENCE
    n_trials:     int   = OPTUNA_N_TRIALS
    top_n:        int   = ENSEMBLE_TOP_N
    strategies:   Optional[list[str]] = None   # None = all in registry


class EvolutionEngine:
    """
    Autonomous strategy discovery and evolution loop.
    """

    def __init__(self, evo_cfg: EvolutionConfig):
        self.cfg = evo_cfg
        self.bt_config = BacktestConfig(
            initial_capital=evo_cfg.capital,
            leverage=evo_cfg.leverage,
            timeframe=evo_cfg.timeframe,
        )
        self.backtester = Backtester(self.bt_config)
        self.optimizer  = StrategyOptimizer(
            backtest_config=self.bt_config,
            n_trials=evo_cfg.n_trials,
        )
        self.logger     = ExperimentLogger()
        self.perf       = PerformanceMetrics(timeframe=evo_cfg.timeframe)
        self.data: Optional[pd.DataFrame] = None

        self._strategy_names = (
            evo_cfg.strategies
            if evo_cfg.strategies
            else list(STRATEGY_REGISTRY.keys())
        )
        # Exclude funding if no funding column
        self._strategy_names = [
            s for s in self._strategy_names if s in STRATEGY_REGISTRY
        ]

    # ── Entry point ────────────────────────────────────────────────────────────

    def run(self):
        console.print(Panel.fit(
            "[bold cyan]Binance Futures Trading Research Framework[/bold cyan]\n"
            "[dim]Systematic strategy discovery & evolution[/dim]",
            border_style="cyan",
        ))

        # 1. Data
        self.data = self._load_data()
        if self.data.empty:
            console.print("[red]No data available — exiting.[/red]")
            return

        console.print(
            f"[green]Data loaded:[/green] {len(self.data):,} bars  "
            f"({self.data.index[0].date()} → {self.data.index[-1].date()})"
        )

        # 2. Evolution loop
        best_score = -1e9
        no_improve = 0
        best_run_id: Optional[str] = None

        for gen in range(1, self.cfg.max_gen + 1):
            console.rule(f"[bold]Generation {gen} / {self.cfg.max_gen}[/bold]")

            gen_best_score = best_score
            gen_results = []

            for strat_name in self._strategy_names:
                result = self._evaluate_strategy(strat_name, gen)
                if result:
                    gen_results.append(result)
                    if result["score"] > gen_best_score:
                        gen_best_score = result["score"]

            # Build ensemble from top strategies
            lb = self.logger.leaderboard(top_n=self.cfg.top_n)
            if len(lb) >= 2:
                ens_result = self._evaluate_ensemble(lb, gen)
                if ens_result:
                    gen_results.append(ens_result)
                    if ens_result["score"] > gen_best_score:
                        gen_best_score = ens_result["score"]

            # Print leaderboard
            self._print_generation_summary(gen, gen_results)

            # Early stopping check
            if gen_best_score > best_score + 0.01:
                best_score = gen_best_score
                no_improve = 0
                console.print(f"[green]✓ New best score: {best_score:.3f}[/green]")
            else:
                no_improve += 1
                console.print(
                    f"[yellow]No improvement {no_improve}/{self.cfg.patience}[/yellow]"
                )

            if no_improve >= self.cfg.patience:
                console.print(
                    f"[bold yellow]Early stopping at generation {gen} "
                    f"(patience={self.cfg.patience} exceeded)[/bold yellow]"
                )
                break

        # 3. Final report
        self._final_report()

    # ── Strategy evaluation ────────────────────────────────────────────────────

    def _evaluate_strategy(
        self, strat_name: str, generation: int
    ) -> Optional[dict]:
        """Optimise and evaluate a single strategy. Returns result dict."""
        console.print(f"  [cyan]Optimising:[/cyan] {strat_name} ...", end=" ")
        t0 = time.time()

        strat_cls = STRATEGY_REGISTRY[strat_name]
        strategy = strat_cls()

        try:
            opt_result = self.optimizer.optimize(strategy, self.data)
        except Exception as exc:
            console.print(f"[red]FAILED ({exc})[/red]")
            return None

        elapsed = time.time() - t0

        # Full backtest with best params
        try:
            signals = strategy.generate_signals(self.data, opt_result.best_params)
            bt_result = self.backtester.run(self.data, signals)
        except Exception as exc:
            console.print(f"[red]Backtest failed ({exc})[/red]")
            return None

        m = bt_result.metrics
        run_id = self.logger.log(
            strategy=strat_name,
            params=opt_result.best_params,
            metrics=m,
            symbol=self.cfg.symbol,
            timeframe=self.cfg.timeframe,
            generation=generation,
        )

        status = "[green]PASS[/green]" if m.passes_filters else "[red]FAIL[/red]"
        console.print(
            f"{status}  score={m.score:.3f}  sharpe={m.sharpe:.2f}  "
            f"cagr={m.cagr*100:.1f}%  dd={m.max_drawdown*100:.1f}%  "
            f"({elapsed:.0f}s)"
        )

        # Plot if strategy passes filters
        if m.passes_filters:
            plot_dashboard(
                equity=bt_result.equity,
                trades=bt_result.trades,
                buy_hold_price=self.data["close"],
                timeframe=self.cfg.timeframe,
                strategy_name=strat_name,
                save_name=f"gen{generation:02d}_{strat_name}",
                show=False,
            )

        return {
            "run_id":   run_id,
            "strategy": strat_name,
            "params":   opt_result.best_params,
            "score":    m.score,
            "metrics":  m,
            "bt_result": bt_result,
        }

    # ── Ensemble evaluation ────────────────────────────────────────────────────

    def _evaluate_ensemble(
        self, leaderboard: pd.DataFrame, generation: int
    ) -> Optional[dict]:
        """Build and evaluate a majority-vote ensemble."""
        console.print(f"  [magenta]Building ensemble[/magenta] ({len(leaderboard)} strategies) ...", end=" ")

        entries = leaderboard.to_dict("records")
        try:
            ens = EnsembleBuilder.build_majority(entries, STRATEGY_REGISTRY)
        except Exception as exc:
            console.print(f"[red]Ensemble build failed ({exc})[/red]")
            return None

        try:
            signals = ens.generate_signals(self.data, {})
            bt_result = self.backtester.run(self.data, signals)
        except Exception as exc:
            console.print(f"[red]Ensemble backtest failed ({exc})[/red]")
            return None

        m = bt_result.metrics
        run_id = self.logger.log(
            strategy=ens.name,
            params={"n_strategies": len(entries)},
            metrics=m,
            symbol=self.cfg.symbol,
            timeframe=self.cfg.timeframe,
            generation=generation,
            is_ensemble=True,
        )

        status = "[green]PASS[/green]" if m.passes_filters else "[red]FAIL[/red]"
        console.print(
            f"{status}  score={m.score:.3f}  sharpe={m.sharpe:.2f}  "
            f"cagr={m.cagr*100:.1f}%  dd={m.max_drawdown*100:.1f}%"
        )

        if m.passes_filters:
            plot_dashboard(
                equity=bt_result.equity,
                trades=bt_result.trades,
                buy_hold_price=self.data["close"],
                timeframe=self.cfg.timeframe,
                strategy_name=ens.name,
                save_name=f"gen{generation:02d}_ensemble",
                show=False,
            )
            plot_monte_carlo(
                equity=bt_result.equity,
                save_name=f"gen{generation:02d}_monte_carlo",
                show=False,
            )

        return {
            "run_id":   run_id,
            "strategy": ens.name,
            "params":   {},
            "score":    m.score,
            "metrics":  m,
            "bt_result": bt_result,
        }

    # ── Data loading ───────────────────────────────────────────────────────────

    def _load_data(self) -> pd.DataFrame:
        console.print(
            f"[cyan]Downloading:[/cyan] {self.cfg.symbol} {self.cfg.timeframe} "
            f"({self.cfg.start} → {self.cfg.end})"
        )
        try:
            dl = DataDownloader(use_cache=True)
            df = dl.fetch(
                self.cfg.symbol,
                self.cfg.timeframe,
                self.cfg.start,
                self.cfg.end,
            )
            return df
        except Exception as exc:
            console.print(f"[red]Data download failed: {exc}[/red]")
            return pd.DataFrame()

    # ── Reporting ──────────────────────────────────────────────────────────────

    def _print_generation_summary(self, gen: int, results: list[dict]):
        if not results:
            return

        table = Table(title=f"Generation {gen} Results", show_header=True)
        table.add_column("Strategy",     style="cyan",    width=26)
        table.add_column("Score",        justify="right", width=7)
        table.add_column("Sharpe",       justify="right", width=7)
        table.add_column("CAGR",         justify="right", width=8)
        table.add_column("Max DD",       justify="right", width=8)
        table.add_column("Win%",         justify="right", width=6)
        table.add_column("#Trades",      justify="right", width=8)
        table.add_column("Status",       width=6)

        for r in sorted(results, key=lambda x: x["score"], reverse=True):
            m = r["metrics"]
            status = "[green]✓[/green]" if m.passes_filters else "[red]✗[/red]"
            table.add_row(
                r["strategy"][:25],
                f"{r['score']:.3f}",
                f"{m.sharpe:.2f}",
                f"{m.cagr*100:.1f}%",
                f"{m.max_drawdown*100:.1f}%",
                f"{m.win_rate*100:.1f}%",
                str(m.n_trades),
                status,
            )

        console.print(table)

    def _final_report(self):
        console.rule("[bold green]Final Report[/bold green]")
        self.logger.print_leaderboard(top_n=LEADERBOARD_SIZE)

        best = self.logger.best(symbol=self.cfg.symbol)
        if best:
            console.print(Panel.fit(
                f"[bold green]Best Strategy Found[/bold green]\n"
                f"Name:         {best['strategy']}\n"
                f"Score:        {best['score']:.4f}\n"
                f"Sharpe:       {best['sharpe']:.2f}\n"
                f"CAGR:         {best['cagr']*100:.1f}%\n"
                f"Max Drawdown: {best['max_drawdown']*100:.1f}%\n"
                f"Win Rate:     {best['win_rate']*100:.1f}%\n"
                f"# Trades:     {int(best['n_trades'])}",
                border_style="green",
            ))

        # Export full results
        export_path = config.EXPERIMENTS_DIR / "all_experiments.csv"
        self.logger.to_csv(str(export_path))
        console.print(f"[dim]Results exported → {export_path}[/dim]")


# ═══════════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Binance Futures Research Framework — Evolution Engine",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--symbol",      default="BTC/USDT:USDT",  help="Futures symbol")
    p.add_argument("--timeframe",   default="1h",             help="Candle timeframe")
    p.add_argument("--start",       default="2022-01-01",     help="Start date (YYYY-MM-DD)")
    p.add_argument("--end",         default="2024-12-31",     help="End date (YYYY-MM-DD)")
    p.add_argument("--capital",     default=10_000.0, type=float, help="Initial capital USDT")
    p.add_argument("--leverage",    default=3.0,      type=float, help="Max leverage")
    p.add_argument("--generations", default=10,       type=int,   help="Max generations")
    p.add_argument("--patience",    default=5,        type=int,   help="Early stop patience")
    p.add_argument("--trials",      default=50,       type=int,   help="Optuna trials per strategy")
    p.add_argument("--strategies",  nargs="*", default=None,
                   help="Specific strategy names to test (default: all)")
    return p.parse_args()


def main():
    args = parse_args()

    evo_cfg = EvolutionConfig(
        symbol=args.symbol,
        timeframe=args.timeframe,
        start=args.start,
        end=args.end,
        capital=args.capital,
        leverage=args.leverage,
        max_gen=args.generations,
        patience=args.patience,
        n_trials=args.trials,
        strategies=args.strategies,
    )

    engine = EvolutionEngine(evo_cfg)
    engine.run()


if __name__ == "__main__":
    main()
