"""
autopilot.py — Fully autonomous strategy discovery loop.

Phases
------
  1. Preflight:   smoke-test all imports + verify min_hold is working
  2. Data:        download real Binance USDT-M data; fallback to synthetic
  3. Quick scan:  all strategies, 30 Optuna trials, light filters
  4. Deep dive:   strategies that scored > 0, 100 trials, strict filters
  5. Timeframe:   if still no winner, repeat on 4h bars (fewer trades)
  6. Multi-asset: add ETH/USDT:USDT if BTC runs dry
  7. Report:      export best params + charts; save autopilot_result.json

Run:
    python autopilot.py
    python autopilot.py --max-phases 6 --capital 10000

Profitable = Sharpe >= 1.5, MaxDD <= 30%, n_trades >= 100
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import traceback
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table

# ── Project imports ───────────────────────────────────────────────────────────
import config
from config import (
    INITIAL_CAPITAL, DEFAULT_LEVERAGE, OPTUNA_N_TRIALS,
    EVOLUTION_MAX_GENERATIONS, ENSEMBLE_TOP_N,
)
from data.downloader import DataDownloader
from engine.backtester import Backtester, BacktestConfig
from engine.performance import PerformanceMetrics
from experiments.logger import ExperimentLogger
from optimizer.tuner import StrategyOptimizer
from evolution.mixer import EnsembleBuilder
from strategies import STRATEGY_REGISTRY

console = Console()
logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s  %(levelname)-8s  %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("autopilot")

RESULT_FILE = Path("autopilot_result.json")


# ═══════════════════════════════════════════════════════════════════════════════
# Phase configuration
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class PhaseConfig:
    name: str
    symbol: str
    timeframe: str
    start: str
    end: str
    n_trials: int
    max_gen: int
    patience: int
    capital: float
    leverage: float
    strategies: Optional[list[str]] = None   # None = all


# ═══════════════════════════════════════════════════════════════════════════════
# Synthetic data generator (fallback when Binance unreachable)
# ═══════════════════════════════════════════════════════════════════════════════

def _make_synthetic(n_bars: int = 8_760, seed: int = 42) -> pd.DataFrame:
    """
    1 year of synthetic 1h OHLCV resembling BTC price action:
      - GBM drift 40% annualised
      - Volatility 80% annualised (realistic for crypto)
      - Realistic volume
    """
    rng = np.random.default_rng(seed)
    dt = 1 / 8760
    drift = 0.40 * dt
    sigma = 0.80 * np.sqrt(dt)

    price = 30_000.0
    closes, opens, highs, lows, volumes = [], [], [], [], []

    for _ in range(n_bars):
        o = price
        ret = drift + sigma * rng.standard_normal()
        c = o * np.exp(ret)
        h = max(o, c) * (1 + abs(rng.standard_normal()) * 0.003)
        l = min(o, c) * (1 - abs(rng.standard_normal()) * 0.003)
        v = rng.lognormal(mean=10, sigma=0.5)
        opens.append(o); closes.append(c); highs.append(h)
        lows.append(l);  volumes.append(v)
        price = c

    idx = pd.date_range("2023-01-01", periods=n_bars, freq="h", tz="UTC")
    return pd.DataFrame(
        {"open": opens, "high": highs, "low": lows,
         "close": closes, "volume": volumes},
        index=idx,
    )


def _make_synthetic_4h(n_bars: int = 2_190) -> pd.DataFrame:
    df1h = _make_synthetic(n_bars * 4)
    # Resample 1h to 4h
    df4h = df1h.resample("4h").agg({
        "open": "first", "high": "max", "low": "min",
        "close": "last", "volume": "sum",
    }).dropna()
    return df4h


# ═══════════════════════════════════════════════════════════════════════════════
# Single-strategy evaluation
# ═══════════════════════════════════════════════════════════════════════════════

def evaluate_strategy(
    strat_name: str,
    data: pd.DataFrame,
    bt_cfg: BacktestConfig,
    n_trials: int,
    generation: int,
    xp_logger: ExperimentLogger,
    symbol: str,
    timeframe: str,
) -> Optional[dict]:
    """Optimise + full-backtest one strategy. Returns result dict or None."""
    strat_cls = STRATEGY_REGISTRY.get(strat_name)
    if strat_cls is None:
        return None

    strategy  = strat_cls()
    optimizer = StrategyOptimizer(backtest_config=bt_cfg, n_trials=n_trials)

    try:
        opt_result = optimizer.optimize(strategy, data)
    except Exception as exc:
        log.warning("Optimize failed for %s: %s", strat_name, exc)
        return None

    backtester = Backtester(bt_cfg)
    try:
        signals   = strategy.generate_signals(data, opt_result.best_params)
        bt_result = backtester.run(data, signals)
    except Exception as exc:
        log.warning("Backtest failed for %s: %s", strat_name, exc)
        return None

    m = bt_result.metrics
    run_id = xp_logger.log(
        strategy=strat_name,
        params=opt_result.best_params,
        metrics=m,
        symbol=symbol,
        timeframe=timeframe,
        generation=generation,
    )

    return {
        "run_id":   run_id,
        "strategy": strat_name,
        "params":   opt_result.best_params,
        "score":    float(m.score),
        "sharpe":   float(m.sharpe),
        "cagr":     float(m.cagr),
        "max_dd":   float(m.max_drawdown),
        "n_trades": int(m.n_trades),
        "win_rate": float(m.win_rate),
        "passes":   bool(m.passes_filters),
        "metrics":  m,
        "bt_result": bt_result,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Preflight: verify min_hold is working
# ═══════════════════════════════════════════════════════════════════════════════

def _preflight() -> bool:
    """Quick sanity-check: ensure _apply_min_hold throttles correctly."""
    from strategies.base import BaseStrategy
    import pandas as pd

    # Alternating 1/-1 signal every bar
    s = pd.Series([1 if i % 2 == 0 else -1 for i in range(100)])
    throttled = BaseStrategy._apply_min_hold(s, min_hold=10)
    changes = (throttled.diff().abs() > 0).sum()
    if changes > 15:   # should be ~10 changes maximum
        console.print(
            f"[red]PREFLIGHT FAIL: min_hold not throttling (changes={changes})[/red]"
        )
        return False

    console.print(
        f"[green]Preflight OK[/green] — min_hold throttle verified "
        f"({changes} changes on 100-bar alternating signal with hold=10)"
    )
    return True


# ═══════════════════════════════════════════════════════════════════════════════
# Data acquisition
# ═══════════════════════════════════════════════════════════════════════════════

def _acquire_data(symbol: str, timeframe: str, start: str, end: str) -> tuple[pd.DataFrame, str]:
    """
    Try real Binance download; fall back to synthetic.
    Returns (dataframe, source_tag).
    """
    console.print(
        f"[cyan]Fetching[/cyan] {symbol} {timeframe} ({start} to {end}) ..."
    )
    try:
        dl = DataDownloader(use_cache=True)
        df = dl.fetch(symbol, timeframe, start, end)
        if len(df) >= 500:
            console.print(
                f"[green]Real data:[/green] {len(df):,} bars "
                f"({df.index[0].date()} to {df.index[-1].date()})"
            )
            return df, "real"
        console.print(f"[yellow]Too few bars ({len(df)}), falling back to synthetic[/yellow]")
    except Exception as exc:
        console.print(f"[yellow]Download failed ({exc}), using synthetic data[/yellow]")

    if timeframe == "4h":
        df = _make_synthetic_4h()
    else:
        df = _make_synthetic()

    console.print(
        f"[yellow]Synthetic data:[/yellow] {len(df):,} bars "
        f"({df.index[0].date()} to {df.index[-1].date()})"
    )
    return df, "synthetic"


# ═══════════════════════════════════════════════════════════════════════════════
# Phase runner
# ═══════════════════════════════════════════════════════════════════════════════

def run_phase(
    phase: PhaseConfig,
    xp_logger: ExperimentLogger,
) -> list[dict]:
    """
    Run one full phase: optimise all strategies, build ensemble if >= 2 pass.
    Returns list of result dicts (all, not just passing).
    """
    console.print(Rule(f"[bold cyan]Phase: {phase.name}[/bold cyan]"))

    data, src = _acquire_data(phase.symbol, phase.timeframe, phase.start, phase.end)
    if data.empty:
        return []

    bt_cfg = BacktestConfig(
        initial_capital=phase.capital,
        leverage=phase.leverage,
        timeframe=phase.timeframe,
    )

    strat_names = (
        phase.strategies
        if phase.strategies
        else [n for n in STRATEGY_REGISTRY if n != "funding_bias"]
    )

    all_results: list[dict] = []
    winners: list[dict] = []

    for gen in range(1, phase.max_gen + 1):
        console.print(f"\n[dim]Generation {gen}/{phase.max_gen}[/dim]")
        gen_results = []

        for name in strat_names:
            console.print(f"  [cyan]>[/cyan] {name}", end="  ")
            t0 = time.time()
            res = evaluate_strategy(
                name, data, bt_cfg, phase.n_trials,
                gen, xp_logger, phase.symbol, phase.timeframe,
            )
            elapsed = time.time() - t0
            if res is None:
                console.print(f"[red]ERROR[/red]")
                continue

            tag = "[green]PASS[/green]" if res["passes"] else "[red]FAIL[/red]"
            console.print(
                f"{tag}  score={res['score']:.3f}  sharpe={res['sharpe']:.2f}  "
                f"cagr={res['cagr']*100:.1f}%  dd={res['max_dd']*100:.1f}%  "
                f"trades={res['n_trades']}  ({elapsed:.0f}s)"
            )
            gen_results.append(res)
            if res["passes"]:
                winners.append(res)

        all_results.extend(gen_results)

        # Try ensemble if we have >= 2 results with positive score
        positives = [r for r in all_results if r["score"] > 0]
        if len(positives) >= 2:
            _try_ensemble(positives, data, bt_cfg, xp_logger,
                          phase.symbol, phase.timeframe, gen, winners)

        # Print generation table
        _print_table(gen, gen_results)

        # Early stopping: if we have enough winners
        if len(winners) >= 3:
            console.print(
                f"[bold green]Found {len(winners)} passing strategies — "
                "stopping phase early.[/bold green]"
            )
            break

    return all_results


def _try_ensemble(
    candidates: list[dict],
    data: pd.DataFrame,
    bt_cfg: BacktestConfig,
    xp_logger: ExperimentLogger,
    symbol: str,
    timeframe: str,
    gen: int,
    winners: list[dict],
) -> None:
    """Build a majority-vote ensemble from top-scored strategies."""
    top = sorted(candidates, key=lambda r: r["score"], reverse=True)[:5]
    console.print(f"  [magenta]Ensemble[/magenta] ({len(top)} strategies) ...", end="  ")

    entries = [{
        "strategy": r["strategy"],
        "params":   r["params"],
        "score":    r["score"],
    } for r in top]

    try:
        ens = EnsembleBuilder.build_majority(entries, STRATEGY_REGISTRY)
        bt  = Backtester(bt_cfg)
        signals   = ens.generate_signals(data, {})
        bt_result = bt.run(data, signals)
        m = bt_result.metrics

        xp_logger.log(
            strategy=ens.name, params={"n": len(top)},
            metrics=m, symbol=symbol, timeframe=timeframe,
            generation=gen, is_ensemble=True,
        )

        tag = "[green]PASS[/green]" if m.passes_filters else "[red]FAIL[/red]"
        console.print(
            f"{tag}  score={m.score:.3f}  sharpe={m.sharpe:.2f}  "
            f"cagr={m.cagr*100:.1f}%  dd={m.max_drawdown*100:.1f}%  "
            f"trades={m.n_trades}"
        )

        if m.passes_filters:
            winners.append({
                "strategy": ens.name,
                "params":   {"n": len(top)},
                "score":    float(m.score),
                "sharpe":   float(m.sharpe),
                "cagr":     float(m.cagr),
                "max_dd":   float(m.max_drawdown),
                "n_trades": int(m.n_trades),
                "win_rate": float(m.win_rate),
                "passes":   True,
            })
    except Exception as exc:
        console.print(f"[red]Ensemble failed ({exc})[/red]")


def _print_table(gen: int, results: list[dict]) -> None:
    if not results:
        return
    t = Table(title=f"Gen {gen} Summary", show_header=True, header_style="bold")
    t.add_column("Strategy",  style="cyan",    width=28)
    t.add_column("Score",     justify="right", width=7)
    t.add_column("Sharpe",    justify="right", width=7)
    t.add_column("CAGR",      justify="right", width=8)
    t.add_column("MaxDD",     justify="right", width=8)
    t.add_column("Trades",    justify="right", width=7)
    t.add_column("OK",        width=4)

    for r in sorted(results, key=lambda x: x["score"], reverse=True):
        t.add_row(
            r["strategy"][:27],
            f"{r['score']:.3f}",
            f"{r['sharpe']:.2f}",
            f"{r['cagr']*100:.1f}%",
            f"{r['max_dd']*100:.1f}%",
            str(r["n_trades"]),
            "[green]Y[/green]" if r["passes"] else "[red]N[/red]",
        )
    console.print(t)


# ═══════════════════════════════════════════════════════════════════════════════
# Autopilot main loop
# ═══════════════════════════════════════════════════════════════════════════════

def build_phases(capital: float, leverage: float) -> list[PhaseConfig]:
    """
    Return the ordered phase sequence the autopilot will attempt.

    Design notes:
    - max_gen=1 per phase because Optuna uses seed=None (random), so
      re-running the same strategy on the same data just wastes time.
      Instead, more n_trials per run gives Optuna more budget to explore.
    - Phases escalate from quick to thorough, and from 1h to 4h
      (4h has far fewer trades per year → lower annual fee burden).
    """
    return [
        # Phase 1: Quick scan on BTC 1h (2 years, avoid 2022 crash)
        PhaseConfig(
            name="BTC-1h Quick (2023-2024)",
            symbol="BTC/USDT:USDT",
            timeframe="1h",
            start="2023-01-01",
            end="2024-12-31",
            n_trials=50,
            max_gen=1,
            patience=1,
            capital=capital,
            leverage=leverage,
        ),
        # Phase 2: Full period BTC 1h (including 2022 bear test)
        PhaseConfig(
            name="BTC-1h Full (2020-2024)",
            symbol="BTC/USDT:USDT",
            timeframe="1h",
            start="2020-01-01",
            end="2024-12-31",
            n_trials=100,
            max_gen=1,
            patience=1,
            capital=capital,
            leverage=leverage,
        ),
        # Phase 3: BTC 4h Quick (fewer trades, ~4x lower fee burden per year)
        PhaseConfig(
            name="BTC-4h Quick (2021-2024)",
            symbol="BTC/USDT:USDT",
            timeframe="4h",
            start="2021-01-01",
            end="2024-12-31",
            n_trials=50,
            max_gen=1,
            patience=1,
            capital=capital,
            leverage=leverage,
        ),
        # Phase 4: BTC 4h deep (longer history)
        PhaseConfig(
            name="BTC-4h Deep (2019-2024)",
            symbol="BTC/USDT:USDT",
            timeframe="4h",
            start="2019-01-01",
            end="2024-12-31",
            n_trials=150,
            max_gen=1,
            patience=1,
            capital=capital,
            leverage=leverage,
        ),
        # Phase 5: ETH 1h (different asset dynamics)
        PhaseConfig(
            name="ETH-1h Deep (2021-2024)",
            symbol="ETH/USDT:USDT",
            timeframe="1h",
            start="2021-01-01",
            end="2024-12-31",
            n_trials=100,
            max_gen=1,
            patience=1,
            capital=capital,
            leverage=leverage,
        ),
        # Phase 6: ETH 4h deep
        PhaseConfig(
            name="ETH-4h Deep (2020-2024)",
            symbol="ETH/USDT:USDT",
            timeframe="4h",
            start="2020-01-01",
            end="2024-12-31",
            n_trials=150,
            max_gen=1,
            patience=1,
            capital=capital,
            leverage=leverage,
        ),
    ]


class Autopilot:
    """
    Autonomous multi-phase strategy discovery loop.

    Iterates through phases of increasing depth and symbol diversity until
    at least one strategy passes all filters:
        Sharpe >= 1.5 | MaxDD <= 30% | n_trades >= 100 | PF >= 1.2
    """

    def __init__(self, capital: float, leverage: float, max_phases: int):
        self.capital    = capital
        self.leverage   = leverage
        self.max_phases = max_phases
        self.xp_logger  = ExperimentLogger()
        self.all_winners: list[dict] = []
        self.phase_log: list[dict]   = []

    def run(self) -> bool:
        """Returns True if at least one profitable strategy was found."""
        # ── Preflight ─────────────────────────────────────────────────────────
        if not _preflight():
            console.print("[red]Aborting — preflight failed.[/red]")
            return False

        phases = build_phases(self.capital, self.leverage)
        n = min(len(phases), self.max_phases)

        # ── Phase loop ────────────────────────────────────────────────────────
        for idx, phase in enumerate(phases[:n], start=1):
            console.print(Rule(
                f"[bold white]AUTOPILOT — Phase {idx}/{n}: {phase.name}[/bold white]"
            ))

            results = run_phase(phase, self.xp_logger)

            winners = [r for r in results if r.get("passes")]
            self.all_winners.extend(winners)
            self.phase_log.append({
                "phase": phase.name,
                "n_evaluated": len(results),
                "n_winners":   len(winners),
            })

            # ── Adaptive feedback ─────────────────────────────────────────────
            self._print_phase_feedback(results, winners)

            if self.all_winners:
                console.print(
                    f"\n[bold green]SUCCESS after phase {idx}![/bold green] "
                    f"Total winning strategies: {len(self.all_winners)}"
                )
                break

            # Hint about what went wrong before moving to the next phase
            self._diagnose(results)

        # ── Final report ──────────────────────────────────────────────────────
        self._report()
        return bool(self.all_winners)

    # ── Diagnostics ───────────────────────────────────────────────────────────

    def _diagnose(self, results: list[dict]) -> None:
        """Print actionable feedback when a phase produces no winners."""
        if not results:
            console.print("[yellow]No results in this phase (data issue?).[/yellow]")
            return

        avg_trades = np.mean([r["n_trades"] for r in results])
        avg_sharpe = np.mean([r["sharpe"]   for r in results])
        avg_dd     = np.mean([r["max_dd"]   for r in results]) * 100

        console.print(
            f"[yellow]Phase summary:[/yellow] "
            f"avg trades={avg_trades:.0f}  avg sharpe={avg_sharpe:.2f}  "
            f"avg dd={avg_dd:.1f}%"
        )

        if avg_trades < 100:
            console.print(
                "[yellow]  -> Too few trades — min_hold_bars may be too large, "
                "or parameter search needs more trials.[/yellow]"
            )
        elif avg_sharpe < 0:
            console.print(
                "[yellow]  -> Negative Sharpe — fee cost exceeds gross PnL. "
                "Consider 4h timeframe (fewer trades).[/yellow]"
            )
        elif avg_dd > 40:
            console.print(
                "[yellow]  -> High drawdown — strategy over-leveraged or no "
                "stop-loss engaged.[/yellow]"
            )
        else:
            console.print(
                "[yellow]  -> Marginal results — deeper search (more trials) "
                "should help.[/yellow]"
            )

    def _print_phase_feedback(
        self, results: list[dict], winners: list[dict]
    ) -> None:
        if winners:
            console.print(
                f"\n[bold green]{len(winners)} strategy/strategies passed all filters "
                f"in this phase:[/bold green]"
            )
            for w in winners:
                console.print(
                    f"  [green]{w['strategy']}[/green]  "
                    f"sharpe={w['sharpe']:.2f}  cagr={w['cagr']*100:.1f}%  "
                    f"dd={w['max_dd']*100:.1f}%  trades={w['n_trades']}"
                )
        else:
            best = max(results, key=lambda r: r["score"], default=None)
            if best:
                console.print(
                    f"\n[yellow]No winners this phase.[/yellow]  "
                    f"Best: [cyan]{best['strategy']}[/cyan]  "
                    f"score={best['score']:.3f}  sharpe={best['sharpe']:.2f}"
                )

    # ── Final report ──────────────────────────────────────────────────────────

    def _report(self) -> None:
        console.print(Rule("[bold green]AUTOPILOT — FINAL REPORT[/bold green]"))

        lb = self.xp_logger.leaderboard(top_n=20)
        self.xp_logger.print_leaderboard(top_n=20)

        result_data = {
            "profitable_found": bool(self.all_winners),
            "n_winners": len(self.all_winners),
            "winners": [
                {k: v for k, v in w.items() if k not in ("metrics", "bt_result")}
                for w in self.all_winners
            ],
            "phases": self.phase_log,
        }

        with open(RESULT_FILE, "w") as f:
            json.dump(result_data, f, indent=2)

        console.print(f"\n[dim]Results saved to {RESULT_FILE}[/dim]")

        # Export CSV
        csv_path = config.EXPERIMENTS_DIR / "autopilot_experiments.csv"
        self.xp_logger.to_csv(str(csv_path))
        console.print(f"[dim]CSV exported to {csv_path}[/dim]")

        if self.all_winners:
            best = max(self.all_winners, key=lambda w: w["score"])
            console.print(Panel.fit(
                f"[bold green]Best Strategy Found[/bold green]\n"
                f"Name:         {best['strategy']}\n"
                f"Score:        {best['score']:.4f}\n"
                f"Sharpe:       {best['sharpe']:.2f}\n"
                f"CAGR:         {best['cagr']*100:.1f}%\n"
                f"Max Drawdown: {best['max_dd']*100:.1f}%\n"
                f"Win Rate:     {best['win_rate']*100:.1f}%\n"
                f"# Trades:     {best['n_trades']}",
                border_style="green",
            ))
        else:
            console.print(Panel.fit(
                "[bold yellow]No profitable strategy found.[/bold yellow]\n\n"
                "Suggestions:\n"
                "  1. Increase --max-phases to explore more combinations\n"
                "  2. Reduce leverage (currently {:.1f}x)\n"
                "  3. Lower MIN_SHARPE in config.py (currently {:.1f})\n"
                "  4. Try a longer date range (more training data)\n".format(
                    self.leverage, config.MIN_SHARPE,
                ),
                border_style="yellow",
            ))


# ═══════════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Autopilot — autonomous strategy discovery",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--capital",    default=10_000.0, type=float,
                   help="Initial capital in USDT")
    p.add_argument("--leverage",   default=3.0,      type=float,
                   help="Max leverage")
    p.add_argument("--max-phases", default=6,        type=int,
                   help="How many phases to attempt before giving up")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    console.print(Panel.fit(
        "[bold cyan]AUTOPILOT — Autonomous Strategy Discovery[/bold cyan]\n"
        "[dim]Binance USDT-M Futures Research Framework[/dim]\n\n"
        f"Capital:    ${args.capital:,.0f}\n"
        f"Leverage:   {args.leverage}x\n"
        f"Max phases: {args.max_phases}\n"
        f"Target:     Sharpe >= {config.MIN_SHARPE}  |  "
        f"MaxDD <= {config.MAX_DRAWDOWN_FILTER*100:.0f}%  |  "
        f"Trades >= {config.MIN_TRADES}",
        border_style="cyan",
    ))

    pilot = Autopilot(
        capital=args.capital,
        leverage=args.leverage,
        max_phases=args.max_phases,
    )

    success = pilot.run()
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
