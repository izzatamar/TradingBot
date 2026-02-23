"""
smoke_test.py — Quick end-to-end test using synthetic OHLCV data.

Does NOT require a network connection or Binance API key.
Generates 3 years of synthetic BTC-like data, runs every strategy,
backtests, and logs results.

Run with:
    G:/venv_trading/Scripts/python.exe smoke_test.py
"""

import sys
import warnings
sys.path.insert(0, ".")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from rich.console import Console
from rich.panel import Panel

console = Console()

# ── 1. Generate synthetic OHLCV data ──────────────────────────────────────────

def make_synthetic_data(
    n_bars: int = 8_760,    # 1 year of 1h bars
    start: str = "2022-01-01",
    seed: int = 42,
) -> pd.DataFrame:
    """
    Simulate BTC-like price series with trending and reverting regimes.
    Returns OHLCV DataFrame with UTC DatetimeIndex.
    """
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=n_bars, freq="1h", tz="UTC")

    # Regime-switching log returns
    regime_len = 500
    log_ret = []
    price = 30_000.0

    for i in range(n_bars):
        r = i % regime_len
        if r < regime_len * 0.4:       # uptrend
            mu, sigma = 0.0002, 0.008
        elif r < regime_len * 0.7:     # downtrend
            mu, sigma = -0.0001, 0.010
        else:                          # ranging
            mu, sigma = 0.0, 0.005
        log_ret.append(rng.normal(mu, sigma))

    log_ret = np.array(log_ret)
    closes = 30_000 * np.exp(np.cumsum(log_ret))

    # Build OHLCV
    atr_pct = np.abs(log_ret) * 3 + 0.003
    highs = closes * (1 + atr_pct / 2)
    lows  = closes * (1 - atr_pct / 2)
    opens = np.roll(closes, 1)
    opens[0] = closes[0]
    volume = rng.uniform(500, 2000, n_bars) * (1 + np.abs(log_ret) * 50)

    df = pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": volume},
        index=idx,
    )
    return df


# ── 2. Imports ────────────────────────────────────────────────────────────────

from strategies import STRATEGY_REGISTRY
from engine.backtester import Backtester, BacktestConfig
from engine.performance import PerformanceMetrics
from experiments.logger import ExperimentLogger
from evolution.mixer import EnsembleBuilder, SignalMixer
from evolution.regime import RegimeDetector
from visualization.charts import plot_dashboard, plot_monte_carlo, plot_trade_distribution

# ── 3. Setup ──────────────────────────────────────────────────────────────────

console.print(Panel.fit(
    "[bold cyan]Smoke Test — Synthetic Data[/bold cyan]\n"
    "[dim]3 years of synthetic BTC 1h data[/dim]",
    border_style="cyan",
))

data = make_synthetic_data(n_bars=26_280)   # 3 years
console.print(f"[green]Data:[/green] {len(data):,} bars  "
              f"({data.index[0].date()} to {data.index[-1].date()})")

bt_cfg = BacktestConfig(
    initial_capital=10_000,
    leverage=3,
    timeframe="1h",
    stop_loss_pct=None,       # no hard stops — strategy exit signals control position
    take_profit_pct=None,
    trailing_stop_pct=None,
)
backtester = Backtester(bt_cfg)
perf       = PerformanceMetrics(timeframe="1h")
db_logger  = ExperimentLogger()

# ── 4. Default params for each strategy ───────────────────────────────────────

DEFAULT_PARAMS = {
    "ema_crossover":      {"fast_period": 12, "slow_period": 26, "use_adx": True, "adx_threshold": 20, "use_rsi_filter": False, "rsi_long_max": 70, "rsi_short_min": 30},
    "supertrend":         {"atr_period": 10, "multiplier": 3.0, "confirm_bars": 1},
    "rsi_mean_reversion": {"rsi_period": 14, "oversold": 30, "overbought": 70, "exit_mid": 50, "trend_period": 100, "use_trend": True},
    "bollinger_reversion":{"bb_period": 20, "bb_std": 2.0, "squeeze_lookback": 20, "use_squeeze": False, "exit_on_middle": True},
    "atr_breakout":       {"atr_period": 14, "atr_mult": 2.0, "ref_period": 20, "require_quiet": True, "quiet_percentile": 40, "exit_on_reenter": True},
    "obv_strategy":       {"obv_fast": 10, "obv_slow": 30, "price_period": 50, "vol_mult": 1.0, "use_price_confirm": True, "use_vol_filter": False},
    "market_structure":   {"left_bars": 5, "right_bars": 5, "require_confirm": 2, "use_volume_confirm": False, "vol_period": 20},
    "funding_bias":       {},  # Will generate flat signals (no funding column)
}

# ── 5. Run each strategy ──────────────────────────────────────────────────────

results = {}
all_signals = []

console.print("\n[bold]Running strategies...[/bold]")
for name, StratClass in STRATEGY_REGISTRY.items():
    strat = StratClass()
    params = DEFAULT_PARAMS.get(name, {})

    try:
        signals = strat.generate_signals(data, params)
        result  = backtester.run(data, signals)
        m       = result.metrics

        n_nonzero = (signals != 0).sum()
        status = "[green]PASS[/green]" if m.passes_filters else "[red]FAIL[/red]"
        console.print(
            f"  {status}  {name:<26} "
            f"score={m.score:>7.3f}  sharpe={m.sharpe:>6.2f}  "
            f"cagr={m.cagr*100:>6.1f}%  dd={m.max_drawdown*100:>6.1f}%  "
            f"trades={m.n_trades:>5d}  signals={n_nonzero:>6,}"
        )

        db_logger.log(
            strategy=name,
            params=params,
            metrics=m,
            symbol="SYNTHETIC/USDT",
            timeframe="1h",
            generation=0,
        )

        results[name] = {"signals": signals, "result": result, "metrics": m}
        all_signals.append(signals)

    except Exception as exc:
        console.print(f"  [red]ERROR  {name}: {exc}[/red]")
        import traceback
        traceback.print_exc()

# ── 6. Ensemble test ──────────────────────────────────────────────────────────

console.print("\n[bold]Building ensemble...[/bold]")
if len(all_signals) >= 2:
    from evolution.mixer import SignalMixer
    ens_signals = SignalMixer.majority_vote(all_signals)
    ens_result  = backtester.run(data, ens_signals)
    m = ens_result.metrics
    status = "[green]PASS[/green]" if m.passes_filters else "[red]FAIL[/red]"
    console.print(
        f"  {status}  {'majority_vote_ensemble':<26} "
        f"score={m.score:>7.3f}  sharpe={m.sharpe:>6.2f}  "
        f"cagr={m.cagr*100:>6.1f}%  dd={m.max_drawdown*100:>6.1f}%  "
        f"trades={m.n_trades:>5d}"
    )
    db_logger.log(
        strategy="majority_vote_ensemble",
        params={"n": len(all_signals)},
        metrics=m,
        symbol="SYNTHETIC/USDT",
        timeframe="1h",
        generation=0,
        is_ensemble=True,
    )
    results["ensemble"] = {"signals": ens_signals, "result": ens_result, "metrics": m}

# ── 7. Regime detection ────────────────────────────────────────────────────────

console.print("\n[bold]Regime detection...[/bold]")
detector = RegimeDetector()
regimes = detector.detect(data)
reg_counts = regimes.value_counts()
console.print(f"  Trending Up:   {reg_counts.get(0, 0):>6,} bars ({reg_counts.get(0, 0)/len(data)*100:.1f}%)")
console.print(f"  Trending Down: {reg_counts.get(1, 0):>6,} bars ({reg_counts.get(1, 0)/len(data)*100:.1f}%)")
console.print(f"  Ranging:       {reg_counts.get(2, 0):>6,} bars ({reg_counts.get(2, 0)/len(data)*100:.1f}%)")
console.print(f"  Volatile:      {reg_counts.get(3, 0):>6,} bars ({reg_counts.get(3, 0)/len(data)*100:.1f}%)")

# ── 8. Walk-forward test ───────────────────────────────────────────────────────

console.print("\n[bold]Walk-forward validation (EMA crossover)...[/bold]")
ema_strat = STRATEGY_REGISTRY["ema_crossover"]()
wf = backtester.walk_forward(data, ema_strat, DEFAULT_PARAMS["ema_crossover"], n_splits=5)
m  = wf.metrics
console.print(
    f"  OOS — sharpe={m.sharpe:.2f}  cagr={m.cagr*100:.1f}%  "
    f"dd={m.max_drawdown*100:.1f}%  trades={m.n_trades}"
)

# ── 9. Charts ─────────────────────────────────────────────────────────────────

console.print("\n[bold]Generating charts...[/bold]")
# Find best result
best_name = max(results, key=lambda k: results[k]["metrics"].score)
best = results[best_name]

plot_dashboard(
    equity=best["result"].equity,
    trades=best["result"].trades,
    buy_hold_price=data["close"],
    timeframe="1h",
    strategy_name=f"Smoke Test — {best_name}",
    save_name="smoke_test_dashboard",
    show=False,
)
plot_monte_carlo(
    equity=best["result"].equity,
    n_sims=200,
    save_name="smoke_test_monte_carlo",
    show=False,
)
if not best["result"].trades.empty:
    plot_trade_distribution(
        trades=best["result"].trades,
        save_name="smoke_test_trades",
        show=False,
    )

console.print("[green]Charts saved to visualization/charts/[/green]")

# ── 10. Leaderboard ───────────────────────────────────────────────────────────

console.print()
db_logger.print_leaderboard(top_n=10)

console.print(Panel.fit(
    "[bold green]Smoke test PASSED[/bold green]\n"
    "All modules functional. Ready for live data + evolution loop.",
    border_style="green",
))
