# TradingBot — Binance Futures Research Framework

> A systematic, automated engine for discovering profitable trading strategies on Binance USDT-M Futures.

Rather than guessing one strategy and hoping it works, this framework **runs experiments continuously** — testing hundreds of parameter combinations, filtering out weak ideas, combining the best ones, and keeping a live leaderboard of everything that actually works.

Think of it as a mini hedge-fund research desk that runs on your machine.

---

## Table of Contents

- [What does it do?](#what-does-it-do)
- [How it works](#how-it-works)
- [Getting started](#getting-started)
- [Running your first research session](#running-your-first-research-session)
- [Understanding the output](#understanding-the-output)
- [The strategies](#the-strategies)
- [Configuration](#configuration)
- [Project structure](#project-structure)
- [How the backtester works](#how-the-backtester-works)
- [Adding your own strategy](#adding-your-own-strategy)
- [Frequently asked questions](#frequently-asked-questions)

---

## What does it do?

Most trading bots pick one strategy and run it live. The problem: you have no idea if it actually works until real money is lost.

This framework takes a different approach:

1. **Downloads years of real market data** from Binance Futures
2. **Tests multiple strategy types** (trend following, mean reversion, breakout, etc.)
3. **Automatically tunes each strategy's parameters** to find what worked historically
4. **Validates results rigorously** — splitting data into training and testing periods so you're not just fitting noise
5. **Combines the best strategies** into a weighted ensemble
6. **Keeps a leaderboard** of every experiment, sortable by any metric
7. **Generates visual reports** — equity curves, drawdown charts, Monte Carlo simulations
8. **Repeats the whole process** for multiple generations, evolving toward better strategies

If a strategy doesn't pass a strict set of filters (minimum Sharpe ratio, maximum drawdown, enough trades, etc.), it gets rejected automatically. No exceptions.

---

## How it works

```
Download data → Test strategy → Optimise parameters → Walk-forward validate
       ↓                                                         ↓
  Log results ← Filter bad strategies ← Score performance ← OOS backtest
       ↓
  Build ensemble from top-N strategies
       ↓
  Test ensemble → Log → Update leaderboard → Next generation
```

Each **generation** tests every strategy type, optimises it, validates it, then tries to combine the winners. After enough generations with no improvement, it stops automatically.

### Anti-overfitting measures built in

This is the part most trading bots skip. We don't:

- **Walk-forward validation** — the strategy is optimised on one date range and tested on a completely separate, future date range it has never seen
- **Minimum trade count** — strategies with fewer than 100 trades are rejected (too few data points to trust)
- **Minimum Sharpe ratio** — must be ≥ 1.5 (a random coin flip scores ~0)
- **Maximum drawdown** — must be < 30% (we want to survive)
- **Profit concentration check** — if 95% of profits come from 5% of trades, the strategy is fragile
- **Monte Carlo simulation** — randomly shuffles trade returns 500 times to estimate luck vs. skill

---

## Getting started

### Requirements

- Python 3.11 or higher
- ~500 MB disk space for data cache
- Internet connection for the initial data download

### Installation

```bash
# Clone the repo
git clone https://github.com/izzatamar/TradingBot.git
cd TradingBot

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Mac / Linux
# or
venv\Scripts\activate           # Windows

# Install dependencies
pip install -r requirements.txt
```

### Optional: Binance API key

**You do not need an API key to download data.** Binance provides historical OHLCV data publicly.

An API key is only needed if you want to trade live (not supported yet — research only).

If you want to set one up for the future:

```bash
cp .env.example .env
# Edit .env and fill in your API key and secret
```

---

## Running your first research session

### Step 1 — Verify everything works (no internet needed)

```bash
python smoke_test.py
```

This generates 3 years of synthetic Bitcoin-like data and runs all strategies against it. No API calls, no downloads. If it completes without errors, the framework is installed correctly.

### Step 2 — Run a real research session

```bash
python main.py \
  --symbol "BTC/USDT:USDT" \
  --timeframe 1h \
  --start 2022-01-01 \
  --end 2024-12-31 \
  --capital 10000 \
  --leverage 3 \
  --generations 10 \
  --trials 50
```

This will:
- Download ~26,000 hourly Bitcoin candles (cached after the first run)
- Test all 7 strategy types
- Optimise each strategy's parameters with 50 Optuna trials
- Run 5-fold walk-forward validation
- Build an ensemble from the top performers
- Save all results to a SQLite database
- Generate interactive HTML charts

**Want a quick test run first?** Use fewer trials and generations:

```bash
python main.py --trials 10 --generations 2
```

### Step 3 — View results

| Where | What's there |
|---|---|
| `experiments/results/experiments.db` | Full SQLite database of every experiment |
| `experiments/results/all_experiments.csv` | Same data as a spreadsheet |
| `visualization/charts/` | Interactive HTML charts (open in any browser) |

---

## Understanding the output

During a run you'll see something like this:

```
─────────────────── Generation 1 / 10 ───────────────────

  Optimising: ema_crossover ...    PASS  score=2.847  sharpe=2.14  cagr=38.2%  dd=-18.4%
  Optimising: supertrend ...       PASS  score=2.231  sharpe=1.83  cagr=29.1%  dd=-22.7%
  Optimising: rsi_mean_reversion   FAIL  sharpe=1.12 < 1.5
  Optimising: atr_breakout ...     PASS  score=1.994  sharpe=1.67  cagr=24.8%  dd=-19.1%
  Building ensemble (3 strategies) PASS  score=3.102  sharpe=2.38  cagr=41.5%  dd=-15.2%

✓ New best score: 3.102
```

### What the metrics mean

| Metric | What it tells you | Good value |
|---|---|---|
| **Score** | Composite ranking metric (see formula below) | Higher is better |
| **Sharpe** | Return per unit of risk (annualised) | > 1.5 |
| **CAGR** | Compound annual growth rate | > 20% |
| **Max DD** | Worst peak-to-trough loss | < 30% |
| **Win %** | Percentage of trades that were profitable | > 45% |
| **Profit Factor** | Total wins ÷ total losses | > 1.2 |

**Score formula:**
```
Score = (Sharpe × 0.4) + (CAGR × 0.3) − (|Max Drawdown| × 0.2) + (Profit Factor × 0.1)
```

### Final leaderboard

At the end of the run, you'll see the top 20 strategies ranked by score:

```
══════════════════════════════════════════════════════════════════════════════════════════
RANK  STRATEGY                SCORE   SHARPE    CAGR   MAX DD   WIN%    PF    #T
──────────────────────────────────────────────────────────────────────────────────────────
1     ensemble_majority_5x    3.102    2.38   41.5%   -15.2%  54.2%  1.84   312
2     ema_crossover           2.847    2.14   38.2%   -18.4%  51.8%  1.71   287
3     supertrend              2.231    1.83   29.1%   -22.7%  49.3%  1.58   244
══════════════════════════════════════════════════════════════════════════════════════════
```

---

## The strategies

### 1. EMA Crossover (Trend Following)

Uses two exponential moving averages — a fast one and a slow one. When the fast crosses above the slow, we go long. When it crosses below, we go short.

Optional filters: ADX (trend strength) ensures we only trade when there's a real trend, not sideways chop. RSI filter prevents entering when the move is already exhausted.

**Best in:** Trending markets with clear directional moves.

---

### 2. Supertrend (Trend Following)

An ATR-based indicator that draws a dynamic support/resistance line. When price is above the line, we're long. When price drops below, we flip short.

Smoother than EMA crossover with fewer false signals in choppy conditions.

**Best in:** Trending markets, especially when volatility is elevated.

---

### 3. RSI Mean Reversion

RSI measures how overbought or oversold an asset is on a 0–100 scale.

- RSI below 30 → asset is oversold → expect a bounce → go long
- RSI above 70 → asset is overbought → expect a drop → go short

Optional trend filter ensures we only fade moves that go against the bigger trend.

**Best in:** Ranging markets without strong directional bias.

---

### 4. Bollinger Band Reversion

Bollinger Bands are dynamic channels around price. When price touches or breaches the lower band, it's statistically far from its mean — we expect it to snap back.

The "squeeze" filter waits for periods of low volatility before entering, catching the snap-back at the right time.

**Best in:** Ranging, low-volatility markets.

---

### 5. ATR Breakout (Volatility Breakout)

ATR (Average True Range) measures volatility. This strategy builds a dynamic channel around price. When price breaks out of the channel after a quiet period, it bets that momentum will continue.

The "quiet period" filter (low ATR percentile) prevents trading on breakouts that happen during already-chaotic conditions.

**Best in:** Markets transitioning from low to high volatility.

---

### 6. OBV Strategy (Volume-Based)

On-Balance Volume accumulates buying and selling pressure. When OBV (smoothed by two EMAs) is trending up, more volume is flowing in than out — a bullish sign.

Requires volume to confirm the signal, filtering out price moves with weak participation.

**Best in:** Trending markets where volume confirms price direction.

---

### 7. Market Structure

Detects swing highs and lows to classify the market:
- Sequence of **higher highs + higher lows** → uptrend → long
- Sequence of **lower lows + lower highs** → downtrend → short

Uses a confirmation window so it never acts on a pivot that hasn't been fully confirmed — no look-ahead.

**Best in:** Markets with clear swing structure and momentum.

---

## Configuration

All settings live in `config.py`. The key ones:

### Risk management

```python
DEFAULT_LEVERAGE      = 3       # Maximum leverage (keep this low)
RISK_PER_TRADE        = 0.01    # Risk 1% of account per trade
DEFAULT_STOP_LOSS     = 0.02    # Exit if trade loses 2%
DEFAULT_TAKE_PROFIT   = 0.04    # Exit if trade gains 4%
DEFAULT_TRAILING_STOP = 0.015   # Trail the stop by 1.5% as price moves in your favour
MAX_DAILY_DRAWDOWN    = 0.05    # Stop trading for the day if account drops 5%
KELLY_CAP             = 0.25    # Never bet more than 25% of account (Kelly criterion cap)
```

### Strategy rejection filters

```python
MIN_SHARPE            = 1.5     # Minimum Sharpe ratio to pass
MAX_DRAWDOWN_FILTER   = 0.30    # Reject if max drawdown exceeds 30%
MIN_TRADES            = 100     # Reject if fewer than 100 trades
MIN_PROFIT_FACTOR     = 1.2     # Reject if gross wins < 1.2× gross losses
```

### Evolution loop

```python
EVOLUTION_MAX_GENERATIONS = 20  # Run at most 20 generations
EVOLUTION_PATIENCE        = 5   # Stop early if no improvement for 5 generations
OPTUNA_N_TRIALS           = 50  # Hyperparameter search attempts per strategy
WF_N_SPLITS               = 5   # Number of walk-forward windows
WF_TRAIN_RATIO            = 0.7 # 70% of each window for training, 30% for testing
```

### Fee model (Binance USDT-M defaults)

```python
TAKER_FEE             = 0.0004  # 0.04% per trade
MAKER_FEE             = 0.0002  # 0.02% per trade
SLIPPAGE_BPS          = 2       # 2 basis points additional slippage
FUNDING_RATE_DEFAULT  = 0.0001  # 0.01% per 8-hour funding period
```

---

## Project structure

```
TradingBot/
│
├── main.py                    ← Start here. Runs the full evolution loop.
├── smoke_test.py              ← Quick test with synthetic data (no internet needed)
├── config.py                  ← All tunable settings in one place
├── requirements.txt           ← Python dependencies
│
├── data/
│   ├── downloader.py          ← Downloads OHLCV candles from Binance
│   └── cache.py               ← Saves data locally so you don't re-download
│
├── strategies/
│   ├── base.py                ← Template that all strategies must follow
│   ├── trend.py               ← EMA Crossover + Supertrend
│   ├── mean_reversion.py      ← RSI + Bollinger Bands
│   ├── volatility.py          ← ATR Breakout
│   ├── volume.py              ← OBV Strategy
│   ├── market_structure.py    ← Higher highs / lower lows
│   └── funding.py             ← Funding rate bias (fades extremes)
│
├── engine/
│   ├── backtester.py          ← Simulates trading on historical data
│   ├── performance.py         ← Calculates Sharpe, CAGR, drawdown, etc.
│   ├── position_sizing.py     ← How much to bet on each trade
│   └── fees.py                ← Models transaction costs + funding
│
├── optimizer/
│   └── tuner.py               ← Finds best parameters using Optuna
│
├── evolution/
│   ├── mixer.py               ← Combines multiple strategies into ensembles
│   └── regime.py              ← Detects market regime (trending/ranging/volatile)
│
├── experiments/
│   └── logger.py              ← Saves every result to SQLite
│
└── visualization/
    └── charts.py              ← Generates interactive HTML charts
```

---

## How the backtester works

A few important implementation details:

### No look-ahead bias

Every signal is generated at the **close of bar T** and executed at the **open of bar T+1**. This means the strategy never "knows" what the current bar's close will be before making a decision. This is how it would work in real trading.

### Realistic futures costs

Every trade includes:
- **Entry fee**: 0.04% of position notional (taker)
- **Exit fee**: 0.04% of position notional
- **Slippage**: 2 basis points (models the bid-ask spread)
- **Funding fee**: 0.01% of notional every 8 hours when a position is open
- **Liquidation**: If unrealised losses exceed your margin, the position is force-closed

### Position sizing

By default, each trade uses 50% of your available equity as margin, then applies leverage on top. You can change this in `config.py` or use Kelly-criterion sizing instead.

### Walk-forward validation explained

```
Full dataset: [════════════════════════════════════════════════]

Window 1:     [Train──────────────────────|Test────────]
Window 2:            [Train──────────────────────|Test────────]
Window 3:                   [Train──────────────────────|Test────────]
...

Strategy is optimised on Train. Tested on Test. Test results are never used during optimisation.
Final score = combined performance across all Test windows only.
```

---

## Adding your own strategy

1. Create a new file in `strategies/`, e.g. `strategies/my_strategy.py`:

```python
from .base import BaseStrategy
import ta

class MyStrategy(BaseStrategy):
    name = "my_strategy"

    def generate_signals(self, data, params):
        # data has columns: open, high, low, close, volume
        # params comes from Optuna during optimisation

        period = params.get("period", 20)
        threshold = params.get("threshold", 0.5)

        # Calculate your indicator (use past data only!)
        indicator = ta.trend.EMAIndicator(close=data["close"], window=period)
        ema = indicator.ema_indicator()

        # Build a signal series: 1 = long, -1 = short, 0 = flat
        import pandas as pd
        signals = pd.Series(0, index=data.index)
        signals[data["close"] > ema * (1 + threshold / 100)] = 1
        signals[data["close"] < ema * (1 - threshold / 100)] = -1

        return self._clean_signals(signals)

    def required_indicators(self):
        return ["ema"]

    def parameter_space(self):
        return {
            "period":    ("int",   10, 100),
            "threshold": ("float", 0.1, 2.0),
        }
```

2. Register it in `strategies/__init__.py`:

```python
from .my_strategy import MyStrategy

STRATEGY_REGISTRY["my_strategy"] = MyStrategy
```

3. Run the evolution loop — it will automatically include your strategy.

---

## Frequently asked questions

**Q: The strategies are showing negative results in the smoke test. Is something broken?**

No. The smoke test uses synthetic noisy data with default (un-optimised) parameters and 3× leverage. Fees compound quickly with too many trades. This is intentional — the point of the evolution loop is to find parameters that *actually work*. Run `main.py` with real data and Optuna will find them.

**Q: How long does a full run take?**

With `--trials 50 --generations 10` on BTC 1h data, expect 30–90 minutes depending on your machine. Each strategy runs ~50 Optuna trials × 5 walk-forward windows. Use `--trials 20 --generations 3` for a quick test.

**Q: Can I run this on multiple coins at once?**

Not in the current version's `main.py`, but you can call it multiple times with different `--symbol` arguments. Results are stored in the same SQLite database, tagged by symbol.

**Q: Is this ready for live trading?**

No. This is a research tool only. The architecture is designed to make live trading easy to add (swap the backtester for a real order executor), but that module does not exist yet.

**Q: How do I read the charts?**

Open any `.html` file in `visualization/charts/` in your browser. They're interactive — hover for values, click to zoom, double-click to reset.

**Q: What's a good Sharpe ratio?**

As a rough guide:
- Below 1.0 → Not worth trading (too much risk for the return)
- 1.0 – 1.5 → Decent, but we filter these out to be conservative
- 1.5 – 2.5 → Good — this is our minimum threshold
- Above 2.5 → Excellent (or possibly overfitted — check OOS results carefully)

---

## Disclaimer

This software is for **research and educational purposes only**. Past performance of a backtest does not guarantee future results. Trading futures involves substantial risk of loss. Never trade with money you cannot afford to lose.
