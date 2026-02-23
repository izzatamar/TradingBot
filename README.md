# Binance Futures Trading Research Framework

A production-structured quantitative research engine for Binance USDT-M Futures.
Discovers, tests, refines, and evolves trading strategies systematically.

---

## Quick Start

### 1. Install dependencies (use the G: drive venv)

```bash
# The venv already exists at G:/venv_trading
# Activate it in PowerShell:
G:\venv_trading\Scripts\Activate.ps1

# Or in bash:
source /g/venv_trading/Scripts/activate

# To install fresh (if needed):
/g/venv_trading/Scripts/python.exe -m pip install --no-cache-dir \
    pandas ta ccxt optuna plotly scikit-learn scipy tqdm colorama rich pyarrow python-dotenv
```

### 2. Smoke test (no internet required)

```bash
G:/venv_trading/Scripts/python.exe smoke_test.py
```

This generates 3 years of synthetic BTC-like data and runs all strategies.
All modules must import and execute without errors.

### 3. Run the full evolution engine

```bash
# Basic run — BTC 1h, 2022–2024
G:/venv_trading/Scripts/python.exe main.py \
    --symbol "BTC/USDT:USDT" \
    --timeframe 1h \
    --start 2022-01-01 \
    --end 2024-12-31 \
    --capital 10000 \
    --leverage 3 \
    --generations 10 \
    --trials 50

# Quick test — fewer trials
G:/venv_trading/Scripts/python.exe main.py --trials 20 --generations 3
```

### 4. View results

- **SQLite database**: `experiments/results/experiments.db`
- **Charts (interactive HTML)**: `visualization/charts/`
- **CSV export**: `experiments/results/all_experiments.csv`

---

## Project Structure

```
$CASH/
├── config.py                    # All tunable constants
├── main.py                      # Evolution loop orchestrator
├── smoke_test.py                # Offline integration test
├── requirements.txt
│
├── data/
│   ├── downloader.py            # ccxt → Binance USDT-M OHLCV fetcher
│   └── cache.py                 # Parquet-based caching layer
│
├── strategies/
│   ├── base.py                  # Abstract BaseStrategy
│   ├── trend.py                 # EMACrossover, Supertrend
│   ├── mean_reversion.py        # RSIMeanReversion, BollingerBandReversion
│   ├── volatility.py            # ATRBreakout
│   ├── volume.py                # OBVStrategy
│   ├── market_structure.py      # MarketStructure (HH/HL pivots)
│   └── funding.py               # FundingRateBias
│
├── engine/
│   ├── backtester.py            # Bar-by-bar futures backtester
│   ├── performance.py           # Sharpe, Sortino, CAGR, drawdown, etc.
│   ├── position_sizing.py       # Fixed, Kelly, volatility-adjusted
│   └── fees.py                  # Taker fee + slippage + funding
│
├── optimizer/
│   └── tuner.py                 # Optuna + walk-forward hyperparameter search
│
├── evolution/
│   ├── mixer.py                 # Signal voting, weighted ensemble, regime routing
│   └── regime.py                # ADX + volatility regime classifier
│
├── experiments/
│   └── logger.py                # SQLite experiment store + leaderboard
│
└── visualization/
    └── charts.py                # Plotly: equity, drawdown, Monte Carlo, heatmap
```

---

## Architecture Decisions

### No Look-Ahead Bias
Signals generated at bar-t close are shifted 1 bar before execution:
signals are *acted on* at bar-(t+1) open. Pivot-based strategies confirm
pivots only after `right_bars` bars have passed.

### Correct Futures P&L
- Linear (USDT-M) contracts: P&L = direction × (exit − entry)/entry × notional
- Taker fee: 0.04%, slippage: 2 bps — charged on notional at every round-trip
- Funding fee: 0.01% per 8-hour period (configurable)
- Liquidation: detected when equity < maintenance_margin × margin_used

### Walk-Forward Validation
5-fold walk-forward (70% train / 30% test per window). Optuna optimises on
the training window; the reported score is from the OOS test window only.

### Anti-Overfitting Filters
Strategies are rejected if:
- Sharpe < 1.5
- Max drawdown > 30%
- Fewer than 100 trades
- Profit factor < 1.2

### Evolution Score
```
score = Sharpe × 0.4 + CAGR × 0.3 − |MaxDD| × 0.2 + ProfitFactor × 0.1
```

---

## Extending the Framework

### Add a new strategy

1. Create `strategies/my_strategy.py` inheriting from `BaseStrategy`
2. Implement `generate_signals()`, `required_indicators()`, `parameter_space()`
3. Register in `strategies/__init__.py`:
   ```python
   from .my_strategy import MyStrategy
   STRATEGY_REGISTRY["my_strategy"] = MyStrategy
   ```

### Add a new indicator

Add to the strategy's `generate_signals()` using the `ta` library:
```python
import ta
my_indicator = ta.trend.EMAIndicator(close=data["close"], window=params["period"])
data["my_ema"] = my_indicator.ema_indicator()
```

### Plug in real funding rate data

Add a `funding_rate` column to your OHLCV DataFrame before backtesting.
The `FundingRateBias` strategy will automatically use it.

---

## Risk Management

All configured in `config.py`:

| Parameter | Default | Description |
|---|---|---|
| `DEFAULT_STOP_LOSS` | 2% | Hard stop from entry |
| `DEFAULT_TAKE_PROFIT` | 4% | Take profit from entry |
| `DEFAULT_TRAILING_STOP` | 1.5% | Trailing stop |
| `MAX_DAILY_DRAWDOWN` | 5% | Circuit breaker |
| `RISK_PER_TRADE` | 1% | Max equity risked per trade |
| `KELLY_CAP` | 25% | Kelly fraction ceiling |
| `MAX_LEVERAGE` | 10× | Hard leverage limit |

---

## Live Trading (Future)

The code is structured for easy live-trading extension:
- `data/downloader.py` → swap for WebSocket streaming
- `engine/backtester.py` → swap for real order execution
- Risk management logic in `engine/backtester.py::BacktestConfig` maps directly to live risk params

**Do NOT run live trading with this codebase in its current state.**
It is a research-only system.
