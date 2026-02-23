# Contributing to TradingBot

Thank you for your interest in contributing! This document explains how to get involved.

## Ways to contribute

- **Add a new strategy** — implement a trading idea and submit a pull request
- **Improve an existing strategy** — better signal generation, new filters, more parameters
- **Improve the backtester** — better fee modelling, more realistic simulation
- **Add visualisations** — new chart types, better dashboards
- **Fix bugs** — open an issue and/or submit a fix
- **Improve documentation** — clearer explanations, more examples

---

## Development setup

```bash
git clone https://github.com/izzatamar/TradingBot.git
cd TradingBot

python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

Verify your setup works:

```bash
python smoke_test.py
```

---

## How to add a new strategy

### 1. Read the base class

Every strategy must inherit from `BaseStrategy` in `strategies/base.py` and implement three methods:

| Method | What it does |
|---|---|
| `generate_signals(data, params)` | Returns a Series of -1 (short), 0 (flat), 1 (long) |
| `required_indicators()` | Returns a list of indicator names (documentation only) |
| `parameter_space()` | Returns a dict describing the Optuna search space |

### 2. The golden rule: no look-ahead

**You must only use past data to generate signals.**

- Never use `data["close"].iloc[i+1]` or any future bar
- If your indicator uses a rolling window, make sure the window only looks backwards
- Pivot-based indicators must use confirmed pivots only (see `market_structure.py` for an example)

The backtester automatically shifts signals by 1 bar (signals from bar T are executed at bar T+1 open), but the *calculation* of those signals is your responsibility.

### 3. Signal convention

```python
1   = Long  (buy / hold long position)
-1  = Short (sell / hold short position)
0   = Flat  (no position / exit)
```

Your `generate_signals()` method must return a `pd.Series` with integer values from this set, aligned to the same index as `data`.

### 4. Parameter space format

```python
def parameter_space(self):
    return {
        # Integer parameter
        "period":      ("int",         10,  200),

        # Float parameter (linear scale)
        "threshold":   ("float",       0.1, 5.0),

        # Float parameter (log scale — good for learning rates, small values)
        "alpha":       ("float",       1e-5, 1e-1, True),

        # Categorical parameter
        "use_filter":  ("categorical", [True, False]),
        "mode":        ("categorical", ["fast", "slow", "adaptive"]),
    }
```

### 5. Register it

Add your strategy to `strategies/__init__.py`:

```python
from .my_strategy import MyStrategy

STRATEGY_REGISTRY["my_strategy"] = MyStrategy
```

### 6. Test it

```bash
# Run with your strategy only
python main.py --strategies my_strategy --trials 20 --generations 2
```

---

## Code style

- **Python 3.11+** — use modern Python features freely
- **Type hints** — add them to function signatures
- **Docstrings** — explain *what* a function does, not *how*
- **No global state** — strategies should be stateless; all state goes through `params`
- **No external API calls** in strategies — only `data` (the OHLCV DataFrame) is allowed

---

## Submitting a pull request

1. Fork the repository
2. Create a branch: `git checkout -b feature/my-strategy`
3. Make your changes
4. Run the smoke test: `python smoke_test.py`
5. Commit with a clear message explaining what and why
6. Open a pull request with a description of what your strategy does

---

## Reporting bugs

Open a GitHub issue with:
- What you were trying to do
- What happened instead
- The exact error message and traceback (if any)
- Your Python version and OS
