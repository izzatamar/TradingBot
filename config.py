"""
config.py — Global configuration for the trading research framework.

All tunable constants live here. Strategies, engine, optimizer, and
evolution modules import from this single source of truth.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Project Paths ─────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).parent
DATA_DIR = ROOT_DIR / "data" / "cache"
EXPERIMENTS_DIR = ROOT_DIR / "experiments" / "results"
CHARTS_DIR = ROOT_DIR / "visualization" / "charts"

for _d in (DATA_DIR, EXPERIMENTS_DIR, CHARTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ── Binance credentials (public data needs no key) ────────────────────────────
BINANCE_API_KEY = os.getenv("BINANCE_API_KEY", "")
BINANCE_API_SECRET = os.getenv("BINANCE_API_SECRET", "")

# ── Data defaults ──────────────────────────────────────────────────────────────
DEFAULT_SYMBOLS = ["BTC/USDT:USDT", "ETH/USDT:USDT"]
DEFAULT_TIMEFRAME = "1h"
SUPPORTED_TIMEFRAMES = ["15m", "1h", "4h", "1d"]

# How many candles to fetch per ccxt request (Binance limit = 1500)
FETCH_LIMIT = 1000
# Candles per 8-hour funding period (indexed by timeframe)
FUNDING_BARS = {"15m": 32, "1h": 8, "4h": 2, "1d": 1}

# ── Capital & sizing ───────────────────────────────────────────────────────────
INITIAL_CAPITAL = 10_000.0      # USDT
DEFAULT_LEVERAGE = 3            # Conservative default
MAX_LEVERAGE = 10
RISK_PER_TRADE = 0.01           # 1% of equity risked per trade
KELLY_CAP = 0.25                # Maximum Kelly fraction

# ── Fee model ──────────────────────────────────────────────────────────────────
TAKER_FEE = 0.0004              # 0.04% — Binance USDT-M taker
MAKER_FEE = 0.0002              # 0.02%
SLIPPAGE_BPS = 2                # 2 basis points additional slippage
FUNDING_RATE_DEFAULT = 0.0001   # 0.01% per 8-hour period (historical average)

# ── Risk management defaults ───────────────────────────────────────────────────
DEFAULT_STOP_LOSS = None         # Disabled — strategy exit signals control position
DEFAULT_TAKE_PROFIT = None       # Disabled — strategy exit signals control position
DEFAULT_TRAILING_STOP = None     # Disabled — strategy exit signals control position
MAX_DAILY_DRAWDOWN = 0.05       # 5% intraday circuit-breaker
MAINTENANCE_MARGIN = 0.004      # 0.4% maintenance margin ratio (Binance standard)

# ── Walk-forward & validation ──────────────────────────────────────────────────
WF_N_SPLITS = 5                 # Number of walk-forward windows
WF_TRAIN_RATIO = 0.70           # 70% train, 30% test per window
MIN_TRADES = 100                # Reject strategies with fewer trades
MIN_SHARPE = 1.5
MAX_DRAWDOWN_FILTER = 0.30      # 30% max drawdown filter
MIN_PROFIT_FACTOR = 1.2

# Concentration filter: top-5% of trades must not exceed this fraction of PnL
MAX_TRADE_CONCENTRATION = 0.50  # If top 5% trades > 50% of PnL → reject

# ── Optimization ──────────────────────────────────────────────────────────────
OPTUNA_N_TRIALS = 50            # Trials per strategy per walk-forward window
OPTUNA_TIMEOUT = 1800           # Seconds per study (30 min cap — n_trials is primary constraint)

# Composite score weights
SCORE_SHARPE_W = 0.40
SCORE_CAGR_W = 0.30
SCORE_DRAWDOWN_W = 0.20        # subtracted
SCORE_PF_W = 0.10

# ── Evolution loop ─────────────────────────────────────────────────────────────
EVOLUTION_MAX_GENERATIONS = 20
EVOLUTION_PATIENCE = 5          # Stop if no improvement for N generations
EVOLUTION_POPULATION = 8        # Strategies evaluated per generation
LEADERBOARD_SIZE = 20
ENSEMBLE_TOP_N = 5              # Top strategies combined into ensemble

# ── Monte Carlo ────────────────────────────────────────────────────────────────
MONTE_CARLO_RUNS = 500

# ── Logging ────────────────────────────────────────────────────────────────────
DB_PATH = EXPERIMENTS_DIR / "experiments.db"
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
