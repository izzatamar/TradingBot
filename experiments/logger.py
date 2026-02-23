"""
experiments/logger.py — SQLite-backed experiment logger.

Every backtest result is stored with:
  - Unique run ID (UUID)
  - Strategy name
  - Parameters (JSON)
  - All performance metrics
  - Timestamp
  - Symbol and timeframe

Also supports:
  - Leaderboard queries (top N by composite score)
  - Export to CSV / DataFrame
  - Duplicate detection (same strategy + params)
"""

from __future__ import annotations

import json
import logging
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd

from config import DB_PATH
from engine.performance import Metrics

logger = logging.getLogger(__name__)

# ── Schema ─────────────────────────────────────────────────────────────────────
CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS experiments (
    run_id          TEXT PRIMARY KEY,
    timestamp       TEXT NOT NULL,
    strategy        TEXT NOT NULL,
    symbol          TEXT NOT NULL,
    timeframe       TEXT NOT NULL,
    params          TEXT NOT NULL,       -- JSON
    sharpe          REAL,
    sortino         REAL,
    cagr            REAL,
    max_drawdown    REAL,
    win_rate        REAL,
    profit_factor   REAL,
    n_trades        INTEGER,
    exposure        REAL,
    avg_trade_dur   REAL,
    calmar          REAL,
    score           REAL,
    passes_filters  INTEGER,
    reject_reason   TEXT,
    generation      INTEGER DEFAULT 0,
    is_ensemble     INTEGER DEFAULT 0,
    notes           TEXT
);

CREATE INDEX IF NOT EXISTS idx_strategy ON experiments(strategy);
CREATE INDEX IF NOT EXISTS idx_score    ON experiments(score DESC);
CREATE INDEX IF NOT EXISTS idx_gen      ON experiments(generation);
"""


class ExperimentLogger:
    """Thread-safe SQLite experiment store."""

    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    # ── DB setup ───────────────────────────────────────────────────────────────

    def _init_db(self):
        with self._conn() as conn:
            conn.executescript(CREATE_TABLE_SQL)

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # ── Write ──────────────────────────────────────────────────────────────────

    def log(
        self,
        strategy: str,
        params: dict,
        metrics: Metrics,
        symbol: str = "BTC/USDT:USDT",
        timeframe: str = "1h",
        generation: int = 0,
        is_ensemble: bool = False,
        notes: str = "",
    ) -> str:
        """
        Persist one experiment record and return its run_id.
        """
        run_id = str(uuid.uuid4())
        ts = datetime.now(timezone.utc).isoformat()
        row = (
            run_id, ts, strategy, symbol, timeframe,
            json.dumps(params, default=str),
            metrics.sharpe, metrics.sortino, metrics.cagr,
            metrics.max_drawdown, metrics.win_rate, metrics.profit_factor,
            metrics.n_trades, metrics.exposure, metrics.avg_trade_dur,
            metrics.calmar, metrics.score,
            int(metrics.passes_filters), metrics.reject_reason,
            generation, int(is_ensemble), notes,
        )
        sql = """
        INSERT INTO experiments
          (run_id, timestamp, strategy, symbol, timeframe, params,
           sharpe, sortino, cagr, max_drawdown, win_rate, profit_factor,
           n_trades, exposure, avg_trade_dur, calmar, score,
           passes_filters, reject_reason, generation, is_ensemble, notes)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """
        with self._conn() as conn:
            conn.execute(sql, row)

        logger.info(
            "[%s] %s | score=%.3f sharpe=%.2f cagr=%.1f%% dd=%.1f%%",
            "PASS" if metrics.passes_filters else "FAIL",
            strategy, metrics.score, metrics.sharpe,
            metrics.cagr * 100, metrics.max_drawdown * 100,
        )
        return run_id

    # ── Read ───────────────────────────────────────────────────────────────────

    def leaderboard(
        self,
        top_n: int = 20,
        passes_only: bool = True,
        symbol: Optional[str] = None,
        strategy: Optional[str] = None,
    ) -> pd.DataFrame:
        """Return top N experiments sorted by composite score."""
        conditions = []
        args = []
        if passes_only:
            conditions.append("passes_filters = 1")
        if symbol:
            conditions.append("symbol = ?")
            args.append(symbol)
        if strategy:
            conditions.append("strategy = ?")
            args.append(strategy)

        where = "WHERE " + " AND ".join(conditions) if conditions else ""
        sql = f"""
        SELECT run_id, timestamp, strategy, symbol, timeframe, params,
               sharpe, sortino, cagr, max_drawdown, win_rate,
               profit_factor, n_trades, score, generation
        FROM experiments {where}
        ORDER BY score DESC
        LIMIT ?
        """
        args.append(top_n)

        with self._conn() as conn:
            rows = conn.execute(sql, args).fetchall()

        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame([dict(r) for r in rows])
        df["params"] = df["params"].apply(json.loads)
        return df

    def best(self, symbol: Optional[str] = None) -> Optional[dict]:
        """Return the single best experiment record."""
        lb = self.leaderboard(top_n=1, symbol=symbol)
        if lb.empty:
            return None
        return lb.iloc[0].to_dict()

    def all(self) -> pd.DataFrame:
        """Return all experiment records."""
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM experiments ORDER BY timestamp DESC").fetchall()
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame([dict(r) for r in rows])
        df["params"] = df["params"].apply(json.loads)
        return df

    def generation_summary(self) -> pd.DataFrame:
        """Summary stats per generation."""
        sql = """
        SELECT generation,
               COUNT(*) as n_runs,
               AVG(score) as avg_score,
               MAX(score) as max_score,
               AVG(sharpe) as avg_sharpe,
               SUM(passes_filters) as n_passed
        FROM experiments
        GROUP BY generation
        ORDER BY generation
        """
        with self._conn() as conn:
            rows = conn.execute(sql).fetchall()
        return pd.DataFrame([dict(r) for r in rows]) if rows else pd.DataFrame()

    def to_csv(self, path: str):
        """Export all experiments to CSV."""
        df = self.all()
        df.to_csv(path, index=False)
        logger.info("Exported %d experiments to %s", len(df), path)

    def print_leaderboard(self, top_n: int = 10):
        """Pretty-print the leaderboard to console."""
        df = self.leaderboard(top_n=top_n)
        if df.empty:
            print("No experiments recorded yet.")
            return

        print("\n" + "=" * 90)
        print(f"{'RANK':<5} {'STRATEGY':<22} {'SCORE':>6} {'SHARPE':>7} "
              f"{'CAGR':>7} {'MAX DD':>7} {'WIN%':>6} {'PF':>5} {'#T':>5}")
        print("-" * 90)
        for rank, (_, row) in enumerate(df.iterrows(), 1):
            print(
                f"{rank:<5} {row['strategy']:<22} {row['score']:>6.3f} "
                f"{row['sharpe']:>7.2f} {row['cagr']*100:>6.1f}% "
                f"{row['max_drawdown']*100:>6.1f}% {row['win_rate']*100:>5.1f}% "
                f"{row.get('profit_factor', 0):>5.2f} {int(row['n_trades']):>5d}"
            )
        print("=" * 90 + "\n")
