"""
data/cache.py — Parquet-based caching layer for OHLCV data.

Strategy:
  - Each (symbol, timeframe) pair is stored as a parquet file.
  - On load, we merge cached rows with any new download and re-save.
  - File names use sanitised symbol strings (e.g. BTC_USDT_USDT__1h.parquet).
"""

import logging
from pathlib import Path
from typing import Optional

import pandas as pd

from config import DATA_DIR

logger = logging.getLogger(__name__)


def _cache_path(symbol: str, timeframe: str) -> Path:
    """Derive the parquet file path for a given symbol+timeframe."""
    safe = symbol.replace("/", "_").replace(":", "_")
    return DATA_DIR / f"{safe}__{timeframe}.parquet"


class DataCache:
    """Read/write OHLCV DataFrames to/from parquet files."""

    # ── Public API ─────────────────────────────────────────────────────────────

    def save(self, symbol: str, timeframe: str, df: pd.DataFrame) -> None:
        """Persist (or merge) a DataFrame for the given symbol/timeframe."""
        if df.empty:
            return

        path = _cache_path(symbol, timeframe)
        df = self._normalise(df)

        if path.exists():
            existing = pd.read_parquet(path)
            combined = pd.concat([existing, df])
            combined = combined[~combined.index.duplicated(keep="last")]
            combined.sort_index(inplace=True)
            combined.to_parquet(path)
        else:
            df.to_parquet(path)

        logger.debug(
            "Cache saved: %s %s  → %d rows  (%s → %s)",
            symbol, timeframe, len(df),
            df.index[0], df.index[-1],
        )

    def load(
        self,
        symbol: str,
        timeframe: str,
        start: Optional[pd.Timestamp] = None,
        end: Optional[pd.Timestamp] = None,
    ) -> pd.DataFrame:
        """Load cached data, optionally filtered by date range."""
        path = _cache_path(symbol, timeframe)
        if not path.exists():
            return pd.DataFrame()

        df = pd.read_parquet(path)
        if start is not None:
            df = df[df.index >= start]
        if end is not None:
            df = df[df.index <= end]

        logger.debug(
            "Cache hit: %s %s  → %d rows  (%s → %s)",
            symbol, timeframe,
            len(df),
            df.index[0] if not df.empty else "N/A",
            df.index[-1] if not df.empty else "N/A",
        )
        return df

    def exists(self, symbol: str, timeframe: str) -> bool:
        return _cache_path(symbol, timeframe).exists()

    def latest_timestamp(self, symbol: str, timeframe: str) -> Optional[pd.Timestamp]:
        """Return the most recent cached timestamp, or None if cache is empty."""
        path = _cache_path(symbol, timeframe)
        if not path.exists():
            return None
        df = pd.read_parquet(path)
        return df.index[-1] if not df.empty else None

    # ── Internal helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _normalise(df: pd.DataFrame) -> pd.DataFrame:
        """Ensure consistent column names and UTC DatetimeIndex."""
        df = df.copy()
        df.columns = [c.lower() for c in df.columns]
        if not isinstance(df.index, pd.DatetimeIndex):
            if "timestamp" in df.columns:
                df.index = pd.to_datetime(df["timestamp"], utc=True)
                df.drop(columns=["timestamp"], inplace=True, errors="ignore")
            else:
                df.index = pd.to_datetime(df.index, utc=True)
        else:
            if df.index.tz is None:
                df.index = df.index.tz_localize("UTC")
            else:
                df.index = df.index.tz_convert("UTC")
        df.index.name = "timestamp"
        required = {"open", "high", "low", "close", "volume"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"DataFrame missing columns: {missing}")
        return df[["open", "high", "low", "close", "volume"]].astype(float)
