"""
data/downloader.py — Binance USDT-M Futures historical data downloader.

Uses ccxt to paginate through Binance's /fapi/v1/klines endpoint.
All public OHLCV data is available without authentication.

Usage:
    dl = DataDownloader()
    df = dl.fetch("BTC/USDT:USDT", "1h", "2022-01-01", "2024-01-01")
"""

import logging
import time
from datetime import datetime, timezone
from typing import Optional

import ccxt
import pandas as pd

from config import BINANCE_API_KEY, BINANCE_API_SECRET, FETCH_LIMIT
from .cache import DataCache

logger = logging.getLogger(__name__)


class DataDownloader:
    """Downloads and caches OHLCV data from Binance USDT-M Futures."""

    EXCHANGE_ID = "binanceusdm"
    RATE_LIMIT_SLEEP = 0.2   # seconds between paginated requests

    def __init__(self, use_cache: bool = True):
        self.cache = DataCache() if use_cache else None
        self._exchange = self._build_exchange()

    # ── Public API ─────────────────────────────────────────────────────────────

    def fetch(
        self,
        symbol: str,
        timeframe: str,
        start: str | datetime,
        end: Optional[str | datetime] = None,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """
        Return OHLCV DataFrame for symbol/timeframe between start and end.

        Parameters
        ----------
        symbol:     e.g. "BTC/USDT:USDT"
        timeframe:  e.g. "1h"
        start:      ISO string or datetime
        end:        ISO string or datetime (defaults to now)
        force_refresh: ignore cache and re-download

        Returns
        -------
        pd.DataFrame with UTC DatetimeIndex and columns
        [open, high, low, close, volume]
        """
        start_ts = self._to_ts(start)
        end_ts = self._to_ts(end) if end else int(datetime.now(timezone.utc).timestamp() * 1000)

        # ── Cache fast-path ────────────────────────────────────────────────────
        if self.cache and not force_refresh:
            cached = self.cache.load(symbol, timeframe)
            if not cached.empty:
                cached_start = int(cached.index[0].timestamp() * 1000)
                cached_end = int(cached.index[-1].timestamp() * 1000)

                if cached_start <= start_ts and cached_end >= end_ts:
                    logger.info("Full cache hit: %s %s", symbol, timeframe)
                    return self._filter(cached, start_ts, end_ts)

                # Partial: only download what's missing
                if cached_start <= start_ts:
                    # Need newer data only
                    fetch_from = cached_end + 1
                    new = self._download(symbol, timeframe, fetch_from, end_ts)
                    if not new.empty and self.cache:
                        self.cache.save(symbol, timeframe, new)
                    combined = pd.concat([cached, new]).drop_duplicates()
                    combined.sort_index(inplace=True)
                    return self._filter(combined, start_ts, end_ts)

        # ── Full download ──────────────────────────────────────────────────────
        logger.info("Downloading %s %s from %s", symbol, timeframe, start)
        df = self._download(symbol, timeframe, start_ts, end_ts)
        if df.empty:
            logger.warning("No data returned for %s %s", symbol, timeframe)
            return df
        if self.cache:
            self.cache.save(symbol, timeframe, df)
        return self._filter(df, start_ts, end_ts)

    def list_symbols(self) -> list[str]:
        """Return all tradeable USDT-M perpetual futures symbols."""
        markets = self._exchange.load_markets()
        return [
            s for s, m in markets.items()
            if m.get("type") == "swap" and m.get("quote") == "USDT" and m.get("active")
        ]

    # ── Internal helpers ───────────────────────────────────────────────────────

    def _download(
        self, symbol: str, timeframe: str, start_ms: int, end_ms: int
    ) -> pd.DataFrame:
        """Paginate through the exchange and return a combined DataFrame."""
        all_rows = []
        since = start_ms

        while since < end_ms:
            try:
                raw = self._exchange.fetch_ohlcv(
                    symbol,
                    timeframe=timeframe,
                    since=since,
                    limit=FETCH_LIMIT,
                )
            except ccxt.RateLimitExceeded:
                logger.warning("Rate limit hit — sleeping 10s")
                time.sleep(10)
                continue
            except ccxt.NetworkError as exc:
                logger.error("Network error: %s — retrying in 5s", exc)
                time.sleep(5)
                continue
            except Exception as exc:
                logger.error("Unexpected error fetching %s: %s", symbol, exc)
                break

            if not raw:
                break

            all_rows.extend(raw)
            last_ts = raw[-1][0]

            if last_ts >= end_ms or len(raw) < FETCH_LIMIT:
                break

            since = last_ts + 1
            time.sleep(self.RATE_LIMIT_SLEEP)

        if not all_rows:
            return pd.DataFrame()

        df = pd.DataFrame(
            all_rows, columns=["timestamp", "open", "high", "low", "close", "volume"]
        )
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        df.set_index("timestamp", inplace=True)
        df = df.astype(float)
        df = df[~df.index.duplicated(keep="last")]
        df.sort_index(inplace=True)
        return df

    @staticmethod
    def _build_exchange() -> ccxt.binanceusdm:
        exchange = ccxt.binanceusdm(
            {
                "apiKey": BINANCE_API_KEY,
                "secret": BINANCE_API_SECRET,
                "enableRateLimit": True,
                "options": {"defaultType": "future"},
            }
        )
        exchange.load_markets()
        return exchange

    @staticmethod
    def _to_ts(dt: str | datetime | None) -> int:
        """Convert a date string or datetime to millisecond timestamp."""
        if dt is None:
            return int(datetime.now(timezone.utc).timestamp() * 1000)
        if isinstance(dt, str):
            dt = datetime.fromisoformat(dt).replace(tzinfo=timezone.utc)
        elif isinstance(dt, datetime) and dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp() * 1000)

    @staticmethod
    def _filter(df: pd.DataFrame, start_ms: int, end_ms: int) -> pd.DataFrame:
        start_dt = pd.Timestamp(start_ms, unit="ms", tz="UTC")
        end_dt = pd.Timestamp(end_ms, unit="ms", tz="UTC")
        return df[(df.index >= start_dt) & (df.index <= end_dt)].copy()
