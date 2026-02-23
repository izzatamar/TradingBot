"""
engine/fees.py — Fee and funding rate model for Binance USDT-M Futures.

Handles:
  - Taker/maker transaction fees (applied on notional)
  - Slippage (modelled as additional basis points)
  - Periodic funding fees (charged every 8 hours on open positions)
"""

from __future__ import annotations

import pandas as pd

from config import (
    TAKER_FEE,
    MAKER_FEE,
    SLIPPAGE_BPS,
    FUNDING_RATE_DEFAULT,
    FUNDING_BARS,
    DEFAULT_TIMEFRAME,
)


class FeeModel:
    """
    Computes transaction and funding costs for a backtest run.

    Parameters
    ----------
    taker_fee   : float  — fraction of notional (e.g. 0.0004)
    maker_fee   : float  — fraction of notional
    slippage_bps: float  — additional basis points per trade
    funding_rate: float  — rate per 8-hour period (can be a Series)
    timeframe   : str    — used to determine funding_bars
    """

    def __init__(
        self,
        taker_fee: float = TAKER_FEE,
        maker_fee: float = MAKER_FEE,
        slippage_bps: float = SLIPPAGE_BPS,
        funding_rate: float | pd.Series = FUNDING_RATE_DEFAULT,
        timeframe: str = DEFAULT_TIMEFRAME,
    ):
        self.taker_fee = taker_fee
        self.maker_fee = maker_fee
        self.slippage_bps = slippage_bps
        self.funding_rate = funding_rate
        self.funding_bars = FUNDING_BARS.get(timeframe, 8)

    # ── Transaction fee ────────────────────────────────────────────────────────

    def entry_cost(self, notional: float, is_maker: bool = False) -> float:
        """Fee paid when entering a position (fraction of notional)."""
        fee_rate = self.maker_fee if is_maker else self.taker_fee
        slippage = self.slippage_bps / 10_000
        return notional * (fee_rate + slippage)

    def exit_cost(self, notional: float, is_maker: bool = False) -> float:
        """Fee paid when closing a position (fraction of notional)."""
        fee_rate = self.maker_fee if is_maker else self.taker_fee
        slippage = self.slippage_bps / 10_000
        return notional * (fee_rate + slippage)

    def round_trip_cost_pct(self) -> float:
        """Total round-trip cost as fraction of notional (entry + exit)."""
        return 2 * (self.taker_fee + self.slippage_bps / 10_000)

    # ── Funding fee ────────────────────────────────────────────────────────────

    def funding_mask(self, index: pd.DatetimeIndex) -> pd.Series:
        """
        Return a boolean Series that is True at bars where funding is charged.

        For time-indexed data: funding at 00:00, 08:00, 16:00 UTC.
        For non-datetime index: every self.funding_bars bars.
        """
        if isinstance(index, pd.DatetimeIndex):
            # Funding charged at 00:00, 08:00, 16:00 UTC
            hours = index.hour
            mask = (hours % 8 == 0)
            return pd.Series(mask, index=index)
        else:
            mask = pd.Series(False, index=index)
            mask.iloc[::self.funding_bars] = True
            return mask

    def funding_cost_series(
        self,
        positions: pd.Series,
        notional: pd.Series,
        index: pd.DatetimeIndex,
    ) -> pd.Series:
        """
        Compute per-bar funding cost.

        Parameters
        ----------
        positions : Series of {-1, 0, 1}
        notional  : Series of position notional value in USDT
        index     : bar timestamps

        Returns
        -------
        pd.Series of funding fee in USDT per bar (always non-negative cost)
        """
        mask = self.funding_mask(index)
        rate = self.funding_rate
        if isinstance(rate, pd.Series):
            rate = rate.reindex(index).fillna(FUNDING_RATE_DEFAULT)

        # Funding is paid by longs when rate > 0, by shorts when rate < 0
        # For simplicity: abs cost = |position| * notional * |rate|
        # (correct sign handling: longs pay when rate > 0, shorts pay when rate < 0)
        cost = positions.abs() * notional * abs(rate) * mask
        return cost.fillna(0.0)
