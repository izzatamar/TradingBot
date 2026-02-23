from .base import BaseStrategy, SignalType
from .trend import EMACrossover, Supertrend
from .mean_reversion import RSIMeanReversion, BollingerBandReversion
from .volatility import ATRBreakout
from .volume import OBVStrategy
from .market_structure import MarketStructure
from .funding import FundingRateBias

STRATEGY_REGISTRY = {
    "ema_crossover": EMACrossover,
    "supertrend": Supertrend,
    "rsi_mean_reversion": RSIMeanReversion,
    "bollinger_reversion": BollingerBandReversion,
    "atr_breakout": ATRBreakout,
    "obv_strategy": OBVStrategy,
    "market_structure": MarketStructure,
    "funding_bias": FundingRateBias,
}

__all__ = [
    "BaseStrategy", "SignalType",
    "EMACrossover", "Supertrend",
    "RSIMeanReversion", "BollingerBandReversion",
    "ATRBreakout",
    "OBVStrategy",
    "MarketStructure",
    "FundingRateBias",
    "STRATEGY_REGISTRY",
]
