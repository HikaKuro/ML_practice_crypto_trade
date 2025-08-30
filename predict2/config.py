# predict2/config.py
from dataclasses import dataclass
from typing import Optional

@dataclass(frozen=True)
class Config:
    symbol: str = "BTC-USD"
    start: str = "2018-01-01"
    end: Optional[str] = None
    interval: str = "1d"
    source: str = "yfinance"   # or "ccxt"
    exchange: str = "binance"
    horizon: int = 5 

    n_splits: int = 5
    random_state: int = 42
# predict2/config.py
from dataclasses import dataclass
from typing import Optional

@dataclass(frozen=True)
class Config:
    symbol: str = "BTC-USD"
    start: str = "2018-01-01"
    end: Optional[str] = None
    interval: str = "1d"
    source: str = "yfinance"   # or "ccxt"
    exchange: str = "binance"

    n_splits: int = 5
    random_state: int = 42

    fee_bps: float = 10.0
    enter_q: float = 0.7
    exit_q: float = 0.5
    fee_bps: float = 10.0
    enter_q: float = 0.7
    exit_q: float = 0.3
    horizon: int = 5
    vol_cut_q: float = 0.7
    target_vol: float = 0.60     # 0.25 → 0.60 に上げる
    max_leverage: float = 1.5 

