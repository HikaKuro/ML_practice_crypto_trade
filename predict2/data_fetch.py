# predict2/data_fetch.py
from typing import Optional
import pandas as pd
import yfinance as yf

_WANTED = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]

def _normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """
    yfinance 由来の列を必ず単層化し、['Open','High','Low','Close','Adj Close','Volume'] に揃える
    """
    out = df.copy()

    # 1) MultiIndex → 単層化
    if isinstance(out.columns, pd.MultiIndex):
        lvl0 = out.columns.get_level_values(0)
        lvll = out.columns.get_level_values(-1)
        # 価格名が第0/最終レベルのどちらにいるかで優先採用
        if any(x in set(lvl0) for x in _WANTED):
            out.columns = lvl0
        elif any(x in set(lvll) for x in _WANTED):
            out.columns = lvll
        else:
            out.columns = ["_".join([str(i) for i in tup if i is not None]) for tup in out.columns]

    # 2) すべて文字列化
    out.columns = [str(c) for c in out.columns]

    # 3) 余計なサフィックス（例: 'Adj Close_Btc-Usd'）を剥がして標準名へ
    rename = {}
    for c in list(out.columns):
        lc = c.lower()
        for base in _WANTED:
            b = base.lower()
            if lc == b or lc.startswith(b + "_"):  # 標準名 or 標準名に接頭している
                rename[c] = base
                break
    if rename:
        out = out.rename(columns=rename)

    # 4) 重複列があれば先勝ちで除去
    if out.columns.has_duplicates:
        out = out.loc[:, ~out.columns.duplicated(keep="first")]

    # 5) Adj Close を保証
    if "Adj Close" not in out.columns and "Close" in out.columns:
        out["Adj Close"] = out["Close"]

    # 6) 必要列だけに揃える（存在するもの）
    cols = [c for c in _WANTED if c in out.columns]
    return out[cols]

def fetch_crypto_prices(symbol: str = "BTC-USD",
                        start: str = "2022-01-01",
                        end: Optional[str] = None,
                        interval: str = "1d",
                        source: str = "yfinance",
                        exchange: str = "binance") -> pd.DataFrame:
    """
    返り値: columns=['Open','High','Low','Close','Adj Close','Volume'] の単層DataFrame（UTC想定）
    """
    if source == "yfinance":
        df = yf.download(
            symbol,
            start=start,
            end=end,
            interval=interval,
            auto_adjust=False,
            group_by="column",  # ← これで単層化寄りになるが、念のため後続でも正規化
        )
        if df.empty:
            raise ValueError(f"No data from yfinance for {symbol}")
        df.index = pd.to_datetime(df.index)
        # 一旦 Title 化（Open/High/...）→ さらに正規化
        df = df.rename(columns=str.title)
        df = _normalize_ohlcv(df)
        return df

    elif source == "ccxt":
        import ccxt
        ex = getattr(ccxt, exchange)()
        market = symbol
        tf = interval

        limit = 1000
        since = int(pd.Timestamp(start, tz="UTC").timestamp() * 1000)
        end_ms = None if end is None else int(pd.Timestamp(end, tz="UTC").timestamp() * 1000)

        all_rows = []
        while True:
            batch = ex.fetch_ohlcv(market, timeframe=tf, since=since, limit=limit)
            if not batch:
                break
            all_rows += batch
            since = batch[-1][0] + 1
            if end_ms and batch[-1][0] >= end_ms:
                break
            if len(batch) < limit:
                break

        if not all_rows:
            raise ValueError(f"No OHLCV from {exchange} for {market}")

        cols = ["Timestamp", "Open", "High", "Low", "Close", "Volume"]
        df = pd.DataFrame(all_rows, columns=cols).set_index("Timestamp")
        df.index = pd.to_datetime(df.index, unit="ms", utc=True)
        df["Adj Close"] = df["Close"]
        return df[["Open", "High", "Low", "Close", "Adj Close", "Volume"]]
    else:
        raise ValueError("source must be 'yfinance' or 'ccxt'")

def to_daily_jst(df: pd.DataFrame) -> pd.DataFrame:
    if df.index.tz is None:
        df = df.tz_localize("UTC")
    df = df.tz_convert("Asia/Tokyo")
    daily = pd.concat([
        df["Open"].resample("1D").first(),
        df["High"].resample("1D").max(),
        df["Low"].resample("1D").min(),
        df["Close"].resample("1D").last(),
        df["Volume"].resample("1D").sum(),
    ], axis=1).dropna(how="any")
    daily["Adj Close"] = daily["Close"]
    return daily

__all__ = ["fetch_crypto_prices", "to_daily_jst"]
