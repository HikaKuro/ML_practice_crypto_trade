# predict2/features.py
import numpy as np
# pandas_ta が numpy.NaN を参照する古い実装対策（NumPy 2.0 互換シム）
if not hasattr(np, "NaN"):
    np.NaN = np.nan

import pandas as pd
import pandas_ta as ta

_WANTED = {"Open","High","Low","Close","Adj Close","Volume"}

def ensure_series(x, name=None):
    if isinstance(x, pd.Series):
        return x
    if isinstance(x, pd.DataFrame):
        s = x.iloc[:, 0]
        return s.rename(name) if name else s
    return pd.Series(x, name=name)

def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    """MultiIndex列を必ず単層化し、標準名に正規化"""
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        lvl0 = out.columns.get_level_values(0)
        lvll = out.columns.get_level_values(-1)
        if any(x in set(lvl0) for x in _WANTED):
            out.columns = lvl0
        elif any(x in set(lvll) for x in _WANTED):
            out.columns = lvll
        else:
            out.columns = ["_".join([str(i) for i in t if i is not None]) for t in out.columns]
    # 文字列化
    out.columns = [str(c) for c in out.columns]
    # 余計なサフィックス（_Btc-Usd等）を剥がす
    ren = {}
    for c in list(out.columns):
        lc = c.lower()
        for base in _WANTED:
            b = base.lower()
            if lc == b or lc.startswith(b + "_"):
                ren[c] = base
                break
    if ren:
        out = out.rename(columns=ren)
    # 重複列を先勝ちで削除
    if out.columns.has_duplicates:
        out = out.loc[:, ~out.columns.duplicated(keep="first")]
    # Adj Closeを保証
    if "Adj Close" not in out.columns and "Close" in out.columns:
        out["Adj Close"] = out["Close"]
    return out

def _mfi_manual(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series, length: int = 14) -> pd.Series:
    """Money Flow Index (0..100) を自前計算して pandas_ta の不安定さを回避"""
    tp = (high + low + close) / 3.0
    mf = tp * volume.astype("float64")
    pmf = mf.where(tp > tp.shift(1), 0.0)
    nmf = mf.where(tp < tp.shift(1), 0.0)
    pmf_sum = pmf.rolling(length).sum()
    nmf_sum = nmf.rolling(length).sum().abs()
    mfr = pmf_sum / nmf_sum.replace(0.0, np.nan)
    mfi = 100.0 - 100.0 / (1.0 + mfr)
    return mfi.clip(0, 100)


def build_features(df: pd.DataFrame, horizon_days: int = 1) -> pd.DataFrame:
    d = _flatten_columns(df)

    # --- リターン・ボラ ---
    d["ret_1"]  = d["Adj Close"].pct_change()
    d["ret_5"]  = d["Adj Close"].pct_change(5)
    d["vol_5"]  = d["ret_1"].rolling(5).std()
    d["vol_20"] = d["ret_1"].rolling(20).std()

    # --- テクニカル（SMAは純pandas＝Series保証） ---
    d["sma_10"] = d["Adj Close"].rolling(10).mean()
    d["sma_20"] = d["Adj Close"].rolling(20).mean()
    # 価格位置などの下あたりに追加
    d["sma_200"] = d["Adj Close"].rolling(200).mean()
    # リーク防止の既存シフト時に自動で1日シフトされます（feats 内に含まれるのでOK）

    bb = ta.bbands(d["Adj Close"], length=20)
    if isinstance(bb, pd.DataFrame) and bb.shape[1] >= 3:
        d["bb_low"]  = bb.iloc[:, 0]
        d["bb_mid"]  = bb.iloc[:, 1]
        d["bb_high"] = bb.iloc[:, 2]

    d["rsi_14"] = ensure_series(ta.rsi(d["Adj Close"], length=14), "rsi_14")
    # ← ここを pandas_ta から自前実装に切替
    d["mfi_14"] = _mfi_manual(d["High"], d["Low"], d["Close"], d["Volume"], length=14).astype("float64")

    vi = ta.vortex(d["High"], d["Low"], d["Close"], length=14)
    if isinstance(vi, pd.DataFrame) and vi.shape[1] >= 2:
        d["vortex_plus"]  = vi.iloc[:, 0]
        d["vortex_minus"] = vi.iloc[:, 1]
    d["cmf"] = ensure_series(ta.cmf(d["High"], d["Low"], d["Close"], d["Volume"], length=20), "cmf")

    # --- 価格位置（Series同士で計算） ---
    adj = ensure_series(d["Adj Close"], "Adj Close")
    sma = ensure_series(d["sma_10"], "sma_10")
    d["dist_sma10"]  = adj.div(sma).sub(1.0)
    d["slope_sma10"] = sma.pct_change()

    # --- リーク防止：前日までにシフト ---
    feats = [c for c in d.columns if c not in ["Open","High","Low","Close","Adj Close","Volume"]]
    d[feats] = d[feats].shift(1)
    
    # --- 目的変数 ---
    h = int(horizon_days)
    d["y_next"] = d["Adj Close"].shift(-h).div(d["Adj Close"]).sub(1.0)

    return d.dropna()
