from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class Trade:
    entry: pd.Timestamp
    exit:  pd.Timestamp
    entry_px: float
    exit_px:  float
    ret_net:  float
    hold_days: int

def backtest_by_signal(df_raw: pd.DataFrame, 
                       df_feat: pd.DataFrame,
                       y_hat: pd.Series, 
                       fee_bps: float = 10.0,
                       enter_q: float = 0.7, 
                       exit_q: float = 0.3,
                       roll_q_days: int | None = 252, 
                       vol_cut_q: float = 0.8,
                       return_trades: bool = False,
                       use_risk_sizing: bool = True,   # ← 追加
                       target_vol: float = 0.6,       # ← 追加（デフォルト）
                       max_lev: float = 1.5,
                       use_trend_filter: bool = True,
                       max_hold_days:int |None = 12
                       ): 
    """
    roll_q_days: 閾値を直近N日予測分布の分位で更新（Noneで従来の固定分位）
    高ボラ日は見送り（vol_20 が直近1年80%タイルを超える）
    """
    idx   = df_feat.index
    close = df_raw["Adj Close"].reindex(idx)
    open_ = df_raw["Open"].reindex(idx).shift(-1)  # 翌日寄りで約定
    yhat  = y_hat.reindex(idx)

    fee = fee_bps / 10000.0
    pos = 0
    cash, shares = 100.0, 0.0
    equity = []

    ma200 = df_feat.get("sma_200")
    if ma200 is not None:
        ma200 = ma200.reindex(idx)

    # 閾値（固定 or ローリング）
    if roll_q_days is None:
        train_cut = int(len(yhat) * 0.7)
        q_enter_series = pd.Series(yhat.iloc[:train_cut].quantile(enter_q), index=idx)
        q_exit_series  = pd.Series(yhat.iloc[:train_cut].quantile(exit_q),  index=idx)
    else:
       q_enter_series = yhat.shift(1).rolling(roll_q_days, min_periods=20).quantile(enter_q)
       q_exit_series  = yhat.shift(1).rolling(roll_q_days, min_periods=20).quantile(exit_q)
    
    # 高ボラ判定用
    vol = df_feat["vol_20"].reindex(idx)
    vol_cut_eff = float(df_feat["__vol_cut_q__"].iloc[0]) if "__vol_cut_q__" in df_feat.columns else vol_cut_q
    hi_vol = vol.shift(1).rolling(252, min_periods=20).quantile(vol_cut_eff)

    # 売買ログ
    trades: list[Trade] = []
    entry_date: pd.Timestamp | None = None
    entry_px: float | None = None
    hold_days = 0

    for t in range(len(idx) - 1):
        th_in  = q_enter_series.iloc[t]
        th_out = q_exit_series.iloc[t]
        px_open  = open_.iloc[t]
        px_close = close.iloc[t]
        # 欠損チェック
        if not (np.isfinite(th_in) and np.isfinite(th_out) and np.isfinite(px_open) and np.isfinite(px_close)):
            equity.append(cash + shares * (px_close if np.isfinite(px_close) else 0.0))
            continue

        # 高ボラはスキップ
        if np.isfinite(vol.iloc[t]) and np.isfinite(hi_vol.iloc[t]) and vol.iloc[t] > hi_vol.iloc[t]:
            equity.append(cash + shares * px_close)
            continue

        # トレンドフィルタ（前日SMA200。featuresで既にt-1なのでshift不要）
        trend_ok = True
        if use_trend_filter and ma200 is not None:
            prev_ma = ma200.iloc[t]
            trend_ok = np.isfinite(prev_ma) and (px_close > prev_ma)

        # --- BUY（トレンド条件を反映）---
        if pos == 0 and trend_ok and yhat.iloc[t] >= th_in:
            px = px_open
            if np.isfinite(px) and px > 0:
                w = 1.0
            if use_risk_sizing:
                ann = np.sqrt(252)
                v = vol.iloc[t]
                if np.isfinite(v) and v > 0:
                    cur_vol = float(v)
                    w = float(np.clip(target_vol / (cur_vol * ann), 0.0, max_lev))
                else:
                    w = 0.0  # 計算不能なら見送り

            if w > 0.0:
                buy_amt = cash * w
                shares += (buy_amt * (1 - fee)) / px
                cash   -= buy_amt
                pos = 1
                entry_date = idx[t + 1]
                entry_px = px

        # --- SELL シグナル（翌日寄りで約定）---
        elif pos == 1 :
            # 価格・閾値はすでに取得済み: px_open, th_out, など
            # 1) 通常のエグジット条件
            do_exit = (yhat.iloc[t] <= th_out)

            # 2) タイム・ストップ（最大保有日数に達したら売却）
            if (max_hold_days is not None) and (hold_days >= max_hold_days):
                do_exit = True

            if do_exit:
                px = px_open
                if np.isfinite(px) and px > 0:
                    cash += shares * px * (1 - fee)   # ← キャッシュに「加算」
                    shares = 0.0
                    pos = 0
                    if return_trades and entry_date is not None and entry_px is not None:
                        ret_net = (px * (1 - fee)) / (entry_px * (1 + fee)) - 1.0
                        trades.append(
                            Trade(
                                entry=entry_date, exit=idx[t + 1],
                                entry_px=entry_px, exit_px=px,
                                ret_net=float(ret_net),
                                hold_days=int((idx[t + 1] - entry_date).days),
                            )
                        )
                    entry_date = None
                    entry_px   = None
                    hold_days  = 0   # リセット

        equity.append(cash + shares * close.iloc[t])
    # その日の終値時点で保有していたら +1、そうでなければ 0 に戻す
    if pos == 1:
        hold_days += 1
    else:
        hold_days = 0

    # 終値で評価
    equity.append(cash + shares * close.iloc[-1])
    eq = pd.Series(equity, index=idx)

    # ベンチマーク（Buy&Hold）
    bh = 100.0 * (close / close.dropna().iloc[0])
    meta = {"enter_q": enter_q, "exit_q": exit_q, "roll_q_days": roll_q_days, "vol_cut_q": vol_cut_eff}    
    if return_trades:
        return eq, bh, meta, trades
    return eq, bh, meta

def best_single_trade(close: pd.Series, fee_bps: float = 10.0) -> dict:
    fee = fee_bps / 10000.0
    min_price, min_date = np.inf, None
    best = {"buy_date": None, "sell_date": None, "gross": 0.0, "net": 0.0}
    for dt, px in close.items():
        if px < min_price: min_price, min_date = px, dt
        gross = px / min_price - 1.0
        net   = (px*(1-fee)) / (min_price*(1+fee)) - 1.0
        if net > best["net"]:
            best = {"buy_date": min_date, "sell_date": dt, "gross": gross, "net": net}
    return best

def perf_metrics(eq: pd.Series) -> dict:
    ret = eq.pct_change().dropna()
    if ret.empty:
        return {"CAGR": np.nan, "Sharpe": np.nan, "MaxDD": np.nan, "Calmar": np.nan}
    years = max((eq.index[-1] - eq.index[0]).days / 365.25, 1e-9)
    cagr = (eq.iloc[-1] / eq.iloc[0])**(1/years) - 1
    vol  = ret.std()
    sharpe = (ret.mean() / (vol if vol>0 else np.nan)) * np.sqrt(365)
    dd = (eq / eq.cummax() - 1).min()
    calmar = (cagr / abs(dd)) if dd < 0 else np.nan
    return {"CAGR": float(cagr), "Sharpe": float(sharpe), "MaxDD": float(dd), "Calmar": float(calmar)}

def trade_stats(eq: pd.Series, close: pd.Series) -> dict:
    # エクイティ曲線から非常に素朴に売買転換を抽出（持ち替え区間を数える）
    pos = (eq.pct_change().rolling(2).sum() != 0).astype(int)  # ざっくり
    # より正確にやるなら backtest内でトレードログを記録する実装に変える
    return {"n_days": int(len(eq)), "equity_end": float(eq.iloc[-1])}

# predict2/backtest.py 末尾あたり
def summarize_trades(trades: list[Trade]) -> dict:
    if not trades: 
        return {"n":0,"win_rate":np.nan,"avg_ret":np.nan,"med_hold":np.nan}
    rets = np.array([t.ret_net for t in trades], float)
    holds= np.array([t.hold_days for t in trades], int)
    win_rate = float((rets>0).mean())
    return {
        "n":len(trades),
        "win_rate":win_rate, 
        "avg_ret":float(rets.mean()), 
        "med_hold":int(np.median(holds))
        }
