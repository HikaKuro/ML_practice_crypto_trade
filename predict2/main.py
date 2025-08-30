# --- bootstrap: 直叩きでもOKにする ---
import os, sys
import pandas as pd
import numpy as np

if __package__ is None or __package__ == "":
    sys.path.append(os.path.dirname(os.path.dirname(__file__)))
    from predict2.config import Config
    from predict2.data_fetch import fetch_crypto_prices
    from predict2.features import build_features
    from predict2.modeling import fit_predict
    from predict2.backtest import backtest_by_signal, best_single_trade, perf_metrics, summarize_trades
    from predict2.strategy import decide_today
    from predict2.tuning import grid_search_thresholds

else:
    from .config import Config
    from .data_fetch import fetch_crypto_prices
    from .features import build_features
    from .modeling import fit_predict
    from .backtest import backtest_by_signal, best_single_trade, perf_metrics, summarize_trades
    from .strategy import decide_today
    from .tuning import grid_search_thresholds

def vol_match_equity(eq: pd.Series, bh: pd.Series, ann=252):
    re = eq.pct_change().dropna()
    rb = bh.pct_change().dropna().reindex(re.index, method="ffill")
    sde = re.std() * np.sqrt(ann)
    sdb = rb.std() * np.sqrt(ann)
    scale = (sdb / sde) if (sde > 0) else 1.0
    eq_scaled = 100.0 * (1.0 + re * scale).cumprod()
    return eq_scaled, float(scale)

def run(cfg: Config):
    # 1) 価格取得
    print("[1/4] fetching...")
    raw = fetch_crypto_prices(
        symbol=cfg.symbol, start=cfg.start, end=cfg.end,
        interval=cfg.interval, source=cfg.source, exchange=cfg.exchange
    )
    try:
        print(f"    -> rows: {len(raw):,} | {raw.index.min().date()} ~ {raw.index.max().date()}")
    except Exception:
        pass
    
    # 2) 特徴量作成
    print("[2/4] building features...")
    feat = build_features(raw, horizon_days=cfg.horizon) 
    raw_aligned = raw.reindex(feat.index)
    try:
        print(f"    -> rows: {len(feat):,} | features: {feat.shape[1] - 6}（OHLCV除く概算）")
    except Exception:
        pass

     # 3) 学習・予測
    print("[3/4] modeling...")
    yhat, model, r2 = fit_predict(feat, n_splits=3, random_state=cfg.random_state)
    yhat_centered = yhat - yhat.rolling(252, min_periods=20).median()
    
    split_dt = pd.Timestamp("2022-01-01")
    mask_tr  = feat.index <  split_dt
    mask_te  = feat.index >= split_dt
    
    # 学習期間(<2022)でチューニング
    best_cfg_oos, best_met_oos = grid_search_thresholds(
        raw_aligned.loc[mask_tr], 
        feat.loc[mask_tr], 
        yhat_centered.loc[mask_tr],
        enter_qs=(0.5,0.55,0.6), 
        exit_qs=(0.35,0.45,0.55),
        vol_qs=(0.8,0.9,0.95),
        fee_bps=cfg.fee_bps, roll_q_days=252
    )
    print(f"[tune/train<2022] best={best_cfg_oos}  Sharpe={best_met_oos['Sharpe']:.2f}  CAGR={best_met_oos['CAGR']:.2%}")
    # その設定を “2022-01-01以降” に固定適用（リスク平準化ONとOFFを比較）
    eq_off, bh_off, _ , trades_off = backtest_by_signal(
        raw_aligned.loc[mask_te], 
        feat.loc[mask_te], yhat_centered.loc[mask_te],
        fee_bps=cfg.fee_bps,
        enter_q=best_cfg_oos["enter_q"],
        exit_q=best_cfg_oos["exit_q"],
        roll_q_days=252, 
        vol_cut_q=best_cfg_oos["vol_q"],
        return_trades=True, use_risk_sizing=False,
        use_trend_filter=True
    )

    eq_on, bh_on, _ , trades_on = backtest_by_signal(
        raw_aligned.loc[mask_te],
        feat.loc[mask_te], yhat_centered.loc[mask_te],
        fee_bps=cfg.fee_bps,
        enter_q=best_cfg_oos["enter_q"],
        exit_q=best_cfg_oos["exit_q"],
        roll_q_days=252, 
        vol_cut_q=best_cfg_oos["vol_q"],
        max_hold_days=12,
        return_trades=True, 
        use_risk_sizing=True,
        target_vol=cfg.target_vol,      # ← 0.60
        max_lev=cfg.max_leverage,       
        use_trend_filter=True
        )

    met_off, met_on = perf_metrics(eq_off), perf_metrics(eq_on)
    ts_off,  ts_on  = summarize_trades(trades_off), summarize_trades(trades_on)
    print(f"[OOS>=2022 no-risk] Sharpe={met_off['Sharpe']:.2f}  DD={met_off['MaxDD']:.2%}  Trades={ts_off['n']}")
    print(f"[OOS>=2022  riskON] Sharpe={met_on['Sharpe']:.2f}  DD={met_on['MaxDD']:.2%}  Trades={ts_on['n']}")
    
    # 4) バックテスト
    print("[4/4] backtesting...")
    best_cfg_all, best_met_all = grid_search_thresholds(
    raw_aligned, feat, yhat_centered,
    enter_qs=(0.50, 0.55, 0.60),
    exit_qs=(0.35, 0.45, 0.55),
    vol_qs=(0.80, 0.90, 0.95),   # ← ここも vol_qs
    fee_bps=cfg.fee_bps, roll_q_days=252
    )
    print(f"[tune] best={best_cfg_all}  Sharpe={best_met_all['Sharpe']:.2f}  CAGR={best_met_all['CAGR']:.2%}")

    # ベスト設定で再バックテスト（★追記部分）
    eq, bh, th, trades = backtest_by_signal(
        raw_aligned,
        feat,
        yhat_centered,
        fee_bps=cfg.fee_bps,
        enter_q=best_cfg_all["enter_q"],
        exit_q=best_cfg_all["exit_q"],
        roll_q_days=252,
        vol_cut_q=best_cfg_all["vol_q"],
        return_trades=True,
        use_trend_filter=True,            # ★追記：OOSと揃える
        use_risk_sizing=True,             # ★追記
        target_vol=cfg.target_vol,        # ★追記（例: 0.60）
        max_lev=cfg.max_leverage,         # ★追記（例: 1.5）
        max_hold_days=12                  # ★追記（OOSで使っているなら）
    )

    best = best_single_trade(raw_aligned["Adj Close"], fee_bps=cfg.fee_bps)   # ★ raw → raw_aligned
    met  = perf_metrics(eq)
    met_bh = perf_metrics(bh)

    # 今日の判断：直近分位（enter）を採用
    # 直近1年のロール中央値（t-1 まで）
    roll_med = yhat.shift(1).rolling(252, min_periods=20).median().iloc[-1]   # ★ min_periods=20
    # 中心化した閾値
    enter_thr_centered = (
        yhat_centered.shift(1)
        .rolling(252, min_periods=20)
        .quantile(best_cfg_all["enter_q"])   # ← cfg.enter_q ではなく best_cfg
        .iloc[-1]
    )
    # 生の予測と比較するため、閾値も“生”に戻す（中央値を足し戻す）
    enter_thr_raw = float(enter_thr_centered + roll_med)
    last_X = feat.drop(columns=["y_next"]).iloc[[-1]] 
    action, ypred_raw = decide_today(model, last_X, float(enter_thr_raw))
    ypred_centered = float(ypred_raw - roll_med)
    eq_scaled, scale = vol_match_equity(eq, bh)
    met_scaled = perf_metrics(eq_scaled)
    print(f"[vol-matched] scale={scale:.2f}  Sharpe={met_scaled['Sharpe']:.2f}  CAGR={met_scaled['CAGR']:.2%}  MaxDD={met_scaled['MaxDD']:.2%}")

    print("=== RESULT ===")
    ts = summarize_trades(trades)
    print(f"Trades: {ts['n']}  Win%: {ts['win_rate']:.1%}  AvgRet: {ts['avg_ret']:.2%}  MedHold: {ts['med_hold']}d")
    #print("R2 (walk-forward):", round(float(r2), 4))
    print(f"    -> R2 (CV-like): {r2:.4f}")
    print("Today decision:", action, "| y_pred(next_day_ret) =", round(ypred_centered, 5), "(centered)")
    print("Enter threshold (centered):", round(float(enter_thr_centered), 5))
    print("Best single trade (net):", best)
    print(f"My Strat  | CAGR: {met['CAGR']:.2%} | Sharpe: {met['Sharpe']:.2f} | MaxDD: {met['MaxDD']:.2%} | Calmar: {met['Calmar']:.2f}")
    print(f"Buy&Hold  | CAGR: {met_bh['CAGR']:.2%} | Sharpe: {met_bh['Sharpe']:.2f} | MaxDD: {met_bh['MaxDD']:.2%} | Calmar: {met_bh['Calmar']:.2f}")
    assert len(raw_aligned) == len(feat), "raw_aligned と feat の長さ不一致"
    assert len(eq) == len(feat), "equity 長さが index+1 になっていない"
    assert np.isfinite(yhat_centered).sum() > 100, "yhat_centered がほぼ NaN"


if __name__ == "__main__":
    cfg = Config()
    run(cfg)
