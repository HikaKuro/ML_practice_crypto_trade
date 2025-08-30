import yfinance as yf
import numpy as np
setattr(np, "NaN", np.nan)  # ← NumPy2でも np.NaN を生やす
import pandas as pd
import pandas_ta as ta
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score, confusion_matrix, roc_auc_score, balanced_accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
from sklearn.base import clone
import os
from datetime import timedelta
from trade_sym import backtest_vs_buyhold
import warnings
warnings.filterwarnings("ignore", message="pkg_resources is deprecated as an API")


# 取引条件（どこからでも参照できるようにグローバル定義）
BT_KWARGS = dict(initial_cash=100.0, fee_bps=10.0, use_next_open=True)


def _ensure_single_level_columns(df: pd.DataFrame, ticker: str | None = None) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        lvl0 = list(map(str, df.columns.get_level_values(0)))
        lvl1 = list(map(str, df.columns.get_level_values(1)))
        ohlcv = {"Open","High","Low","Close","Adj Close","Volume"}

        if ohlcv.issubset(set(lvl0)):
            # (OHLCV, Ticker) 型
            df.columns = df.columns.get_level_values(0)
        elif ohlcv.issubset(set(lvl1)):
            # (Ticker, OHLCV) 型
            df.columns = df.columns.get_level_values(1)
        else:
            # どちらのレベルにもOHLCVが無い＝複数ティッカー or 変則系
            if ticker is not None:
                if ticker in df.columns.get_level_values(0):
                    df = df.xs(ticker, axis=1, level=0, drop_level=True)
                elif ticker in df.columns.get_level_values(1):
                    df = df.xs(ticker, axis=1, level=1, drop_level=True)
            # それでもMultiIndexなら連結名にフォールバック
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = ["_".join(map(str, tup)) for tup in df.columns]
    # 最後に重複列名を削除（先勝ち）
    df = df.loc[:, ~df.columns.duplicated()].copy()
    return df

def load_or_update_prices(
    ticker: str,
    start: str,
    end: str,
    cache_dir: str = "data",
    auto_adjust: bool = False,
    force_refresh: bool = False,
    incremental: bool = True,
) -> pd.DataFrame:
    """
    価格データのキャッシュを使う。
      - 既存キャッシュがあれば、必要に応じて不足分だけ yfinance から増分DLし追記
      - なければDLして保存
    返り値は [start, end] を含む範囲で切り出して返す
    """
    os.makedirs(cache_dir, exist_ok=True)
    suffix = "adj" if auto_adjust else "raw"
    path = os.path.join(cache_dir, f"{ticker}_{suffix}.parquet")

    start_ts = pd.to_datetime(start).tz_localize(None)
    end_ts   = pd.to_datetime(end).tz_localize(None)

# load_or_update_prices 内の _dl を差し替え
    def _dl(_start, _end):
        _df = yf.download(
            ticker, start=_start, end=_end,
            auto_adjust=auto_adjust, progress=False,
            group_by="column"
        )
        # ★ 失敗/空対策
        if _df is None or len(_df) == 0:
            return pd.DataFrame(columns=["Open","High","Low","Close","Adj Close","Volume"])
        _df.index = pd.to_datetime(_df.index).tz_localize(None)
        _df = _ensure_single_level_columns(_df, ticker=ticker)
        return _df

    if (not os.path.exists(path)) or force_refresh:
        # 初回 or 強制リフレッシュ
        df_all = _dl(start_ts, end_ts + timedelta(days=1))
        # ★ ここを追加：重複列除去＋ソートしてから保存
        df_all = df_all.loc[:, ~df_all.columns.duplicated()].sort_index()
        df_all.to_parquet(path)
    else:
        # 既存キャッシュを読み込み
        df_all = pd.read_parquet(path)
        df_all.index = pd.to_datetime(df_all.index).tz_localize(None)
        # 必要なら不足分のみ増分取得（前方方向）
        if incremental and len(df_all) > 0:
            last_cached = df_all.index.max()
            # endがキャッシュより先なら不足分を取得
            if last_cached < end_ts:
                dl_start = last_cached + timedelta(days=1)
                if dl_start <= end_ts:
                    df_new = _dl(dl_start, end_ts + timedelta(days=1))
                    if not df_new.empty:
                        df_all = pd.concat([df_all, df_new])
                        df_all = df_all.loc[:, ~df_all.columns.duplicated()].sort_index()
                        df_all.to_parquet(path)

        else:
            # 非incrementalなら、指定期間で取り直して保存
            df_all = _dl(start_ts, end_ts + timedelta(days=1))
            df_all.to_parquet(path)
            df_all = df_all.loc[:, ~df_all.columns.duplicated()].sort_index()


    # 解析で使う範囲だけ切り出し（存在しない列があってもOKにする）
    df_slice = df_all.loc[(df_all.index >= start_ts) & (df_all.index <= end_ts)].copy()
    return df_slice

def sanitize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["Open","High","Low","Close","Adj Close","Volume"]
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    # OHLC/Adj Close: float64 へキャストのみ（0は入れない）
    for c in ["Open","High","Low","Close","Adj Close"]:
        if c in df.columns:
            df[c] = df[c].astype("float64")

    # Volume: float64 で 0 埋め
    if "Volume" in df.columns:
        df["Volume"] = df["Volume"].astype("float64").fillna(0.0)

    return df

def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    # 移動平均系
    df["SMA_10"] = ta.sma(df["Close"], length=10)
    df["EMA_10"] = ta.ema(df["Close"], length=10)
    df["WMA_10"] = ta.wma(df["Close"], length=10)
    df["HMA_10"] = ta.hma(df["Close"], length=10)
    df["DEMA_10"] = ta.dema(df["Close"], length=10)

    # トレンド系
    macd = ta.macd(df["Close"])
    if macd is None or macd.empty:
        df["MACD"] = np.nan
        df["MACD_signal"] = np.nan
    else:
        df["MACD"]        = macd.get("MACD_12_26_9", macd.iloc[:, 0])
        df["MACD_signal"] = macd.get("MACDs_12_26_9", macd.iloc[:, 1] if macd.shape[1] > 1 else macd.iloc[:, 0])

    adx = ta.adx(df["High"], df["Low"], df["Close"])
    df["ADX_14"] = adx["ADX_14"] if adx is not None and not adx.empty else np.nan
    df["CCI_14"] = ta.cci(df["High"], df["Low"], df["Close"])

    psar = ta.psar(df["High"], df["Low"], df["Close"])
    df["PSAR"] = psar["PSARl_0.02_0.2"] if psar is not None and not psar.empty else np.nan

    # オシレーター系
    df["RSI_14"] = ta.rsi(df["Close"], length=14)

    stoch = ta.stoch(df["High"], df["Low"], df["Close"])
    if stoch is None or stoch.empty:
        df["Stoch_%K"] = np.nan
        df["Stoch_%D"] = np.nan
    else:
        df["Stoch_%K"] = stoch.get("STOCHk_14_3_3", stoch.iloc[:, 0])
        df["Stoch_%D"] = stoch.get("STOCHd_14_3_3", stoch.iloc[:, 1] if stoch.shape[1] > 1 else stoch.iloc[:, 0])

    df["Momentum"] = ta.mom(df["Close"], length=10)
    df["ROC"] = ta.roc(df["Close"], length=10)

    # ボラティリティ系
    df["ATR_14"] = ta.atr(df["High"], df["Low"], df["Close"], length=14)

    bbands = ta.bbands(df["Close"], length=20)
    if bbands is None or bbands.empty:
        df["BB_lower"] = np.nan; df["BB_middle"] = np.nan; df["BB_upper"] = np.nan
    else:
        df["BB_lower"]  = bbands.iloc[:, 0]
        df["BB_middle"] = bbands.iloc[:, 1]
        df["BB_upper"]  = bbands.iloc[:, 2]

    donchian = ta.donchian(df["High"], df["Low"])
    if donchian is None or donchian.empty:
        df["Donchian_L"] = np.nan; df["Donchian_M"] = np.nan; df["Donchian_H"] = np.nan
    else:
        df["Donchian_L"] = donchian.iloc[:, 0]
        df["Donchian_M"] = donchian.iloc[:, 1]
        df["Donchian_H"] = donchian.iloc[:, 2]

    # 出来高系（Volume は float64 済み）
    df["OBV"] = ta.obv(df["Close"], df["Volume"])
    df["CMF"] = ta.cmf(df["High"], df["Low"], df["Close"], df["Volume"])
    df["MFI_14"] = ta.mfi(df["High"], df["Low"], df["Close"], df["Volume"])
    df["AD"]  = ta.ad(df["High"], df["Low"], df["Close"], df["Volume"])
    df["EOM"] = ta.eom(df["High"], df["Low"], df["Close"], df["Volume"])

    # その他
    df["ZScore"] = ta.zscore(df["Close"], length=20)

    trix = ta.trix(df["Close"])
    if trix is None or trix.empty:
        df["TRIX"] = np.nan; df["TRIX_signal"] = np.nan
    else:
        df["TRIX"]        = trix.iloc[:, 0]
        df["TRIX_signal"] = trix.iloc[:, 1] if trix.shape[1] > 1 else trix.iloc[:, 0]

    df["UO"] = ta.uo(df["High"], df["Low"], df["Close"])
    vortex = ta.vortex(df["High"], df["Low"], df["Close"])
    if vortex is None or vortex.empty:
        df["VORTEX_plus"] = np.nan; df["VORTEX_minus"] = np.nan
    else:
        df["VORTEX_plus"]  = vortex.get("VTXP_14", vortex.iloc[:, 0])
        df["VORTEX_minus"] = vortex.get("VTXM_14", vortex.iloc[:, 1] if vortex.shape[1] > 1 else vortex.iloc[:, 0])

    # 追加特徴
    df["RET_1"] = df["Close"].pct_change(1)
    df["RET_5"] = df["Close"].pct_change(5)
    df["dist_SMA10"]  = df["Close"] / df["SMA_10"] - 1.0
    df["slope_SMA10"] = df["SMA_10"].pct_change(1)

    eps = 1e-12
    width = (df["BB_upper"] - df["BB_lower"]).replace(0, eps)
    df["BB_pos"] = (df["Close"] - df["BB_lower"]) / width
    df["ATRP_14"] = df["ATR_14"] / (df["Close"].abs() + eps)
    return df



# -------- シフト：非OHLCV/Target列はすべて前日値に上書き --------
def shift_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    do_not_shift = {"Open", "High", "Low", "Close", "Adj Close", "Volume", "Target"}
    for col in df.columns:
        if col not in do_not_shift:
            df[col] = df[col].shift(1)   # ← 上書き
    return df

# -------- ラベル作成＋シフト＋欠損除去 --------
def build_dataset(df: pd.DataFrame, updown_threshold: float = 0.01) -> pd.DataFrame:
    # 特徴量計算
    df = sanitize_ohlcv(df)          # ★ ここを追加
    df = compute_features(df)

    # 目的変数：翌日の終値 vs 当日の終値（±1%で三値→中立はNaNにして除外）
    price_diff_ratio = (df["Close"].shift(-1) - df["Close"]) / df["Close"]
    df["Target"] = np.where(
        price_diff_ratio >  updown_threshold, 1,
        np.where(price_diff_ratio < -updown_threshold, 0, np.nan)
    )

    # 特徴量を前日までの情報に統一
    df = shift_all_indicators(df)

    # 欠損除去（指標の初期期間・シフト・TargetのNaNをまとめて落とす）
    df = df.dropna().copy()
    return df

# -------- 閾値最適化（検証データでやること） --------
def optimize_threshold_by_profit(y_true, y_proba, df, 
                                 min_pos_rate=0.2, max_pos_rate=0.6,
                                 **bt_kwargs):
    candidates = np.linspace(0.01, 0.99, 99)
    best_t, best_ret = 0.5, -np.inf
    for t in candidates:
        y_pred = (y_proba >= t).astype(int)
        ppr = y_pred.mean()
        # PPR帯の外はスキップ
        if not (min_pos_rate <= ppr <= max_pos_rate):
            continue

        tmp = df.loc[y_true.index, ["Close"]].copy()
        tmp["Predicted"] = y_pred
        tmp["Actual"]    = y_true.values
        _, summary, _ = backtest_vs_buyhold(tmp, df, **bt_kwargs)
        if summary["strategy_final"] > best_ret:
            best_ret = summary["strategy_final"]
            best_t = t
    return best_t, best_ret

def choose_threshold_by_profit(y_val, proba_val, df, **bt_kwargs):
    # 例: PPRは 20〜60% に制限（必要に応じて動かしてOK）
    t1, ret1 = optimize_threshold_by_profit(y_val, proba_val, df, 
                                            min_pos_rate=0.2, max_pos_rate=0.6,
                                            **bt_kwargs)
    proba_flip = 1.0 - proba_val
    t2, ret2 = optimize_threshold_by_profit(y_val, proba_flip, df, 
                                            min_pos_rate=0.2, max_pos_rate=0.6,
                                            **bt_kwargs)
    return (t2, True, ret2) if ret2 > ret1 else (t1, False, ret1)


def profit_scorer_factory(df, **bt_kwargs):
    def _profit_scorer(estimator, X, y):
        # XはDataFrameのまま（DatetimeIndexを保持）
        if not isinstance(X, pd.DataFrame):
            raise ValueError("X must be a DataFrame with the original index for proper backtest alignment.")
        # yのインデックスをXに揃える
        if not isinstance(y, pd.Series):
            y = pd.Series(y, index=X.index)

        proba  = estimator.predict_proba(X)[:, 1]
        y_pred = (proba >= 0.5).astype(int)

        tmp = pd.DataFrame(index=X.index)
        tmp["Close"]     = df.loc[X.index, "Close"]    # 日付でアライン
        tmp["Predicted"] = y_pred
        tmp["Actual"]    = y.values

        _, summary, _ = backtest_vs_buyhold(tmp, df, **bt_kwargs)
        return float(summary["strategy_final"])
    return _profit_scorer

def get_predictions(ticker="AAPL", start="2018-01-01", end="2025-07-29",
                    threshold=0.01, k_top=20, metric_for_threshold="balanced", return_mode="pair"):
    # --- データ準備 ---
    bt_kwargs = dict(initial_cash=100.0, fee_bps=10.0, use_next_open=True)
    
    df = load_or_update_prices(ticker, start, end, cache_dir="data", auto_adjust=False, force_refresh=False, incremental=True)
    
    df = build_dataset(df, updown_threshold=threshold)

    base_drop = ["Open","High","Low","Close","Adj Close","Volume","Target"]
    feature_cols = [c for c in df.columns if c not in base_drop]
    X_all = df[feature_cols].select_dtypes(include=[np.number])  # ★ ここで数値限定
    X, y = X_all, df["Target"]


    # --- 外部テストは最後の20% ---
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    # 閾値最適化用に、訓練の最後の20%を検証として確保
    X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.2, shuffle=False)

    # 片側クラス対策
    if y_tr.nunique() < 2:
        # 閾値が厳しすぎる/局面の偏りなど。素直に結合して学習に回す。
        X_tr, y_tr = X_train, y_train

    # --- 1) 軽いCV（TSS×RandSearch）でハイパラ探索（X_trのみ） ---
    tss = TimeSeriesSplit(n_splits=4)
    param_dist = {
        "n_estimators": [400, 800, 1200],
        "max_depth": [None, 12, 18, 24],
        "min_samples_leaf": [5, 10, 20],
        "max_features": ["sqrt", "log2", 0.5],
    }
    base_rf = RandomForestClassifier(class_weight="balanced_subsample", n_jobs=-1, random_state=42)
    scorer = profit_scorer_factory(df, **BT_KWARGS)
    search = RandomizedSearchCV(
        base_rf,
        param_distributions=param_dist,
        n_iter=15,
        scoring=scorer,
        cv=tss,
        n_jobs=1,              # ← ここを1に
        random_state=42
    )

    search.fit(X_tr, y_tr)
    best_rf = search.best_estimator_

    # --- 2) 重要度→上位特徴抽出（X_trに対して） ---
    importances = pd.Series(best_rf.feature_importances_, index=X_tr.columns).sort_values(ascending=False)
    k_top = min(k_top, importances.shape[0])
    top_features = importances.head(k_top).index.tolist()

    # --- 3) 上位特徴のみで再学習（best_rfのパラメータを継承） ---
    rf_top = clone(best_rf)
    #rf_top.fit(X_tr[top_features], y_tr)

    # --- 4) 確率校正（X_tr内でTimeSeriesSplit CV） ---
    cal = CalibratedClassifierCV(
        estimator=rf_top, method="isotonic",
        cv=TimeSeriesSplit(n_splits=3))
    cal.fit(X_train[top_features], y_train)

    # --- 5) 検証で閾値最適化（双方向・収益最大化） ---
    proba_val_raw = cal.predict_proba(X_val[top_features])[:, 1]
    best_t, flip, best_ret = choose_threshold_by_profit(
        y_val, proba_val_raw, df, **BT_KWARGS
    )

    proba_val_used = (1.0 - proba_val_raw) if flip else proba_val_raw
    ppr_val = (proba_val_used >= best_t).mean() if y_val.nunique() >= 2 else float("nan")

    # （お好みで）AUCは参考値として別途出す
    if y_val.nunique() >= 2:
        from sklearn.metrics import roc_auc_score
        print(f"[val] AUC (used probs) = {roc_auc_score(y_val, proba_val_used):.3f}, flip={flip}")
    print(f"🔧 Best threshold by PROFIT: {best_t:.2f}  | best_final_equity=${best_ret:.2f}")

    # --- 6) テスト評価（flip を適用） ---
    proba_test = cal.predict_proba(X_test[top_features])[:, 1]
    if flip:
        proba_test = 1.0 - proba_test
    y_pred_test = (proba_test >= best_t).astype(int)

    # 閾値決定のすぐ後
    proba_val_raw = cal.predict_proba(X_val[top_features])[:, 1]
    proba_val_used = (1.0 - proba_val_raw) if flip else proba_val_raw
    ppr_val = (proba_val_used >= best_t).mean() if y_val.nunique() >= 2 else float("nan")

    # --- 7) 結果とログ ---
    result = df.loc[y_test.index, ["Close"]].copy()
    result["Proba_Up"] = proba_test
    result["Predicted"] = y_pred_test
    result["Actual"] = y_test.values
    print("\n📊 Feature Importances (Top {}):".format(k_top))
    print(importances.head(k_top))
    print(f"\n🔧 Best threshold by PROFIT: {best_t:.2f}  | best_final_equity=${best_ret:.2f}")    
    print("\n📈 Test Accuracy:", accuracy_score(y_test, y_pred_test))
    print(classification_report(y_test, y_pred_test))

    #ppr_val  = (cal.predict_proba(X_val[top_features])[:,1] >= best_t).mean() if y_val.nunique()>=1 else float("nan")
    ppr_test = (proba_test >= best_t).mean()
    print(f"Val positive prediction rate:  {ppr_val:.2%}" if ppr_val==ppr_val else "Val PPR: n/a")
    print(f"Test positive prediction rate: {ppr_test:.2%}")
    print("Confusion matrix (test):\n", confusion_matrix(y_test, y_pred_test))
    print("Test balanced accuracy:", balanced_accuracy_score(y_test, y_pred_test))
    print("Test ROC-AUC (probas):", roc_auc_score(y_test, proba_test))

    # 追加: 可視化用に正誤のDFを用意
    correct_mask   = result["Predicted"] == result["Actual"]
    correct_df     = result[correct_mask].copy()
    incorrect_df   = result[~correct_mask].copy()
    payload = {
        "result": result,
        "df": df,
        "correct_df": correct_df,
        "incorrect_df": incorrect_df,
    }
    if return_mode == "dict":
        return payload
    elif return_mode == "quad":
        return result, df, correct_df, incorrect_df
    else:  # "pair"
        return result, df
    
if __name__ == "__main__":
    result_df, df = get_predictions()
    print("Accuracy:", accuracy_score(result_df["Actual"], result_df["Predicted"]))
    print(classification_report(result_df["Actual"], result_df["Predicted"]))
    eq, summary, trades = backtest_vs_buyhold(result_df, df, **BT_KWARGS)
    print(summary)
    print(trades.head())

# ざっくり可視化（任意）
import matplotlib.pyplot as plt
eq.plot(figsize=(12,4))
plt.title("Equity Curve: Strategy vs Buy & Hold ($100 start)")
plt.ylabel("$")
plt.tight_layout()
plt.show()