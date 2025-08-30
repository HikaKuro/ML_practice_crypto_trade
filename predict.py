import yfinance as yf
import pandas as pd
import pandas_ta as ta
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_curve
from trade_sym import backtest_vs_buyhold
scaler = StandardScaler()

# -----------------------------
# 関数：予測処理（再利用用）
# -----------------------------
def get_predictions(ticker="AAPL", start="2018-01-01", end="2024-01-01"):
    df = yf.download(ticker, start=start, end=end, auto_adjust=False)
    df.columns = df.columns.droplevel(1) if isinstance(df.columns, pd.MultiIndex) else df.columns

    # 2. テクニカル指標
    df["SMA_5"] = ta.sma(df["Close"], length=5)
    df["SMA_20"] = ta.sma(df["Close"], length=20)
    df["MACD"] = ta.macd(df["Close"]).iloc[:,0]
    df["BB_high"] = ta.bbands(df["Close"]).iloc[:,0]
    df["BB_low"]  = ta.bbands(df["Close"]).iloc[:,2]
    df["Volume_change"] = df["Volume"].pct_change()
    df["RSI_14"] = ta.rsi(df["Close"], length=14)

    # 3. ラベル作成
    df["Target"] = (df["Close"].shift(-1) > df["Close"]).astype(int)

    # 4. 特徴量をシフトして「前日までの情報」にする
    df["SMA_20_shift"] = df["SMA_20"].shift(1)
    df["SMA_5_shift"] = df["SMA_5"].shift(1)
    df["MACD_shift"] = df["MACD"].shift(1)
    df["BB_high_shift"] = df["BB_high"].shift(1)
    df["BB_low_shift"] = df["BB_low"].shift(1)
    df["Volume_change_shift"] = df["Volume_change"].shift(1)
    df["RSI_14_shift"] = df["RSI_14"].shift(1)

    # 5. 欠損処理（シフトした列とTargetを対象にする）
    df.dropna(subset=["SMA_20_shift", "SMA_5_shift", "MACD_shift", "BB_high_shift", "BB_low_shift", "Volume_change_shift", "RSI_14_shift", "Target"], inplace=True)

    # 6. 特徴量とラベルを分ける
    features = df[["SMA_20_shift", "SMA_5_shift", "MACD_shift", "BB_high_shift", "BB_low_shift", "Volume_change_shift", "RSI_14_shift"]]
    labels = df["Target"]

    # ※インデックス保持のまま分割
    # train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.2, shuffle=False
    )

    # 標準化
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)


    model = LogisticRegression(class_weight="balanced", max_iter=1000)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    y_proba = model.predict_proba(X_test)[:,1]  # クラス1の確率
    for thr in [0.3, 0.4, 0.5, 0.6, 0.7]:
        y_pred_thr = (y_proba >= thr).astype(int)
        print(thr, classification_report(y_test, y_pred_thr))
        
    fpr, tpr, thresholds = roc_curve(y_test, y_proba)
    youden = tpr - fpr
    best_thr = thresholds[youden.argmax()]
    print("Best threshold:", best_thr)
    
    y_pred_best = (y_proba >= best_thr).astype(int)

    # ✅ 修正ポイント：行番号ではなく index ラベルで抽出
    result = df.loc[y_test.index].copy()
    result["Predicted"] = y_pred_best
    result["Actual"] = y_test.values
    result["Correct"] = (result["Predicted"] == result["Actual"])
    correct = result[result["Correct"]]
    incorrect = result[~result["Correct"]]
    print("Classification Report (best threshold):")
    print(classification_report(y_test, y_pred_best))
    return result, df, correct, incorrect


# -----------------------------
# メイン処理（直接実行されたとき）
# -----------------------------
if __name__ == "__main__":
    result_df, df, correct, incorrect = get_predictions()
    print("Accuracy:", accuracy_score(result_df["Actual"], result_df["Predicted"]))
    print(classification_report(result_df["Actual"], result_df["Predicted"]))
    
result_df, df, _, _ = get_predictions()
eq, summary, trades = backtest_vs_buyhold(result_df, df, initial_cash=100.0, fee_bps=10.0, use_next_open=True)

print(summary)
print(trades.head())

# ざっくり可視化（任意）
import matplotlib.pyplot as plt
eq.plot(figsize=(12,4))
plt.title("Equity Curve: Strategy vs Buy & Hold ($100 start)")
plt.ylabel("$")
plt.tight_layout()
plt.show()