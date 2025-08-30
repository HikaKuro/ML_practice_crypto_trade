import yfinance as yf
import numpy as np
import pandas as pd
import pandas_ta as ta
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report


def compute_features(df):
    # 移動平均系
    df["SMA_10"] = ta.sma(df["Close"], length=10)
    df["EMA_10"] = ta.ema(df["Close"], length=10)
    df["WMA_10"] = ta.wma(df["Close"], length=10)
    df["HMA_10"] = ta.hma(df["Close"], length=10)
    df["DEMA_10"] = ta.dema(df["Close"], length=10)

    # トレンド系
    macd = ta.macd(df["Close"])
    df["MACD"] = macd["MACD_12_26_9"]
    df["MACD_signal"] = macd["MACDs_12_26_9"]
    df["ADX_14"] = ta.adx(df["High"], df["Low"], df["Close"])["ADX_14"]
    df["CCI_14"] = ta.cci(df["High"], df["Low"], df["Close"])
    df["PSAR"] = ta.psar(df["High"], df["Low"], df["Close"])["PSARl_0.02_0.2"]

    # オシレーター系
    df["RSI_14"] = ta.rsi(df["Close"], length=14)
    stoch = ta.stoch(df["High"], df["Low"], df["Close"])
    df["Stoch_%K"] = stoch["STOCHk_14_3_3"]
    df["Stoch_%D"] = stoch["STOCHd_14_3_3"]
    df["Momentum"] = ta.mom(df["Close"], length=10)
    df["ROC"] = ta.roc(df["Close"], length=10)

    # ボラティリティ系
    df["ATR_14"] = ta.atr(df["High"], df["Low"], df["Close"], length=14)
    bbands = ta.bbands(df["Close"], length=20)
    df["BB_lower"] = bbands.iloc[:, 0]
    df["BB_middle"] = bbands.iloc[:, 1]
    df["BB_upper"] = bbands.iloc[:, 2]
    donchian = ta.donchian(df["High"], df["Low"])
    df["Donchian_L"] = donchian.iloc[:, 0]  # Lower
    df["Donchian_M"] = donchian.iloc[:, 1]  # Middle
    df["Donchian_H"] = donchian.iloc[:, 2]  # Upper

    # 出来高系
    df["OBV"] = ta.obv(df["Close"], df["Volume"])
    df["CMF"] = ta.cmf(df["High"], df["Low"], df["Close"], df["Volume"])
    df["MFI_14"] = ta.mfi(df["High"], df["Low"], df["Close"], df["Volume"])
    df["AD"] = ta.ad(df["High"], df["Low"], df["Close"], df["Volume"])
    df["EOM"] = ta.eom(df["High"], df["Low"], df["Close"], df["Volume"])

    # その他
    df["ZScore"] = ta.zscore(df["Close"], length=20)
    trix = ta.trix(df["Close"])
    df["TRIX"] = trix.iloc[:, 0]  # または trix["TRIX_30_9"]
    df["TRIX_signal"] = trix.iloc[:, 1]
    df["UO"] = ta.uo(df["High"], df["Low"], df["Close"])
    vortex = ta.vortex(df["High"], df["Low"], df["Close"])
    df["VORTEX_plus"] = vortex["VTXP_14"]
    df["VORTEX_minus"] = vortex["VTXM_14"]

    return df

def get_predictions(ticker="AAPL", start="2018-01-01", end="2024-01-01"):
   # 1. データ取得（例：AAPL）
    df = yf.download(ticker, start=start, end=end, auto_adjust=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)
    
    df = compute_features(df)
    # 3. ラベル作成：翌日の終値 > 今日の終値 → 1
    price_diff = (df["Close"].shift(-1) - df["Close"]) / df["Close"]
    df["Target"] = np.where(price_diff > 0.01, 1, np.where(price_diff < -0.01, 0, np.nan))
    df.dropna(subset=["Target"], inplace=True)    # 4. 欠損処理
    df.dropna(inplace = True)
    
    # 5. 特徴量とラベルを分ける
    features = df.drop(columns=["Open", "High", "Low", "Close", "Volume", "Target"])
    labels = df["Target"]
    
    # 6. データ分割（訓練 / テスト）
    X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.2, shuffle=False)
    # スケーリング
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LogisticRegression(C=0.1, solver="liblinear")
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)

    result = df.loc[y_test.index].copy()
    result["Predicted"] = y_pred
    result["Actual"] = y_test.values

    return result, df

if __name__ == "__main__":
    result_df, df = get_predictions()
    print("Accuracy:", accuracy_score(result_df["Actual"], result_df["Predicted"]))
    print(classification_report(result_df["Actual"], result_df["Predicted"]))