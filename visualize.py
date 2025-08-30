import matplotlib.pyplot as plt
from predict_1_2 import get_predictions

# 予測結果と元データを取得
# visualize.py
result_df, df, correct, incorrect = get_predictions(return_mode="quad")

# グラフ描画
plt.figure(figsize=(14, 6))
plt.plot(result_df.index, result_df["Close"], label="Actual Close Price", color="black")

# 上がると予測（1）→ 緑▲マーク
buy_signals = result_df[result_df["Predicted"] == 1]
plt.scatter(buy_signals.index, buy_signals["Close"], color="green", marker="^", label="Predicted ↑")

# 下がると予測（0）→ 赤▼マーク
sell_signals = result_df[result_df["Predicted"] == 0]
plt.scatter(sell_signals.index, sell_signals["Close"], color="red", marker="v", label="Predicted ↓")

plt.title("Predicted vs Actual Close Price")
plt.xlabel("Date")
plt.ylabel("Close Price")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
