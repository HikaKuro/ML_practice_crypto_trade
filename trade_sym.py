import numpy as np
import pandas as pd

def backtest_vs_buyhold(result: pd.DataFrame,
                        df: pd.DataFrame,
                        initial_cash: float = 100.0,
                        fee_bps: float = 10.0,
                        use_next_open: bool = True):
    """
    result: get_predictions()で返した、Predicted/Actual/Correct入りDF（index=日付）
    df    : 元のOHLCV含むデータフレーム（同じインデックスを含むこと）
    initial_cash : 初期資金（$）
    fee_bps      : 片道手数料のベーシスポイント（10=0.10%）
    use_next_open: 約定価格を「翌日の始値」にするか（True）。Falseならシグナル当日の終値。
    """
    idx = result.index
    close = df["Close"].reindex(idx)
    open_ = df["Open"].reindex(idx)

    # 約定価格シリーズ（シグナル日の翌日寄り、最後の日は約定できないのでNaN）
    buy_px  = (open_.shift(-1) if use_next_open else close).copy()
    sell_px = (open_.shift(-1) if use_next_open else close).copy()

    fee = fee_bps / 1e4  # 10 bps = 0.001

    # ---- 戦略（ロングのみ、予測=1でフル投資、0でフル解消） ----
    signal = (result["Predicted"].astype(int)).reindex(idx).fillna(0)
    position = signal.copy()  # 0 or 1 をそのままポジションとする（保持/非保持）

    cash = initial_cash
    shares = 0.0
    equity_series = []

    # トレードログ
    trades = []
    in_pos = False
    entry_date = None
    entry_price = None

    for i, date in enumerate(idx):
        # 当日のシグナル・約定価格
        pos_today = position.iloc[i]
        px_buy = buy_px.iloc[i]
        px_sell = sell_px.iloc[i]

        # 前日のポジ（初日だけ0扱い）
        prev_pos = position.iloc[i-1] if i > 0 else 0

        # エントリー（0→1）: 翌日寄りで買う => 当日の px_buy で約定
        if prev_pos == 0 and pos_today == 1 and pd.notna(px_buy) and cash > 0:
            # 手数料考慮してフル投資
            spend = cash * (1 - fee)
            shares = spend / px_buy if px_buy > 0 else 0.0
            cash = 0.0
            in_pos = True
            entry_date = date
            entry_price = px_buy

        # エグジット（1→0）: 翌日寄りで売る => 当日の px_sell で約定
        if prev_pos == 1 and pos_today == 0 and pd.notna(px_sell) and shares > 0:
            proceeds = shares * px_sell * (1 - fee)
            cash += proceeds
            # トレード記録
            trades.append({
                "entry_date": entry_date,
                "entry_price": entry_price,
                "exit_date": date,
                "exit_price": px_sell,
                "ret": (px_sell / entry_price - 2*fee - 1) if entry_price else np.nan
            })
            shares = 0.0
            in_pos = False
            entry_date = None
            entry_price = None

        # 評価額（その日の終値で評価）
        px_close = close.loc[date]
        equity = cash + (shares * px_close if pd.notna(px_close) else 0.0)
        equity_series.append(equity)

    # 期末にポジションが残っていれば翌日寄りで仕切れないので、そのまま保有評価で終了
    equity_strategy = pd.Series(equity_series, index=idx, name="equity_strategy")

    # ---- Buy & Hold（初日シグナル基準、翌日寄りでフル買い→最後までホールド） ----
    bh_cash = initial_cash
    bh_shares = 0.0

    # 初回の約定価格
    bh_first_px = buy_px.iloc[0] if use_next_open else close.iloc[0]
    if pd.notna(bh_first_px) and bh_first_px > 0:
        bh_shares = (bh_cash * (1 - fee)) / bh_first_px
        bh_cash = 0.0

    bh_equity_series = (bh_cash + bh_shares * close).rename("equity_buy_hold")

    # ---- 指標計算 ----
    def max_drawdown(series: pd.Series):
        roll_max = series.cummax()
        dd = series / roll_max - 1.0
        return dd.min()

    summary = {
        "strategy_final": float(equity_strategy.iloc[-1]),
        "buyhold_final": float(bh_equity_series.iloc[-1]),
        "strategy_return": float(equity_strategy.iloc[-1] / initial_cash - 1),
        "buyhold_return": float(bh_equity_series.iloc[-1] / initial_cash - 1),
        "strategy_maxDD": float(max_drawdown(equity_strategy)),
        "buyhold_maxDD": float(max_drawdown(bh_equity_series)),
        "n_trades": len(trades),
        "win_rate": (np.mean([t["ret"] > 0 for t in trades]) if trades else np.nan)
    }

    out = pd.concat([equity_strategy, bh_equity_series], axis=1)
    trades_df = pd.DataFrame(trades)
    return out, summary, trades_df
