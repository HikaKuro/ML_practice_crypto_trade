# BTC Strategy (predict2)

## What this does
- BTC-USD 日足データを取得し、特徴量を作成
- 時系列CVでモデル学習（回帰 / 分類切替可）
- ロール分位しきい値 & トレンド/リスク/タイムストップのルールでバックテスト
- OOS(2022〜)評価と全期間評価、vol-matched比較、今日の判断を出力

## Quickstart
```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m predict2.main

## Project layout
predict2/data_fetch.py … yfinance/ccxtで価格取得
predict2/features.py … 全特徴量は t-1 にシフト（リーク防止）
predict2/modeling.py … 回帰（RF）／分類（予定）
predict2/backtest.py … 分位ルール、トレンド、リスク平準化、タイムストップ
predict2/tuning.py … enter/exit/vol のグリッド探索
predict2/strategy.py … 今日の意思決定

## Repro notes
OOS split: 2022-01-01
取引は 翌日寄り約定, 手数料 fee_bps 反映済み
ランダム性は random_state で固定