# predict2/strategy.py
from __future__ import annotations
from typing import Tuple
import numpy as np
import pandas as pd

def decide_today(model, last_features, enter_thr: float) -> Tuple[str, float]:
    """
    last_features: Series でも DataFrame でも OK（必ず 1xN DataFrame に整形）
    - 学習時の列順（model.feature_names_in_）に合わせて並べ替え
    - 足りない列があれば 0.0 で埋める（基本は起こらない想定）
    """
    # 1) 1xN の DataFrame に統一
    if isinstance(last_features, pd.Series):
        X = last_features.to_frame().T
    elif isinstance(last_features, pd.DataFrame):
        X = last_features.iloc[[-1]]   # 1行だけ
    else:
        X = pd.DataFrame([np.asarray(last_features).ravel()])

    # 2) 列名を学習時に合わせる（Warning 回避＆安全性向上）
    if hasattr(model, "feature_names_in_"):
        cols = list(model.feature_names_in_)
        # 足りない列は 0.0 で追加
        for c in cols:
            if c not in X.columns:
                X[c] = 0.0
        # 余分な列は捨て、順序を学習時に揃える
        X = X[cols]

    # 3) 予測
    y_pred = float(model.predict(X)[0])
    action = "BUY" if y_pred >= enter_thr else "WAIT"
    return action, y_pred
