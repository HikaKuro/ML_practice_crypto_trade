# predict2/tuning.py
from __future__ import annotations
import itertools, numpy as np
from typing import Iterable, Tuple, Dict
import pandas as pd
from .backtest import backtest_by_signal, perf_metrics

def grid_search_thresholds(raw: pd.DataFrame, feat: pd.DataFrame, yhat: pd.Series,
                           enter_qs: Iterable[float] = (0.6, 0.7, 0.8),
                           exit_qs:  Iterable[float] = (0.3, 0.4, 0.5),
                           vol_qs:   Iterable[float] = (0.7, 0.8, 0.9),
                           fee_bps: float = 10.0,
                           roll_q_days: int = 252) -> Tuple[Dict, Dict]:
    best_cfg, best_met = None, {"Sharpe": -np.inf}
    for e, x, vq in itertools.product(enter_qs, exit_qs, vol_qs):
        feat_tmp = feat.copy()
        feat_tmp["__vol_cut_q__"] = vq  # ← backtest側で読む
        eq, bh, _ = backtest_by_signal(raw, feat_tmp, yhat, fee_bps=fee_bps,
                                       enter_q=e, exit_q=x, roll_q_days=roll_q_days)
        met = perf_metrics(eq)
        if np.isfinite(met["Sharpe"]) and met["Sharpe"] > best_met["Sharpe"]:
            best_cfg, best_met = {"enter_q": e, "exit_q": x, "vol_q": vq}, met
    return best_cfg, best_met
