# predict2/modeling.py
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import r2_score
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

# predict2/modeling.py に追加
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

def walk_forward_predict(df_feat: pd.DataFrame,
                         min_train: int = 252,
                         model_factory=None,
                         random_state: int = 42):
    """
    毎時点 i で [0..i-1] までで学習→ i を予測（厳密OOS）
    min_train: 最初に学習を開始する最小サンプル数（日足なら約1年）
    """
    X = df_feat.drop(columns=["y_next"])
    y = df_feat["y_next"]

    if model_factory is None:
        def model_factory():
            return RandomForestRegressor(
                n_estimators=400, min_samples_leaf=3, random_state=random_state, n_jobs=-1
            )

    y_hat = pd.Series(index=X.index, dtype="float64")
    for i in range(min_train, len(X)):
        m = model_factory()
        m.fit(X.iloc[:i], y.iloc[:i])
        y_hat.iloc[i] = m.predict(X.iloc[i:i+1])[0]

    # 最後に全期間でフィットした最終モデル（今日の判断用）
    final_model = model_factory().fit(X, y)

    valid = y_hat.dropna().index
    r2 = np.nan
    if len(valid) > 10:
        from sklearn.metrics import r2_score
        r2 = r2_score(y.loc[valid], y_hat.loc[valid])

    return y_hat, final_model, float(r2)

def fit_predict(df_feat: pd.DataFrame, n_splits: int = 5, random_state: int = 42):
    X = df_feat.drop(columns=["y_next"])
    y = df_feat["y_next"]
    dates = X.index

    # サンプル不足ガード
    n_samples = len(X)
    n_splits = min(n_splits, max(2, min(5, n_samples - 1)))

    tscv = TimeSeriesSplit(n_splits=n_splits)
    y_hat = pd.Series(index=dates, dtype="float64")

    for tr, te in tscv.split(X):
        model = RandomForestRegressor(
            n_estimators=400, min_samples_leaf=3, random_state=random_state, n_jobs=-1
        )
        model.fit(X.iloc[tr], y.iloc[tr])
        y_hat.iloc[te] = model.predict(X.iloc[te])

    full_model = RandomForestRegressor(
        n_estimators=400, min_samples_leaf=3, random_state=random_state, n_jobs=-1
    ).fit(X, y)

    # ← ここを“共通インデックスのみ”で評価
    valid_idx = y_hat.dropna().index
    r2 = r2_score(y.loc[valid_idx], y_hat.loc[valid_idx])

    return y_hat, full_model, r2
