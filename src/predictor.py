"""Next-day (t+1) model with walk-forward validation. Price/volume features only: sentiment history
(10 days) is far too short to train on and is applied afterwards as an overlay in main.make_signal."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _rsi(c, n=14):
    d = c.diff()
    up, dn = d.clip(lower=0).rolling(n).mean(), (-d.clip(upper=0)).rolling(n).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def build_features(df):
    c, r = df.Close, df.Close.pct_change()
    X = pd.DataFrame({
        "r1": r, "r2": c.pct_change(2), "r5": c.pct_change(5), "r10": c.pct_change(10),
        "vol10": r.rolling(10).std(), "ma_ratio": c.rolling(5).mean() / c.rolling(20).mean() - 1,
        "rsi": _rsi(c), "vchg": np.log(df.Volume.replace(0, np.nan)).diff().clip(-3, 3)})
    return X.replace([np.inf, -np.inf], np.nan), r.shift(-1)


def predict_next(df: pd.DataFrame, n_splits: int = 5) -> dict:
    X, y = build_features(df)
    last_x = X.iloc[[-1]].fillna(0)
    data = X.join(y.rename("y")).dropna()
    if len(data) < 250:
        return {"error": f"only {len(data)} usable rows"}
    Xv, yv = data.drop(columns="y").values, data.y.values
    reg = lambda: make_pipeline(StandardScaler(), Ridge(alpha=10))
    clf = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=500))

    prob, pret, act = [], [], []
    for tr, te in TimeSeriesSplit(n_splits=n_splits, gap=1).split(Xv):   # never shuffled
        if len(set(yv[tr] > 0)) < 2:
            continue                                                       # degenerate fold
        pret += reg().fit(Xv[tr], yv[tr]).predict(Xv[te]).tolist()
        prob += clf().fit(Xv[tr], yv[tr] > 0).predict_proba(Xv[te])[:, 1].tolist()
        act += yv[te].tolist()
    prob, pret, act = map(np.array, (prob, pret, act))

    strat = np.where(prob > 0.5, 1, -1) * act
    base_up = float((act > 0).mean())
    acc = float(((prob > 0.5) == (act > 0)).mean())
    metrics = {
        "oos_days": int(len(act)),
        "dir_acc": round(acc, 4),
        "baseline_acc": round(max(base_up, 1 - base_up), 4),   # always-guess-majority-class
        "rmse": round(float(np.sqrt(np.mean((pret - act) ** 2))), 5),
        "rmse_naive_zero": round(float(np.sqrt(np.mean(act ** 2))), 5),
        "mae": round(float(np.mean(np.abs(pret - act))), 5),
        "sharpe_oos": round(float(strat.mean() / strat.std() * np.sqrt(252)), 2) if strat.std() > 0 else 0.0,
    }
    metrics["reliable"] = bool(acc > metrics["baseline_acc"] and metrics["rmse"] < metrics["rmse_naive_zero"])

    pu = float(clf().fit(Xv, yv > 0).predict_proba(last_x.values)[0, 1])
    pr = float(reg().fit(Xv, yv).predict(last_x.values)[0])
    close = float(df.Close.iloc[-1])
    return {"prob_up": round(pu, 3), "pred_return": round(pr, 5),
            "pred_price": round(close * (1 + pr), 2), "metrics": metrics}
