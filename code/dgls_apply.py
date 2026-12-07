"""Frozen DGLS normal-process model (dgls_attempt2_frozen.py) with missing values allowed."""
import json, os, pickle, sys, warnings
warnings.filterwarnings("ignore"); sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dgls_attempt2_frozen as dg
J = dg.J
_npm_frozen = dg.npm_residuals
def npm_residuals_missing_ok(d, normal_lots, seed):
    """Only change to the frozen model for production data: missing sensor values (absent in LotBench) are left out of
    the normal-process regression and count as no deviation (residual 0), the paper's rule for missing features."""
    X = d.W[d.feats].values.astype(np.float64)
    if not np.isnan(X).any():
        return _npm_frozen(d, normal_lots, seed)
    from sklearn.ensemble import HistGradientBoostingRegressor
    W = d.W
    ccode = pd.factorize(W["chamber"].astype(str))[0]
    tcode = pd.factorize(W["chamber"].astype(str).str.split("|").str[0])[0]
    t = pd.to_datetime(d.lots["time"]).values[W["li"].values]
    tday = (pd.Series(t) - pd.Series(t).min()).dt.total_seconds().values / 86400.0
    pm = W["pm"].values.astype(float)
    C = np.column_stack([tcode, ccode, pm, np.log1p(np.maximum(pm, 0)), tday, W["slot"].values])
    ref = np.isin(W["li"].values, normal_lots); Z = np.zeros_like(X)
    for j in range(X.shape[1]):
        ok = ref & ~np.isnan(X[:, j])
        if ok.sum() < 50:
            continue
        m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.1, max_leaf_nodes=31, categorical_features=[0, 1], random_state=seed)
        m.fit(C[ok], X[ok, j]); r = X[:, j] - m.predict(C)
        for k in np.unique(ccode):
            msk = ccode == k; mr = msk & ok
            base = r[mr] if mr.sum() >= 20 else r[ok]
            med = np.median(base); mad = np.median(np.abs(base - med)) * 1.4826
            Z[msk, j] = (r[msk] - med) / (mad if mad > 1e-9 else base.std() + 1e-6)
    return np.clip(np.nan_to_num(Z, nan=0.0), -30, 30).astype(np.float32)


dg.npm_residuals = npm_residuals_missing_ok
OUT = os.path.join(HERE, "out"); os.makedirs(OUT, exist_ok=True)
