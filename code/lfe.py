"""Lot Factor Evidence model (LFE): look at a lot from every side, give every factor a value, weigh them.

Every factor f of lot i gets an evidence value e_f(i) in ONE unit, so factors can be compared and added:
  structural factors (inside the lot, from normal-process residuals; cross-fitted for training lots):
    e = -log10 p, p = conformal p-value of the factor statistic among NORMAL calibration lots
      pola: wafer jarang | chamber | tren slot | wafer awal | pola peta     (the M1 lot tests)
      sensor (per sensor group): largest per-sensor structure deviation, Bonferroni over sensors
      chamber terburuk: largest chamber-mean deviation in the lot
      wafer terburuk : largest single-wafer deviation in the lot
  context factors (the lot's place in the line), signed: e = log10(lift) of the smoothed abnormal rate of the lot's
      value among training lots (leave-one-out for training lots); negative = this value is usually normal
      tool | product | recipe | batch | week | PM age | route step k
Weighing: logit P(abnormal) = b + sum_f w_f e_f, w_f >= 0, fitted on training lots (L2, bounded L-BFGS).
Contribution c_f = w_f e_f says how much factor f pushes the lot towards abnormal (or, for context, normal).
Variants: LFE-struct (structural factors only: no context, so no time or tool shortcut) and LFE-all.
Reported: AUROC, FAR at recall 100% (oracle), and the same for M2 (forest) and for LFE OR M2 on identical splits."""
import json, os, sys, warnings
warnings.filterwarnings("ignore"); sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
import numpy as np, pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
import diagnose as DG
import dgls3 as D3
J, dg = DG.J, DG.dg
GROUP = {"A:wafer jarang": "pola: wafer jarang", "A:chamber": "pola: chamber", "A:tren slot": "pola: tren slot",
         "A:wafer awal": "pola: wafer awal", "A:pola peta": "pola: peta wafer"}
def ev(ref, x):
    """evidence that x is larger than in normal lots: robust z on log scale, floored at 0 (does not saturate)."""
    lr, lx = np.log1p(np.maximum(ref, 0)), np.log1p(np.maximum(x, 0))
    med = np.median(lr); mad = np.median(np.abs(lr - med)) * 1.4826
    return np.maximum((lx - med) / (mad if mad > 1e-9 else lr.std() + 1e-6), 0)


def ctx_oof(v, y, tr, prior=20, k=5, seed=0):
    """K-fold target memory: training lots get the lift learned on the other folds; other lots on all training lots."""
    L = len(y); out = np.zeros(L)
    def lift(fi, idx):
        g = pd.DataFrame({"v": v[fi], "y": y[fi]}).groupby("v")["y"].agg(["sum", "size"])
        s_ = pd.Series(v[idx]).map(g["sum"]).fillna(0).values; n_ = pd.Series(v[idx]).map(g["size"]).fillna(0).values
        b = max(y[fi].mean(), 1e-6); return np.log10(((s_ + prior * b) / (n_ + prior)) / b)
    rest = np.setdiff1d(np.arange(L), tr); out[rest] = lift(tr, rest)
    f = np.random.default_rng(seed).permutation(len(tr)) % k
    for j in range(k):
        out[tr[f == j]] = lift(tr[f != j], tr[f == j])
    return out


def factors(d, tr, cal, seed):
    Z = D3.crossfit_residuals(d, tr, seed)
    D = DG.Diagnoser(d, tr, cal, seed, Z=Z); caln = D.caln; L = len(d.ybin)
    E, names = [], []
    # pola (M1 tests), grouped
    tp = {}
    for j, t in enumerate(D.tests):
        g = GROUP[DG.TEST_ID.get(t, t)]; tp[g] = np.maximum(tp.get(g, 0), ev(D.Sr[caln, j], D.Sr[:, j]))
    for g, v in tp.items():
        E.append(v); names.append(g)
    # sensor groups
    S = np.abs(D.PZ).max(1)                                                     # lots x sensors
    es = np.column_stack([ev(S[caln, f], S[:, f]) for f in range(S.shape[1])])
    D.es = es
    groups = {g: [d.feats.index(c) for c in cols if c in d.feats] for g, cols in d.groups.items()} if len(d.groups) > 1 else {"semua": list(range(S.shape[1]))}
    for g, idx in groups.items():
        if idx:
            E.append(es[:, idx].max(1)); names.append(f"sensor: {g}")
    # worst chamber and worst wafer
    zz = pd.DataFrame(Z.astype(np.float64)); zz["li"] = D.li; zz["ch"] = D.ch
    g = zz.groupby(["li", "ch"]); m = g.mean(); n = g.size()
    chs = pd.Series(dg.topk_sq(m.values * np.sqrt(n.values)[:, None], 5), index=m.index).groupby(level=0).max().reindex(range(L)).fillna(0).values
    E.append(ev(chs[caln], chs)); names.append("chamber terburuk")
    rms = np.sqrt((Z.astype(np.float64) ** 2).mean(1))
    wv = pd.Series(rms).groupby(D.li).max().reindex(range(L)).fillna(0).values
    E.append(ev(wv[caln], wv)); names.append("wafer terburuk (sensor)")
    if d.mapfeat is not None:
        W = d.W; ref = np.isin(D.li, D.nfit); mf = d.mapfeat[W["map_i"].values].astype(np.float64)
        ms = dg.topk_sq(np.clip(DG.robust_z(mf[ref], mf), -20, 20), 3)
        mv = pd.Series(ms).groupby(D.li).max().reindex(range(L)).fillna(0).values
        E.append(ev(mv[caln], mv)); names.append("wafer terburuk (peta)")
    nstruct = len(names)
    # context memory, out-of-fold for training lots (leave-one-out leaks the lot's own label in reverse)
    yb = d.ybin
    for c, v in D.vals.items():
        E.append(ctx_oof(np.asarray(v), yb, tr, D.prior, seed=seed)); names.append(f"konteks: {c}")
    return np.column_stack(E), names, nstruct, D


def fit_weights(E, y, lam=1.0):
    n, F = E.shape; wpos = y.mean()
    sw = np.where(y == 1, 0.5 / wpos, 0.5 / (1 - wpos))
    def f(th):
        b, w = th[0], th[1:]; z = b + E @ w; p = 1 / (1 + np.exp(-z))
        loss = (sw * (np.logaddexp(0, z) - y * z)).sum() / n + lam * (w ** 2).sum() / n
        g = sw * (p - y) / n
        return loss, np.r_[g.sum(), E.T @ g + 2 * lam * w / n]
    r = minimize(f, np.zeros(F + 1), jac=True, method="L-BFGS-B", bounds=[(None, None)] + [(0, None)] * F)
    return r.x[0], r.x[1:]


def far_all(y, s):
    return float((s[y == 0] >= s[y == 1].min()).mean())


def far_or(y, a, b):
    ab = np.where(y == 1)[0]; nm = y == 0; best = far_all(y, b)
    for ta in np.unique(a[ab]):
        rest = ab[a[ab] < ta]; tb = b[rest].min() if len(rest) else np.inf
        best = min(best, float(((a[nm] >= ta) | (b[nm] >= tb)).mean()))
    return best


