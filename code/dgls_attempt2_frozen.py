"""Dual-Gate Lot Screen (DGLS). See PROTOCOL_OK2.md.

Gate B (mathematical, label-free): lot-level hypothesis tests derived from how a fault shows inside a lot, each turned
into a conformal p-value against normal calibration lots:
  B-sparse   a few wafers deviate     : max over wafers of the sum of the k largest squared z (FDC)
  B-chamber  one chamber deviates     : max over chambers of sqrt(n_c) * mean z, sum of k largest squares
  B-trend    drift with slot order    : per-feature OLS slope t-statistics, sum of k largest squares
  B-early    first wafers deviate     : contrast first 3 wafers vs rest, sum of k largest squares
  B-map      wafer-map evidence       : max and mean over wafers of the k largest squared robust z of map features
  p_B = min_j p_j * J (Bonferroni over the J tests), conformal against normal cal lots.
Gate A (learned): gradient boosting on the lot summary (as the paper's forest) plus all Gate-B statistics.
Decision: hold if score_A >= tau_A OR p_B <= tau_B; (tau_A, tau_B) chosen jointly on out-of-fold train scores of
abnormal lots (recall target) and normal cal lots (minimum false-alarm rate).

    python dgls.py --seeds 0 1 2          (development)
    python dgls.py --seeds 30 31 32 33 34 --final
"""
import argparse, hashlib, json, os, sys, time, warnings
warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
import lotbench as J
J.log = lambda *a: None
FINAL = dict(gb_blend=True, perfeat=True, npm=True, k=5, early=3, target=0.95, budgets_B=(0.0, 0.005, 0.01, 0.02, 0.03, 0.05),
             gbdt=dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0), folds=5)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
def topk_sq(v, k):
    return -np.sort(-(v ** 2), axis=-1)[..., :k].sum(-1)


def gate_b_stats(d, Z):
    A = J.lot_arrays(d, Z, np.zeros_like(Z))
    x, M, cl = A["x"].astype(np.float64), A["m"], A["cl"]
    L, S, F = x.shape; k = FINAL["k"]
    n = M.sum(1)
    w = np.where(M, topk_sq(x, k), -np.inf)
    s_sparse = np.where(np.isfinite(w.max(1)), w.max(1), 0)
    s_sparse2 = np.where(M, topk_sq(x, k), 0); s_sparse2 = -np.sort(-s_sparse2, 1)[:, :2].mean(1)
    s_ch = np.zeros(L)
    for c in range(int(cl.max()) + 1):
        mc = M & (cl == c); nc = mc.sum(1)
        mean = (x * mc[..., None]).sum(1) / np.maximum(nc, 1)[:, None]
        s_ch = np.maximum(s_ch, np.where(nc > 0, topk_sq(mean * np.sqrt(np.maximum(nc, 1))[:, None], k), 0))
    order = np.where(M, np.cumsum(M, 1) - 1, 0).astype(float)
    om = (order * M).sum(1) / np.maximum(n, 1)
    oc = np.where(M, order - om[:, None], 0)
    sxx = (oc ** 2).sum(1)
    xm = (x * M[..., None]).sum(1) / np.maximum(n, 1)[:, None]
    xc = np.where(M[..., None], x - xm[:, None, :], 0)
    slope = (oc[..., None] * xc).sum(1) / np.maximum(sxx, 1e-9)[:, None]
    resid = xc - slope[:, None, :] * oc[..., None]
    se = np.sqrt((np.where(M[..., None], resid, 0) ** 2).sum(1) / np.maximum(n - 2, 1)[:, None] / np.maximum(sxx, 1e-9)[:, None])
    s_trend = topk_sq(np.where(se > 0, slope / np.maximum(se, 1e-9), 0), k)
    e = FINAL["early"]; early = M & (order < e); rest = M & (order >= e)
    me = (x * early[..., None]).sum(1) / np.maximum(early.sum(1), 1)[:, None]
    mr = (x * rest[..., None]).sum(1) / np.maximum(rest.sum(1), 1)[:, None]
    s_early = topk_sq((me - mr) * np.sqrt(e), k)
    S = {"sparse": s_sparse, "sparse2": s_sparse2, "chamber": s_ch, "trend": s_trend, "early": s_early}
    if FINAL.get("perfeat", False):
        # per-feature structure statistics (attempt 2): where in the lot and in which feature the deviation sits
        chmax = np.zeros((L, F)); chmin = np.zeros((L, F))
        for c in range(int(cl.max()) + 1):
            mc = M & (cl == c); nc = mc.sum(1)
            mean = (x * mc[..., None]).sum(1) / np.maximum(nc, 1)[:, None] * np.sqrt(np.maximum(nc, 1))[:, None]
            chmax = np.where(nc[:, None] > 0, np.maximum(chmax, mean), chmax); chmin = np.where(nc[:, None] > 0, np.minimum(chmin, mean), chmin)
        xs = np.where(M[..., None], x, -np.inf); top2 = -np.sort(-xs, 1)[:, :2]; top2 = np.where(np.isfinite(top2), top2, 0).mean(1)
        xs2 = np.where(M[..., None], x, np.inf); bot2 = np.sort(xs2, 1)[:, :2]; bot2 = np.where(np.isfinite(bot2), bot2, 0).mean(1)
        tstat = np.where(se > 0, slope / np.maximum(se, 1e-9), 0)
        S["pf_matrix"] = np.hstack([chmax, chmin, top2, bot2, tstat, (me - mr) * np.sqrt(e)])
    if "mf" in A:
        mf = A["mf"].astype(np.float64)
        S["map_raw"] = mf
    return S, M


def map_stats(S, M, ref_lots, k):
    """Robust z of map features against wafers of normal reference lots, then lot max / mean of top-k squares."""
    mf = S.pop("map_raw")
    ref = mf[ref_lots][M[ref_lots]]
    med = np.median(ref, 0); mad = np.median(np.abs(ref - med), 0) * 1.4826
    z = (mf - med) / np.where(mad > 1e-9, mad, ref.std(0) + 1e-6)
    w = np.where(M, topk_sq(np.clip(z, -20, 20), 3), np.nan)
    S["map_max"] = np.nan_to_num(np.nanmax(w, 1)); S["map_mean"] = np.nan_to_num(np.nanmean(w, 1))
    return S


def conformal_p(ref, x):
    r = np.sort(ref); return (1 + len(r) - np.searchsorted(r, x, side="left")) / (len(r) + 1)


from sklearn.ensemble import HistGradientBoostingRegressor
def npm_residuals(d, normal_lots, seed):
    """For each FDC feature: x = f(tool, chamber, PM age, lot time, slot) + residual, f fitted on wafers of normal
    training lots only. Residuals are scaled by their robust spread per tool|chamber on the same wafers."""
    W = d.W; feats = d.feats
    if not feats or "pm" not in W:
        return None
    tcode = pd.factorize(W["chamber"].astype(str).str.split("|").str[0])[0]
    ccode = pd.factorize(W["chamber"].astype(str))[0]
    t = pd.to_datetime(d.lots["time"]).values[W["li"].values] if "time" in d.lots else np.zeros(len(W))
    tday = (t - t.min()).astype("timedelta64[h]").astype(float) / 24.0 if np.issubdtype(np.asarray(t).dtype, np.datetime64) else np.zeros(len(W))
    pm = W["pm"].values.astype(float)
    C = np.column_stack([tcode, ccode, pm, np.log1p(np.maximum(pm, 0)), tday, W["slot"].values])
    ref = np.isin(W["li"].values, normal_lots)
    rng = np.random.default_rng(seed); ri = np.where(ref)[0]
    if len(ri) > 120000:
        ri = rng.choice(ri, 120000, replace=False)
    X = W[feats].values.astype(np.float64); R = np.zeros_like(X)
    for j in range(X.shape[1]):
        m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.1, max_leaf_nodes=31, categorical_features=[0, 1], random_state=seed)
        m.fit(C[ri], X[ri, j]); R[:, j] = X[:, j] - m.predict(C)
    key = ccode; Z = np.zeros_like(R)
    for k in np.unique(key):
        msk = key == k; mr = msk & ref
        base = R[mr] if mr.sum() >= 20 else R[ref]
        med = np.median(base, 0); mad = np.median(np.abs(base - med), 0) * 1.4826
        Z[msk] = (R[msk] - med) / np.where(mad > 1e-9, mad, base.std(0) + 1e-6)
    return np.clip(Z, -30, 30).astype(np.float32)


def stats_matrix(d, Z, nfit):
    S, M = gate_b_stats(d, Z)
    if "map_raw" in S:
        S = map_stats(S, M, nfit, FINAL["k"])
    pf = S.pop("pf_matrix", None)
    names = list(S)
    Sm = np.column_stack([S[k] for k in names])
    return names, Sm, pf


def stack_oof(cols_oof, cols_all, tr, yb):
    mu, sd = cols_oof[tr].mean(0), cols_oof[tr].std(0) + 1e-9
    lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000).fit((cols_oof[tr] - mu) / sd, yb[tr])
    # out-of-fold fused score on train for thresholds (second-level cross-fitting)
    oof = np.zeros(len(yb))
    for a, b in StratifiedKFold(FINAL["folds"], shuffle=True, random_state=7).split(tr, yb[tr]):
        l2 = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000).fit((cols_oof[tr[a]] - mu) / sd, yb[tr[a]])
        oof[tr[b]] = l2.decision_function((cols_oof[tr[b]] - mu) / sd)
    return lr.decision_function((cols_all - mu) / sd), oof


def fit_predict(d, tr, cal, te, seed):
    yb = d.ybin
    nfit = tr[yb[tr] == 0]; caln = cal[yb[cal] == 0]
    Zc = J.crn(d, nfit)
    Zr = npm_residuals(d, nfit, seed)
    names_c, Sc, _ = stats_matrix(d, Zc, nfit)            # classical statistics (comparator)
    names_r, Sr, PF = stats_matrix(d, Zr, nfit)           # gate B statistics on normal-process residuals
    P = np.column_stack([conformal_p(Sr[caln, j], Sr[:, j]) for j in range(Sr.shape[1])])
    pB = np.minimum(P.min(1) * Sr.shape[1], 1.0)
    LS, _ = J.lot_summary(d, Zc, with_ctx=True)
    LR, _ = J.lot_summary(d, Zr, with_ctx=False)
    def rf(X, idx, s):
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=3, max_features="sqrt", class_weight="balanced_subsample",
                                      n_jobs=-1, random_state=s).fit(X[idx], yb[idx])
    X3 = np.hstack([LS, LR, np.log1p(np.maximum(Sr, 0))] + ([np.clip(PF, -30, 30)] if PF is not None else []))
    oofF = np.zeros(len(yb)); oof3 = np.zeros(len(yb))
    for f, (a, b) in enumerate(StratifiedKFold(FINAL["folds"], shuffle=True, random_state=seed).split(tr, yb[tr])):
        oofF[tr[b]] = rf(LS, tr[a], seed + f).predict_proba(LS[tr[b]])[:, 1]
        oof3[tr[b]] = rf(X3, tr[a], seed + f).predict_proba(X3[tr[b]])[:, 1]
    sF = rf(LS, tr, seed).predict_proba(LS)[:, 1]; s3 = rf(X3, tr, seed).predict_proba(X3)[:, 1]
    if FINAL.get("gb_blend", False):
        # mechanism 2 as two learners (forest + gradient boosting) averaged on the rank scale of the out-of-fold train scores
        def gbm(idx, s_):
            return HistGradientBoostingClassifier(**FINAL["gbdt"], class_weight="balanced", random_state=s_).fit(X3[idx], yb[idx])
        oofG = np.zeros(len(yb))
        for f, (a, b) in enumerate(StratifiedKFold(FINAL["folds"], shuffle=True, random_state=seed).split(tr, yb[tr])):
            oofG[tr[b]] = gbm(tr[a], seed + f).predict_proba(X3[tr[b]])[:, 1]
        sG = gbm(tr, seed).predict_proba(X3)[:, 1]
        def to_rank(ref, v):
            r = np.sort(ref); return np.searchsorted(r, v, side="right") / len(r)
        ref3, refG = oof3[tr], oofG[tr]
        s3, oof3 = 0.5 * (to_rank(ref3, s3) + to_rank(refG, sG)), 0.5 * (to_rank(ref3, oof3) + to_rank(refG, oofG))
    lg = lambda v: np.log1p(np.maximum(v, 0))
    sStackC, oofStackC = stack_oof(np.column_stack([oofF, lg(Sc)]), np.column_stack([sF, lg(Sc)]), tr, yb)
    sV1, oofV1 = stack_oof(np.column_stack([oofF, lg(Sr)]), np.column_stack([sF, lg(Sr)]), tr, yb)
    return dict(pB=pB, sF=sF, oofF=oofF, sStackC=sStackC, oofStackC=oofStackC, sV1=sV1, oofV1=oofV1, sV3=s3, oofV3=oof3)


def joint_thresholds(oofA_ab, pB_ab, sA_caln, pB_caln, target):
    """Choose (tau_A, tau_B): union recall on out-of-fold abnormal train lots >= target, minimum FAR on normal cal lots."""
    best = None
    for bud in FINAL["budgets_B"]:
        tB = np.quantile(pB_caln, bud) if bud > 0 else -1.0
        caughtB = pB_ab <= tB
        need = int(np.ceil(target * len(oofA_ab))) - caughtB.sum()
        rest = np.sort(oofA_ab[~caughtB])[::-1]
        tA = rest[need - 1] if need > 0 else np.inf
        far = ((sA_caln >= tA) | (pB_caln <= tB)).mean()
        if best is None or far < best[0]:
            best = (far, tA, tB, bud)
    return best


def fpr_at(y, s, r):
    f, t, _ = roc_curve(y, s); return float(f[np.argmax(t >= r)])


