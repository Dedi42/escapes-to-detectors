"""Lot-level benchmark: literature methods vs the new lot-factor graph (LFG), identical folds, every data set.

Literature baselines (re-implemented at lot level, same inputs where the method allows):
  CA     commonality analysis: for every factor value the lot passed (tool, chamber, recipe, route step, batch, ...),
         hypergeometric p of the abnormal count among training lots with that value; lot score = max -log10 p
  KSA    key-variable search style (Cheng, Hsieh et al.): L1 logistic regression over one-hot devices/route +
         sensor lot summaries, and a regression tree; score = mean rank (the two agree = higher reliance)
  BN     naive Bayesian network over discretised sensor summaries and the lot's factor values
  M2     lot-summary random forest (the paper's reference)      DG  frozen DGLS learned gate (cross-fitted)
New model LFG (lot-factor graph):
  every lot is linked to factor nodes: inside-lot evidence (M1 tests, sensors, worst chamber, worst wafer: robust z vs
  normal lots), every factor value it touched (context, chambers passed) and PAIRS of factor values (paths, e.g.
  tool x recipe); each node keeps a Beta memory of past abnormal lots (leave-one-out for training lots) whose
  log-lift is the message to the lot. Two mechanisms read the same graph:
    LFG-math  nonnegative weighted sum of evidence (interpretable; weights = how much each factor counts)
    LFG-ML    gradient boosting over the same evidence (interactions)
  LFG = rank mean of the two; LFG OR M2 also reported for the zero-escape screen."""
import itertools, json, os, pickle, sys, warnings
warnings.filterwarnings("ignore"); sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
import numpy as np, pandas as pd
from scipy.stats import hypergeom, rankdata
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedKFold as SKF
from sklearn.naive_bayes import CategoricalNB
from sklearn.tree import DecisionTreeClassifier
import lfe
J, dg = lfe.J, lfe.dg
def _lift_from(li, code, nu, y, fit_mask_lot, prior):
    """lift and -log10 hypergeometric p per (lot,value) row, counts from lots where fit_mask_lot is True."""
    t = fit_mask_lot[li]
    n = np.bincount(code[t], minlength=nu).astype(float)[code]
    s = np.bincount(code[t], weights=y[li][t], minlength=nu)[code]
    N = fit_mask_lot.sum(); K = y[fit_mask_lot].sum(); base = max(K / N, 1e-6)
    lift = np.log10(((s + prior * base) / (n + prior)) / base)
    p = np.where(n > 0, hypergeom.sf(s - 1, N, K, n), 1.0)
    return lift, -np.log10(np.maximum(p, 1e-300))


def memory_lift(keys_per_lot, y, tr, prior=20, k=5, seed=0):
    """Beta memory per factor value; training lots read the memory built on the OTHER folds of the training set
    (out-of-fold, no own-label leakage), other lots the memory of all training lots. Returns max log10 lift and the
    commonality score (max -log10 hypergeometric p) per lot."""
    L = len(y)
    li = np.concatenate([[i] * len(set(kk)) for i, kk in enumerate(keys_per_lot)]).astype(int)
    kv = np.concatenate([sorted(set(kk)) for kk in keys_per_lot])
    code, uniq = pd.factorize(kv); nu = len(uniq)
    lift = np.zeros(len(li)); lp = np.zeros(len(li))
    intr = np.zeros(L, bool); intr[tr] = True
    rows = ~intr[li]; a, b = _lift_from(li, code, nu, y, intr, prior); lift[rows] = a[rows]; lp[rows] = b[rows]
    fold = np.full(L, -1); fold[tr] = np.random.default_rng(seed).permutation(len(tr)) % k
    for f in range(k):
        m = intr & (fold != f); rows = fold[li] == f
        a, b = _lift_from(li, code, nu, y, m, prior); lift[rows] = a[rows]; lp[rows] = b[rows]
    return (pd.Series(lift).groupby(li).max().reindex(range(L)).fillna(0).values,
            pd.Series(lp).groupby(li).max().reindex(range(L)).fillna(0).values)


