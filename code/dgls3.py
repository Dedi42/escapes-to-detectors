"""DGLS v3 = frozen DGLS (attempt 2) with one correction found on production data: the normal-process model
(mechanism 1) is cross-fitted, so that the residuals of every training lot come from a model that did not see that lot.
Without this, normal training lots look more normal than new lots, thresholds set on training lots are too high on small
data, and escapes follow. Reports lot COUNTS for three detectors at the catch-all threshold (lowest out-of-fold score of
an abnormal training lot) and with a safety margin (+5 points of normal training lots held):
  M1  mechanism 1 alone: lot hypothesis tests on residuals, conformal p-value (no labels)
  M2  mechanism 2 alone: lot-summary forest (the paper's reference)
  DG  both mechanisms: learned gate on lot summaries + residuals + test statistics, OR the M1 p-value net
and the overkill-aware choice (OAS: on training lots only, pick whichever of M2 and DG holds fewer normal lots)."""
import json, os, pickle, sys, warnings
warnings.filterwarnings("ignore"); sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
_argv = list(sys.argv); sys.argv = [sys.argv[0]]
import dgls_apply as A
sys.argv = _argv
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
dg, J = A.dg, A.J
NPM = A.npm_residuals_missing_ok
def crossfit_residuals(d, tr, seed, k=5):
    """Residuals for every lot: train lots from a model fitted without their fold, other lots from the full model."""
    yb = d.ybin; nfit = tr[yb[tr] == 0]
    Z = NPM(d, nfit, seed)
    li = d.W["li"].values
    folds = np.random.default_rng(seed).permutation(len(tr)) % k
    for f in range(k):
        out_l = tr[folds == f]
        Zf = NPM(d, np.setdiff1d(nfit, out_l), seed + f)
        rows = np.isin(li, out_l); Z[rows] = Zf[rows]
    return Z


