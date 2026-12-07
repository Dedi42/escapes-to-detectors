"""Lot factor card: for every held lot, say FROM WHICH SIDE the lot is abnormal. Lot level, many factors:
  A. pattern inside the lot  - M1 lot tests on normal-process residuals (conformal p per test):
       sparse (few wafers), chamber, trend (along slot order), early (first wafers), map (spatial pattern on wafers)
  B. sensors                 - per-feature structure statistics, robust z against normal training lots; the block with
                               the largest |z| says how the sensor deviates (chamber mean, single wafers, trend, early)
  C. chamber                 - chamber whose wafers deviate most (sqrt(n) x mean residual, top-k squares over sensors)
  D. wafers / slots          - wafers with the largest residual (or map deviation) = where to measure in stage 2
  E. lot context             - tool, route step, material batch, product, recipe, PM age, time: smoothed abnormal-rate
                               lift of the lot's value among TRAINING lots (association, not proof of cause)
  F. ML reason (M2)          - forest importance x robust deviation of the lot-summary feature
validate(): LotBench, where the injected fault (pattern, chamber, affected wafers, route step, batch) is known."""
import json, os, sys, warnings
warnings.filterwarnings("ignore"); sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
_argv = list(sys.argv); sys.argv = [sys.argv[0]]
import dgls_apply as A
sys.argv = _argv
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
dg, J = A.dg, A.J
TEST_ID = {"sparse": "A:wafer jarang", "sparse2": "A:wafer jarang", "chamber": "A:chamber", "trend": "A:tren slot",
           "early": "A:wafer awal", "map_max": "A:pola peta", "map_mean": "A:pola peta"}
BLOCKS = ["chamber naik", "chamber turun", "wafer tinggi", "wafer rendah", "tren slot", "wafer awal"]
def robust_z(ref, X):
    med = np.median(ref, 0); mad = np.median(np.abs(ref - med), 0) * 1.4826
    return (X - med) / np.where(mad > 1e-9, mad, ref.std(0) + 1e-6)


class Diagnoser:
    def __init__(self, d, tr, cal, seed=0, Z=None):
        self.d = d; yb = d.ybin; self.nfit = nfit = tr[yb[tr] == 0]; self.caln = caln = cal[yb[cal] == 0]; self.tr = tr
        self.Z = Z = A.npm_residuals_missing_ok(d, nfit, seed) if Z is None else Z
        self.tests, Sr, PF = dg.stats_matrix(d, Z, nfit); self.Sr = Sr
        self.P = np.column_stack([dg.conformal_p(Sr[caln, j], Sr[:, j]) for j in range(Sr.shape[1])])
        self.pM1 = np.minimum(self.P.min(1) * Sr.shape[1], 1.0)
        # strength of each test that does not saturate like the conformal p (robust z on log scale vs normal cal lots)
        lg = np.log1p(np.maximum(Sr, 0)); self.TZ = robust_z(lg[caln], lg)
        F = len(d.feats); self.F = F
        self.PZ = robust_z(PF[nfit], PF).reshape(len(yb), 6, F)                 # lots x block x sensor
        W = d.W; self.li = W["li"].values; self.slot = W["slot"].values; self.ch = W["chamber"].astype(str).values
        ref = np.isin(self.li, nfit)
        rms = np.sqrt((Z.astype(np.float64) ** 2).mean(1))
        wsc = np.searchsorted(np.sort(rms[ref]), rms) / ref.sum()
        if d.mapfeat is not None:                                               # map deviation per wafer
            mf = d.mapfeat[W["map_i"].values].astype(np.float64); mz = np.clip(robust_z(mf[ref], mf), -20, 20)
            ms = dg.topk_sq(mz, 3); wsc = np.maximum(wsc, np.searchsorted(np.sort(ms[ref]), ms) / ref.sum())
        self.wscore = wsc
        # E. context lift from training labels
        lots = d.lots; base = yb[tr].mean(); self.ctx = {}
        cols = [c for c in ["tool", "product", "recipe", "batch", "week"] if c in lots]
        vals = {c: lots[c].astype(str).values for c in cols}
        pm = pd.Series(W["pm"].values.astype(float)).groupby(self.li).min().reindex(range(len(yb))).fillna(0).values
        q = np.quantile(pm[tr], [.1, .25, .5, .75, .9]); vals["umur PM"] = np.array([f"bin{int(np.searchsorted(q, v))}" for v in pm])
        if "time" in lots and lots["time"].notna().all():
            t = pd.to_datetime(lots["time"]); vals["waktu (minggu)"] = t.dt.isocalendar().week.astype(str).values
        if d.route is not None:
            R = d.route["rt_id"]
            for k in range(R.shape[1]):
                vals[f"route step {k}"] = np.array([f"var{v % 3}" for v in R[:, k]])
        prior = 20; self.vals = vals; self.base = base; self.prior = prior
        for c, v in vals.items():
            s = pd.DataFrame({"v": v[tr], "y": yb[tr]}).groupby("v")["y"].agg(["sum", "size"])
            rate = (s["sum"] + prior * base) / (s["size"] + prior)
            self.ctx[c] = (v, (rate / base).to_dict(), s["size"].to_dict())
        # F. ML reason
        Zc = J.crn(d, nfit); self.LS, nm = J.lot_summary(d, Zc, with_ctx=False)
        fn = list(d.feats)
        self.LSname = [f"{fn[int(n.split('_')[1])]} ({n.split('_')[0]})" if n.split("_")[0] in ("mean", "std", "min", "max") and n.split("_")[-1].isdigit() else n for n in nm]
        rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=3, max_features="sqrt", class_weight="balanced_subsample",
                                    n_jobs=-1, random_state=seed).fit(self.LS[tr], yb[tr])
        self.imp = rf.feature_importances_; self.LSz = robust_z(self.LS[nfit], self.LS)

    def card(self, i, k=3):
        d = self.d; c = {"lot": i, "p_M1": float(self.pM1[i])}
        j = int(np.argmax(self.TZ[i])); c["pola"] = TEST_ID.get(self.tests[j], self.tests[j]); c["p_pola"] = float(self.P[i, j])
        c["p_semua_uji"] = {TEST_ID.get(t, t): float(p) for t, p in zip(self.tests, self.P[i])}
        pz = np.abs(self.PZ[i]); fs = pz.max(0); top = np.argsort(-fs)[:k]
        c["sensor"] = [(d.feats[f], BLOCKS[int(pz[:, f].argmax())], round(float(fs[f]), 1)) for f in top]
        m = self.li == i; Zi = self.Z[m].astype(np.float64); chi = self.ch[m]
        best = None
        for ch in np.unique(chi):
            mm = chi == ch; s = float(dg.topk_sq(Zi[mm].mean(0) * np.sqrt(mm.sum()), 5))
            best = max(best or (-1, ""), (s, ch))
        c["chamber"] = best[1]; c["chamber_skor"] = round(best[0], 1)
        ws = self.wscore[m]; o = np.argsort(-ws)[:k]; c["wafer_slot"] = [int(self.slot[m][t]) for t in o]
        lifts = sorted(((lf.get(v[i], 1.0), name, v[i], n.get(v[i], 0)) for name, (v, lf, n) in self.ctx.items()), reverse=True)
        c["konteks"] = [(name, val, round(l, 2), int(nn)) for l, name, val, nn in lifts[:k]]
        contrib = self.imp * np.abs(self.LSz[i]); t3 = np.argsort(-contrib)[:k]
        c["alasan_ML"] = [(self.LSname[t], round(float(self.LSz[i, t]), 1)) for t in t3]
        return c


