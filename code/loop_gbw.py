"""Ablation (co-author request, written before any run): is the gain from the loop or from the units?
GB-W + LOOP: the GB-W baseline (baseline_ext.py, unchanged: HistGradientBoosting on the within-lot features, re-trained
every period on periods <= p-1) plus the proposed loop, taken unchanged from the frozen system:
  T5 registration: the register of the frozen build at period p (hypergeometric test + greedy cover + retirement,
                   stream4.lifecycle, labels <= p) acts as a hold rule in period p+1;
  joint limit:     GB-W limit and rule together hold FAR of the normal lots of period p (same bisection as stream4.build);
  V:               every held lot is inspected; a registered value that drove a hold is suspended (with the pairs that
                   contain it) when its held lots are significantly less than RMIN abnormal (binomial, p < 0.01, >= NMIN).
                   GB-W has no context unit, so V acts on registered values only (as in the frozen system, where a
                   registered value that fired is always a driver).
Variants per seed: GB-W (limit alone, = baseline_ext), GB-W+T5 (no V), GB-W+T5+V. Same seeds, periods 3-12, labels and
FAR as the protocol. Output: out/loop_gbw_seed{S}.json."""
import os, sys, json, itertools, pickle, glob
import numpy as np, pandas as pd
from scipy.stats import binom
from sklearn.ensemble import HistGradientBoostingClassifier
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import stream4 as S4
import stream4c as S4C
S3, J = S4.S3, S4.J
SEED, NP, WARM, MW, RW, FAR = S4.SEED, S4.NP, S4.WARM, S4.MW, S4.RW, S4.FAR
NMIN, RMIN, PSUS = S4.NMIN, S4.RMIN, S4C.PSUS
off = S4C.off


def main():
    meta, maps = J.load_wm811k(J.find_public(J.PUBLIC_DATA_DIR, ["LSWMD.pkl"])); meta = meta.reset_index(drop=True)
    d = J.make_lotbench(meta, maps, SEED, n_lots=20000); d.ctx_cols = []
    lots = d.lots; tt = pd.to_datetime(lots.time); day = (tt - tt.min()).dt.days.values
    per = (np.minimum(day // 30, NP - 1).astype(int) + 1)
    exist = ~(lots.scenario.isin(["F5", "F6"]).values & (day < 180))
    y = d.ybin; eta = lots.eta.values; sc = lots.scenario.values
    rows = {v: [] for v in ("GB-W", "GB-W+T5", "GB-W+T5+V")}; reg_log = []
    for p in range(WARM, NP):
        f = glob.glob(os.path.join(HERE, "private", "cache_build", f"v4_s{SEED}_mw{MW}_rw{RW}_p{p}_*.pkl"))
        assert f, f"no cached build for seed {SEED} period {p}"
        M = pickle.load(open(f[0], "rb"))
        nP = len(list(itertools.combinations(list(M["V"]), 2))); X = M["E"][:, :M["E"].shape[1] - nP]
        tr = np.where(exist & (per <= p - 1))[0]; cn = np.where(exist & (per == p) & (y == 0))[0]
        te = np.where(exist & (per == p + 1))[0]; te = te[np.argsort(tt.values[te], kind="stable")]
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0,
                                           class_weight="balanced", random_state=0).fit(X[tr], y[tr])
        s = m.predict_proba(X)[:, 1]; thr = np.quantile(s[cn], 1 - FAR)
        reg = M["reg"]; K = M["K"]; rule = np.array([any(k in reg for k in K[i]) for i in range(len(y))])
        lo, hi = 1e-6, FAR                      # joint limit: score OR rule holds FAR of the calibration normals
        for _ in range(40):
            mid = (lo + hi) / 2
            u = float(((s[cn] > np.quantile(s[cn], 1 - mid)) | rule[cn]).mean())
            lo, hi = (mid, hi) if u <= FAR else (lo, mid)
        tf = np.quantile(s[cn], 1 - lo)
        reg_log.append({"period_built": p, "registered": sorted(reg), "rule_share_cal_normal": round(float(rule[cn].mean()), 4)})
        # online pass through period p+1 in time order; V suspends registered values from inspection outcomes
        sus, cnt, hv = set(), {}, np.zeros(len(y), bool)
        for i in te:
            regk = [k for k in K[i] if k in reg and not off(k, sus)]
            if s[i] > tf or regk:
                hv[i] = True
                for k in regk:
                    a, n = cnt.get(k, (0, 0)); cnt[k] = (a + int(y[i]), n + 1); a, n = cnt[k]
                    if n >= NMIN and binom.cdf(a, n, RMIN) < PSUS:
                        sus.add(k)
        holds = {"GB-W": s > thr, "GB-W+T5": (s > tf) | rule, "GB-W+T5+V": hv}
        yy = y[te]
        for v, H in holds.items():
            h = H[te]
            rows[v].append({"period": p + 1, "FN": int((~h & (yy == 1)).sum()), "FN_strong": int((~h & (yy == 1) & (eta[te] >= 0.2)).sum()),
                            "FP": int((h & (yy == 0)).sum()), "TN": int((~h & (yy == 0)).sum()), "TP": int((h & (yy == 1)).sum()),
                            "FN_by_fault": {f_: int((~h & (sc[te] == f_)).sum()) for f_ in ("F1", "F2", "F3", "F4", "F5", "F6")}})
        print(p + 1, {v: (r[-1]["FN_strong"], r[-1]["FP"]) for v, r in rows.items()}, "suspended", len(sus), flush=True)
    res = {"setup": {"seed": SEED, "far": FAR, "nmin": NMIN, "rmin": RMIN, "psus": PSUS}, "register": reg_log}
    for v, rr in rows.items():
        t = {k: sum(r[k] for r in rr) for k in ("TP", "FN", "FP", "TN", "FN_strong")}
        t["FN_by_fault"] = {f_: sum(r["FN_by_fault"][f_] for r in rr) for f_ in ("F1", "F2", "F3", "F4", "F5", "F6")}
        t["overkill"] = round(t["FP"] / max(1, t["FP"] + t["TN"]), 4); res[v] = {"periods": rr, "total": t}
        print("TOTAL", v, json.dumps(t), flush=True)
    json.dump(res, open(os.path.join(HERE, "out", f"loop_gbw_seed{SEED}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
