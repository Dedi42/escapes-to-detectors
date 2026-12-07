"""External baselines on LotBench (written before running on any seed; see PROTOCOL_FMBU.md addendum).
GLOBAL-W : one HistGradientBoosting classifier on the within-lot factor features, retrained every period.
GLOBAL-WC: same + one-hot context values (tool, product, recipe, batch, PM bin, route steps) -> can learn a new batch
           or route step once labelled lots carry it.
Both use the same causal schedule as the proposed system: to score period p+1, features come from the build at p (fitted on
labels <= p), the classifier is trained on periods <= p-1 and its limit is the 1-FAR quantile of the scores of the normal
lots of period p; labels of released lots arrive at period end. Output: out/baseline_ext_seed{S}.json (same totals as
stream4c: escapes, strong escapes, F5+F6, overkill)."""
import os, sys, json, itertools, pickle, glob
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import stream4 as S4
S3, J = S4.S3, S4.J
SEED, NP, WARM, MW, RW, FAR = S4.SEED, S4.NP, S4.WARM, S4.MW, S4.RW, S4.FAR


def main():
    meta, maps = J.load_wm811k(J.find_public(J.PUBLIC_DATA_DIR, ["LSWMD.pkl"])); meta = meta.reset_index(drop=True)
    d = J.make_lotbench(meta, maps, SEED, n_lots=20000); d.ctx_cols = []
    lots = d.lots; tt = pd.to_datetime(lots.time); day = (tt - tt.min()).dt.days.values
    per = (np.minimum(day // 30, NP - 1).astype(int) + 1)
    exist = ~(lots.scenario.isin(["F5", "F6"]).values & (day < 180))
    y = d.ybin; eta = lots.eta.values; sc = lots.scenario.values
    res = {}
    for name in ("GLOBAL-W", "GLOBAL-WC"):
        rows = []
        for p in range(WARM, NP):
            f = glob.glob(os.path.join(HERE, "private", "cache_build", f"v4_s{SEED}_mw{MW}_rw{RW}_p{p}_*.pkl"))
            assert f, f"no cached build for seed {SEED} period {p}"
            M = pickle.load(open(f[0], "rb"))
            nP = len(list(itertools.combinations(list(M["V"]), 2))); X = M["E"][:, :M["E"].shape[1] - nP]
            if name == "GLOBAL-WC":
                cols = [c for c in M["V"] if not c.lower().startswith(("waktu", "week"))]
                C = pd.get_dummies(pd.DataFrame({c: M["V"][c] for c in cols}), sparse=False).values.astype(np.float32)
                X = np.hstack([X, C])
            tr = np.where(exist & (per <= p - 1))[0]; cal = np.where(exist & (per == p) & (y == 0))[0]
            te = np.where(exist & (per == p + 1))[0]
            m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0,
                                               class_weight="balanced", random_state=0).fit(X[tr], y[tr])
            s = m.predict_proba(X)[:, 1]; thr = np.quantile(s[cal], 1 - FAR); h = s[te] > thr; yy = y[te]
            rows.append({"period": p + 1, "FN": int((~h & (yy == 1)).sum()), "FN_strong": int((~h & (yy == 1) & (eta[te] >= 0.2)).sum()),
                         "FP": int((h & (yy == 0)).sum()), "TN": int((~h & (yy == 0)).sum()), "TP": int((h & (yy == 1)).sum()),
                         "FN_by_fault": {f_: int((~h & (sc[te] == f_)).sum()) for f_ in ("F1", "F2", "F3", "F4", "F5", "F6")}})
            print(name, rows[-1], flush=True)
        t = {k: sum(r[k] for r in rows) for k in ("TP", "FN", "FP", "TN", "FN_strong")}
        t["FN_by_fault"] = {f_: sum(r["FN_by_fault"][f_] for r in rows) for f_ in ("F1", "F2", "F3", "F4", "F5", "F6")}
        t["overkill"] = round(t["FP"] / max(1, t["FP"] + t["TN"]), 4); res[name] = {"periods": rows, "total": t}
        print("TOTAL", name, json.dumps(t), flush=True)
    json.dump(res, open(os.path.join(HERE, "out", f"baseline_ext_seed{SEED}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
