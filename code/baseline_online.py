"""Online-learner baselines on LotBench, added after review (see PROTOCOL_FMBU.md, online-baseline addendum).
ARF    : Adaptive Random Forest classifier (river, 10 trees, ADWIN drift/warning detectors), Gomes et al. 2017.
AMRules: Adaptive Model Rules (river) on the 0/1 label, used as a score; default change detection, rules dropped on drift.
Inputs per lot are the same as GLOBAL-WC: the within-lot unit features of the build preceding the lot's period
(fitted on labels <= that period) plus the context values one-hot encoded (time columns excluded; river 0.27 trees take numeric inputs only).
Inputs are prepared in the base environment (python baseline_online.py prep) and the learners run in a separate
environment with river (python baseline_online.py).
Schedule (favourable to the learners): each period's lots are first scored by the model that has seen all labels up to
the previous period end (prequential), the HOLD limit for period p+1 is the 1-FAR quantile of these scores of the
normal lots of period p, then all lots of period p are learnt in arrival order with their labels.
Output: out/baseline_online_seed{S}.json, same totals as baseline_ext.py."""
import os, re, sys, json, itertools, pickle, glob, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
SEED = int(os.environ.get("SEED", 70))
FAULTS = ("F1", "F2", "F3", "F4", "F5", "F6")
INP = os.path.join(HERE, "private", f"online_in_s{SEED}.npz")


def prep():
    """base env: one feature vector per lot, from the build preceding its period (earliest cached build for warm-up)."""
    import pandas as pd
    sys.path.insert(0, HERE); import stream4 as S4
    J, NP, WARM, MW, RW, FAR = S4.J, S4.NP, S4.WARM, S4.MW, S4.RW, S4.FAR
    meta, maps = J.load_wm811k(J.find_public(J.PUBLIC_DATA_DIR, ["LSWMD.pkl"])); meta = meta.reset_index(drop=True)
    d = J.make_lotbench(meta, maps, SEED, n_lots=20000); d.ctx_cols = []
    lots = d.lots; tt = pd.to_datetime(lots.time); day = (tt - tt.min()).dt.days.values
    per = (np.minimum(day // 30, NP - 1).astype(int) + 1)
    exist = ~(lots.scenario.isin(["F5", "F6"]).values & (day < 180))
    order = np.lexsort((np.arange(len(day)), tt.values.astype("int64")))
    first = min(int(re.search(r"_p(\d+)_", f).group(1)) for f in glob.glob(os.path.join(HERE, "private", "cache_build", f"v4_s{SEED}_mw{MW}_rw{RW}_p*_*.pkl")))
    Xw = None; C = None
    for p in range(first, NP):
        M = pickle.load(open(glob.glob(os.path.join(HERE, "private", "cache_build", f"v4_s{SEED}_mw{MW}_rw{RW}_p{p}_*.pkl"))[0], "rb"))
        nP = len(list(itertools.combinations(list(M["V"]), 2))); X = M["E"][:, :M["E"].shape[1] - nP]
        cols = [c for c in M["V"] if not c.lower().startswith(("waktu", "week"))]
        if Xw is None:
            Xw = np.zeros(X.shape, np.float32); C = np.empty((len(X), len(cols)), dtype=object)
        sel = (np.maximum(per - 1, first) == p)
        Xw[sel] = X[sel]
        for j, c in enumerate(cols):
            C[sel, j] = np.asarray(M["V"][c])[sel].astype(str)
    np.savez(INP, Xw=Xw, C=C.astype(str), cols=np.array([f"c{j}" for j in range(len(cols))]), y=np.asarray(d.ybin, int),
             eta=lots.eta.values, sc=lots.scenario.values.astype(str), per=per, exist=exist, order=order,
             NP=NP, WARM=WARM, FAR=FAR)
    print("prep ok", Xw.shape, C.shape, "first build", first, "NP", NP, "WARM", WARM, "FAR", FAR)


def run():
    """river env: prequential scoring and learning."""
    from river import forest, rules
    Z = np.load(INP, allow_pickle=False)
    Xw, C, cols, y, eta, sc, per, exist, order = (Z[k] for k in ("Xw", "C", "cols", "y", "eta", "sc", "per", "exist", "order"))
    NP, WARM, FAR = int(Z["NP"]), int(Z["WARM"]), float(Z["FAR"])
    cols = list(cols)
    voc = [(j, v) for j in range(C.shape[1]) for v in sorted(set(C[:, j]))]   # one-hot of the context values
    def x_of(i):
        x = {f"w{j}": float(Xw[i, j]) for j in range(Xw.shape[1])}
        x.update({f"{cols[j]}={v}": float(C[i, j] == v) for j, v in voc})
        return x
    def pred(model, name, x):
        return model.predict_proba_one(x).get(1, 0.0) if name == "ARF" else float(model.predict_one(x))
    res = {}
    names = os.environ.get("LEARNERS", "ARF,AMRules").split(",")
    for name in names:
        t0 = time.time(); rows, orows = [], []; rng = np.random.default_rng(0)
        model = (forest.ARFClassifier(n_models=10, seed=0) if name == "ARF"
                 else rules.AMRules())
        lab = lambda i: int(y[i]) if name == "ARF" else float(y[i])
        for p in range(1, WARM):
            for i in order:
                if exist[i] and per[i] == p:
                    model.learn_one(x_of(i), lab(i))
        cal_idx = np.array([i for i in order if exist[i] and per[i] == WARM])
        s_prev = np.array([pred(model, name, x_of(i)) for i in cal_idx])
        for i in cal_idx:
            model.learn_one(x_of(i), lab(i))
        for p in range(WARM, NP):
            thr = np.quantile(s_prev[y[cal_idx] == 0], 1 - FAR)
            te = np.array([i for i in order if exist[i] and per[i] == p + 1])
            s = np.array([pred(model, name, x_of(i)) for i in te])
            yy = y[te]
            mk = lambda h: {"period": p + 1, "FN": int((~h & (yy == 1)).sum()), "FN_strong": int((~h & (yy == 1) & (eta[te] >= 0.2)).sum()),
                            "FP": int((h & (yy == 0)).sum()), "TN": int((~h & (yy == 0)).sum()), "TP": int((h & (yy == 1)).sum()),
                            "FN_by_fault": {f_: int((~h & (sc[te] == f_)).sum()) for f_ in FAULTS}}
            rows.append(mk(s > thr))
            # post-hoc, favourable to the learner: limit set on the test period's own normal lots (matched overkill)
            q = np.quantile(s[yy == 0], 1 - FAR); ho = s > q; tie = np.where(s == q)[0]   # ties at q split at random
            need = int(round(FAR * (yy == 0).sum())) - int((ho & (yy == 0)).sum()); nt = int((yy[tie] == 0).sum())
            if need > 0 and nt > 0:
                ho[tie[rng.random(len(tie)) < need / nt]] = True
            orows.append(mk(ho))
            print(name, rows[-1], orows[-1]["FN_strong"], orows[-1]["FP"], f"{time.time() - t0:.0f}s", flush=True)
            for i in te:                                   # labels of period p+1 arrive at its end
                model.learn_one(x_of(i), lab(i))
            s_prev, cal_idx = s, te
        for nm, rr in ((name, rows), (name + "-matched", orows)):
            t = {k: sum(r[k] for r in rr) for k in ("TP", "FN", "FP", "TN", "FN_strong")}
            t["FN_by_fault"] = {f_: sum(r["FN_by_fault"][f_] for r in rr) for f_ in FAULTS}
            t["overkill"] = round(t["FP"] / max(1, t["FP"] + t["TN"]), 4); res[nm] = {"periods": rr, "total": t}
            print("TOTAL", nm, json.dumps(t), flush=True)
    json.dump(res, open(os.path.join(HERE, "out", f"baseline_online_seed{SEED}_{'_'.join(names)}.json"), "w"), indent=1)


if __name__ == "__main__":
    prep() if sys.argv[1:] == ["prep"] else run()
