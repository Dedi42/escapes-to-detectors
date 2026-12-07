"""Online learners with the same label access as the proposed system's V: lots are scored one by one in arrival order
with the protocol HOLD limit (1-FAR quantile of the previous period's normal-lot scores); a held lot's label is learnt at
once (inspection), the labels of released lots arrive at the end of the period. Same inputs as baseline_online.py.
Run in the river environment:  SEED=73 python baseline_online_v.py"""
import os, json, time
import numpy as np
import baseline_online as B

FAULTS, SEED, HERE = B.FAULTS, B.SEED, B.HERE


def run():
    from river import forest, rules
    Z = np.load(B.INP, allow_pickle=False)
    Xw, C, cols, y, eta, sc, per, exist, order = (Z[k] for k in ("Xw", "C", "cols", "y", "eta", "sc", "per", "exist", "order"))
    NP, WARM, FAR = int(Z["NP"]), int(Z["WARM"]), float(Z["FAR"])
    cols = list(cols)
    voc = [(j, v) for j in range(C.shape[1]) for v in sorted(set(C[:, j]))]
    def x_of(i):
        x = {f"w{j}": float(Xw[i, j]) for j in range(Xw.shape[1])}
        x.update({f"{cols[j]}={v}": float(C[i, j] == v) for j, v in voc})
        return x
    def pred(model, name, x):
        return model.predict_proba_one(x).get(1, 0.0) if name == "ARF" else float(model.predict_one(x))
    res = {}
    names = os.environ.get("LEARNERS", "ARF,AMRules").split(",")
    for name in names:
        t0 = time.time(); rows = []
        model = forest.ARFClassifier(n_models=10, seed=0) if name == "ARF" else rules.AMRules()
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
            s = np.zeros(len(te)); h = np.zeros(len(te), bool)
            for k, i in enumerate(te):                 # lot by lot; a held lot is inspected and its label learnt at once
                x = x_of(i); s[k] = pred(model, name, x); h[k] = s[k] > thr
                if h[k]:
                    model.learn_one(x, lab(i))
            yy = y[te]
            rows.append({"period": p + 1, "FN": int((~h & (yy == 1)).sum()), "FN_strong": int((~h & (yy == 1) & (eta[te] >= 0.2)).sum()),
                         "FP": int((h & (yy == 0)).sum()), "TN": int((~h & (yy == 0)).sum()), "TP": int((h & (yy == 1)).sum()),
                         "FN_by_fault": {f_: int((~h & (sc[te] == f_)).sum()) for f_ in FAULTS}})
            print(name, rows[-1], f"{time.time() - t0:.0f}s", flush=True)
            for k, i in enumerate(te):                 # labels of released lots arrive at the period end
                if not h[k]:
                    model.learn_one(x_of(i), lab(i))
            s_prev, cal_idx = s, te
        t = {k: sum(r[k] for r in rows) for k in ("TP", "FN", "FP", "TN", "FN_strong")}
        t["FN_by_fault"] = {f_: sum(r["FN_by_fault"][f_] for r in rows) for f_ in FAULTS}
        t["overkill"] = round(t["FP"] / max(1, t["FP"] + t["TN"]), 4); res[name + "-V"] = {"periods": rows, "total": t}
        print("TOTAL", name + "-V", json.dumps(t), flush=True)
    json.dump(res, open(os.path.join(HERE, "out", f"baseline_online_v_seed{SEED}_{'_'.join(names)}.json"), "w"), indent=1)


if __name__ == "__main__":
    run()
