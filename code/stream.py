"""Factor model bank with evaluation and updating (FMB-U): prequential (time-ordered) test on LotBench-811K.

Idea (continuation of the AVM philosophy: a conjecture model, indices that say when it can be trusted, and automatic
model refreshing): every factor family that can carry a lot fault has its OWN model (a branch); a combiner fuses the
branches; after every period the system EVALUATES each branch on the newly labelled lots and on the new data, and
UPDATES (refits normalisation reference, context memories, branches and combiner) when a trigger fires.

Stream: all lots sorted by processing time, cut into 12 periods of ~30 days. Periods 1-2 are the initial labelled
history. Each later period is scored by the model built before it; its labels arrive at the end of the period.
New behaviour: the batch fault (F5) and the sparse-wafer fault (F6) do not exist before day 180 (their early lots are
removed from the stream); the upstream-route fault (F4) lives in a 60-day window by construction; sensors drift with time.

Strategies: STATIC (built once on periods 1-2), PERIODIC (rebuilt after every period: cost upper bound),
TRIGGERED (FMB-U, rebuilt only when a trigger fires):
  T1 escape   : the share of the period's labelled abnormal lots that were held fell more than 0.10 below the share
                held on the calibration block (the model fails; needs >= 5 abnormal lots);
v2 adds moving-window re-centring of the sensors (MW days, label-free, causal) before every model.
v3 adds the cross-check decision (fusion OR any branch over its own limit, union calibrated to FAR) and
  T4 unknown abnormal: >= 3 abnormal lots of the period held only by the label-free safety net (behaviour no model knows).
  The deployed decision and T1 use the cross-check; fusion-only results are reported next to it.
  T2 branch   : a branch's AUROC on the new labels fell by more than 0.05 below its AUROC when it was built;
  T3 new data : data-shift index DSI = share of the period's normal-labelled lots outside the 99.5% envelope of the
                largest in-lot evidence of the reference normal lots (expected 0.5%), or with a context value never seen
                (calendar week excluded: new by definition), above 3%;
Every strategy has the same parts; only WHEN it rebuilds differs.
Alarm threshold of a period: holds 3% of the normal lots of the latest labelled period (no test labels used).
Output: out/stream_seed{SEED}.json"""
import os, sys, json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import lotbench as J
import lfe, bench_lot as B
from factor_map import FAMILIES
SEED = int(os.environ.get("SEED", 70)); NP = 12; WARM = 2; FAR = 0.03
MW = int(os.environ.get("MW", 14)); VER = os.environ.get("VER", "v3")


def recentre(d, days):
    """Moving-window re-centring (after the dynamic moving window of AVM refreshing): every wafer's sensors minus the median
    of the lot medians of the same tool over the previous `days` days. Causal and label-free, so it runs on-line in Phase II."""
    W = d.W; fs = d.groups["FDC"]; t = pd.to_datetime(d.lots["time"]).values
    lm = W.groupby("li")[fs].median(); lm["tool"] = W.groupby("li")["tool"].first(); lm["t"] = t[lm.index.values]
    off = pd.DataFrame(index=lm.index, columns=fs, dtype=float)
    for tl, g in lm.groupby("tool"):
        g = g.sort_values("t"); gi = g.set_index("t")[fs]
        r = gi.rolling(f"{days}D", closed="left", min_periods=20).median()
        r = r.fillna(gi.expanding(min_periods=1).median().shift(1)).fillna(gi.iloc[:20].median())
        off.loc[g.index, fs] = r.values
    W[fs] = W[fs].values - off.loc[W["li"].values, fs].values.astype(float)


def branches_of(names):
    br = {f: [j for j, n in enumerate(names) if FAMILIES[f](n)] for f in FAMILIES}
    br["jalur konteks"] = [j for j, n in enumerate(names) if n.startswith("jalur")]
    return {k: v for k, v in br.items() if v}


def build(d, keep, lab, seed):
    """Everything fitted on labelled lots `lab` only: normalisation reference, context memory, path memory, branches,
    combiner. The newest labelled period is the calibration block for the combiner and the alarm threshold."""
    per = d.lots["period"].values; last = per[lab].max()
    cal = lab[per[lab] == last]; tr = lab[per[lab] < last]
    E, names, ns, D = lfe.factors(d, tr, cal, seed)
    import itertools
    V = {c: np.asarray(v).astype(str) for c, v in D.vals.items()}; PE, pn = [], []
    for a, b in itertools.combinations(list(V), 2):
        kk = [[f"{a}={V[a][i]}&{b}={V[b][i]}"] for i in range(len(d.ybin))]
        PE.append(B.memory_lift(kk, d.ybin, tr, prior=40, seed=seed)[0]); pn.append(f"jalur: {a} x {b}")
    E = np.hstack([E, np.column_stack(PE)]); names = names + pn; y = d.ybin
    br = branches_of(names); S = {}; base_auc = {}
    for k, cols in br.items():
        m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
                                           class_weight="balanced", random_state=0).fit(E[tr][:, cols], y[tr])
        S[k] = m.predict_proba(E[:, cols])[:, 1]
        base_auc[k] = roc_auc_score(y[cal], S[k][cal]) if 0 < y[cal].sum() < len(cal) else np.nan
    # unsupervised safety net: largest in-lot evidence (no labels needed, sees new in-lot behaviour at once)
    S["jaring pengaman (tanpa label)"] = E[:, :ns].max(1)
    keys = list(S); lg = lambda v: np.log((np.clip(v, 1e-4, 1 - 1e-4)) / (1 - np.clip(v, 1e-4, 1 - 1e-4))) if v.max() <= 1 else v
    X = np.column_stack([lg(S[k]) for k in keys]); mu, sd = X[cal].mean(0), X[cal].std(0) + 1e-9; X = (X - mu) / sd
    comb = LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000).fit(X[cal], y[cal])
    s = comb.decision_function(X); thr = np.quantile(s[cal][y[cal] == 0], 1 - FAR)
    # envelope for the data-shift index
    ref = cal[y[cal] == 0]; env = np.quantile(E[ref][:, :ns].max(1), 0.995)      # envelope of the largest in-lot evidence
    seen = {c: set(V[c][lab]) for c in V if not c.lower().startswith(("waktu", "week"))}        # calendar week is new by definition
    # cross-check: every branch keeps its own alarm limit next to the fused score; a lot is held if the fusion OR any branch
    # alarms, so one strong factor model cannot be averaged away by the others. One common tail share q for all limits is
    # chosen on the calibration normal lots so that the union holds exactly FAR of them (no test labels used).
    Sm = np.column_stack([S[k] for k in keys]); cn = cal[y[cal] == 0]
    def union(q):
        tk = np.quantile(Sm[cn], 1 - q, axis=0); tf = np.quantile(s[cn], 1 - q)
        return tk, tf, float(((Sm[cn] > tk).any(1) | (s[cn] > tf)).mean())
    lo, hi = 1e-5, FAR
    for _ in range(40):
        mid = (lo + hi) / 2
        if union(mid)[2] <= FAR: lo = mid
        else: hi = mid
    tk, tf, _ = union(lo); bx = Sm > tk
    hx = bx.any(1) | (s > tf)
    net = keys.index("jaring pengaman (tanpa label)"); sup = [j for j in range(len(keys)) if j != net]
    unknown = bx[:, net] & ~bx[:, sup].any(1) & ~(s > tf)      # only the label-free net alarms: behaviour no model has learnt
    recall = float(hx[cal][y[cal] == 1].mean()) if y[cal].sum() else 1.0
    # prior-art comparator (alarm if any model fires): fusion and every branch each at its own FAR limit, no joint calibration
    hn = (Sm > np.quantile(Sm[cn], 1 - FAR, axis=0)).any(1) | (s > thr)
    return dict(s=s, thr=thr, hx=hx, hn=hn, unknown=unknown, q=lo, recall=recall, S=S, base_auc=base_auc, env=env, ns=ns, E=E, seen=seen, V=V, weights=dict(zip(keys, np.round(comb.coef_[0], 2))))


def triggers(M, d, idx):
    y = d.ybin[idx]; T = []
    if (y == 1).sum() >= 5 and M["hx"][idx][y == 1].mean() < M["recall"] - 0.10:
        T.append("T1 escape rate")
    if (M["unknown"][idx] & (y == 1)).sum() >= 3:
        T.append("T4 unknown abnormal")
    if 0 < y.sum() < len(y):
        for k, a0 in M["base_auc"].items():
            if np.isfinite(a0) and roc_auc_score(y, M["S"][k][idx]) < a0 - 0.05:
                T.append(f"T2 branch: {k}"); break
    nrm = idx[y == 0]
    out = M["E"][nrm][:, :M["ns"]].max(1) > M["env"]
    new = np.zeros(len(nrm), bool)
    for c, sv in M["seen"].items():
        new |= ~np.isin(M["V"][c][nrm], list(sv))
    dsi = float((out | new).mean())
    if dsi > 0.03:
        T.append(f"T3 new data (DSI {dsi:.3f})")
    return T, dsi


def run():
    t0 = time.time()
    meta, maps = J.load_wm811k(J.find_public(J.PUBLIC_DATA_DIR, ["LSWMD.pkl"])); meta = meta.reset_index(drop=True)
    d = J.make_lotbench(meta, maps, SEED, n_lots=20000); d.ctx_cols = []
    if MW > 0:
        recentre(d, MW)
    lots = d.lots; day = (pd.to_datetime(lots.time) - pd.to_datetime(lots.time).min()).dt.days.values
    lots["period"] = np.minimum(day // 30, NP - 1).astype(int) + 1
    exist = ~(lots.scenario.isin(["F5", "F6"]).values & (day < 180))        # new behaviour: F5, F6 appear from day 180
    y = d.ybin; per = lots.period.values; eta = lots.eta.values; sc = lots.scenario.values
    print("lots in stream", int(exist.sum()), "abnormal", int(y[exist].sum()), "per period:", np.bincount(per[exist])[1:].tolist(), flush=True)
    res = {"setup": {"gpu": os.environ.get("GPU", "0"), "version": VER, "moving_window_days": MW, "seed": SEED, "periods": NP, "warm": WARM, "far": FAR, "lots": int(exist.sum()), "abnormal": int(y[exist].sum())}}
    cache = {}
    def getb(p):          # a build depends only on the labelled periods 1..p, so strategies share identical builds
        if p not in cache:
            import pickle, hashlib
            key = hashlib.sha1(open(__file__, "rb").read().split(b"def triggers")[0]).hexdigest()[:10]   # code of build() and above
            f = os.path.join(HERE, "private", "cache_build", f"s{SEED}_mw{MW}_p{p}_{key}.pkl")
            if os.path.exists(f):
                cache[p] = pickle.load(open(f, "rb")); print("build up to period", p, "from cache", flush=True)
            else:
                tb = time.time(); cache[p] = build(d, exist, np.where(exist & (per <= p))[0], SEED)
                os.makedirs(os.path.dirname(f), exist_ok=True); pickle.dump(cache[p], open(f, "wb"))
                print("build up to period", p, round(time.time() - tb), "s", flush=True)
        return cache[p]
    for strat in os.environ.get("STRAT", "STATIC,TRIGGERED,PERIODIC,T3ONLY").split(","):
        M = getb(WARM); rebuilds = 1; rows = []
        print(strat, "first build done", round(time.time() - t0), "s", flush=True)
        for p in range(WARM + 1, NP + 1):
            idx = np.where(exist & (per == p))[0]; s = M["s"][idx]; yy = y[idx]
            def st(hold):
                return {"TP": int((hold & (yy == 1)).sum()), "FN": int((~hold & (yy == 1)).sum()), "FP": int((hold & (yy == 0)).sum()),
                        "TN": int((~hold & (yy == 0)).sum()), "FN_strong": int((~hold & (yy == 1) & (eta[idx] >= 0.2)).sum()),
                        "FN_by_fault": {f: int((~hold & (sc[idx] == f)).sum()) for f in ("F1", "F2", "F3", "F4", "F5", "F6")}}
            r = {"period": p, "lots": len(idx), "abnormal": int(yy.sum()), "abn_strong": int(((yy == 1) & (eta[idx] >= 0.2)).sum()),
                 "XC": st(M["hx"][idx]), "FUS": st(s > M["thr"]), "ORN": st(M["hn"][idx]), "unknown_held": int(M["unknown"][idx].sum()),
                 "unknown_abn": int((M["unknown"][idx] & (yy == 1)).sum()), "q": M["q"],
                 "AUROC": round(roc_auc_score(yy, s), 4) if 0 < yy.sum() < len(yy) else None}
            T, dsi = triggers(M, d, idx); r["triggers"] = T; r["DSI"] = round(dsi, 4)
            lab = np.where(exist & (per <= p))[0]
            if p < NP and (strat == "PERIODIC" or (strat == "TRIGGERED" and T) or (strat == "T3ONLY" and any(x.startswith("T3") for x in T))
                           or (strat == "NOT4" and any(not x.startswith("T4") for x in T))):
                M = getb(p); rebuilds += 1; r["rebuilt"] = True
            rows.append(r)
            print(strat, p, {k: r[k] for k in ("lots", "abnormal", "abn_strong", "AUROC", "DSI", "unknown_abn")},
                  "XC", {k: r["XC"][k] for k in ("FN", "FP", "FN_strong")}, "ORN", {k: r["ORN"][k] for k in ("FN", "FP")}, "FUS", {k: r["FUS"][k] for k in ("FN", "FP", "FN_strong")}, T, "rebuilt" if r.get("rebuilt") else "", round(time.time() - t0), "s", flush=True)
        tot = {"lots": sum(r["lots"] for r in rows), "abnormal": sum(r["abnormal"] for r in rows), "abn_strong": sum(r["abn_strong"] for r in rows),
               "builds": rebuilds, "unknown_abn": sum(r["unknown_abn"] for r in rows)}
        for rule in ("XC", "FUS", "ORN"):
            t = {k: sum(r[rule][k] for r in rows) for k in ("TP", "FN", "FP", "TN", "FN_strong")}
            t["FN_by_fault"] = {f: sum(r[rule]["FN_by_fault"][f] for r in rows) for f in ("F1", "F2", "F3", "F4", "F5", "F6")}
            t["overkill"] = round(t["FP"] / max(1, t["FP"] + t["TN"]), 4); tot[rule] = t
        res[strat] = {"periods": rows, "total": tot}
        print("TOTAL", strat, tot, flush=True)
        json.dump(res, open(os.path.join(HERE, "out", f"stream_{VER}_seed{SEED}_{os.environ.get('STRAT', 'all')}.json"), "w"), indent=1, ensure_ascii=False, default=float)


if __name__ == "__main__":
    run()
