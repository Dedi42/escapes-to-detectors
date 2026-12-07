"""FMB-U v4: hierarchical factor model bank with new-factor discovery (development on seed 70 only).

Root cause of the v3 escapes on the development seed (private/factor_analysis.py, private/root_cause.py):
  - 491 of 620 escaped abnormal lots were flagged by NO factor model, so the gap is factor coverage, not fusion;
  - the route-step x time fault (F4) and the new material-batch fault (F5) are visible only in context, and the
    context memories were cumulative and never trained on the newest labelled period, so a short, new excursion
    (route step 3 on one tool for 60 days: 100% abnormal) was invisible to every model.
v4 keeps all v3 parts and adds, per the user's design rules (every factor has a model for its normal and abnormal pattern,
detection is hierarchical, the system finds and registers new factors by itself):
  level 1  recent-pattern memory: for every context value and context pair, the abnormal rate in the labelled lots of the
           last RW days (moving window, out-of-fold for the labelled lots) against the overall rate (normal pattern).
  level 2  new-factor register: a context value or pair whose recent abnormal rate is significant
           (hypergeometric p < 1e-6, >= 5 lots, rate >= 0.5) is registered as a NEW FACTOR; lots carrying it are held
           (cross-check by that factor model), next to the fusion. Fusion limit and rule are calibrated together to FAR.
  level 3  evaluation: T1-T4 as v3, plus T5 new factor: the escaped abnormal lots of a period are enriched on a context
           value or pair that is not yet registered (same test) -> update.
Hold rule: H4 = fusion > limit OR lot carries a registered new factor. FUS (fusion only) reported next to it.
"""
import os, sys, json, time, itertools, pickle, hashlib, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.stats import hypergeom
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import stream as S3
J, lfe, B = S3.J, S3.lfe, S3.B
SEED = int(os.environ.get("SEED", 70)); NP, WARM, FAR = S3.NP, S3.WARM, S3.FAR
MW = int(os.environ.get("MW", 14)); RW = int(os.environ.get("RW", 60)); VER = os.environ.get("VER", "v4b")
PMIN, NMIN, RMIN = 1e-6, 5, 0.5
PREV_REG = {}


def ctx_keys(V, cols):
    """One key per context value and per context pair for every lot (calendar week excluded: always new)."""
    L = len(next(iter(V.values()))); K = [[] for _ in range(L)]
    for c in cols:
        for i in range(L):
            K[i].append(f"{c}={V[c][i]}")
    for a, b in itertools.combinations(cols, 2):
        for i in range(L):
            K[i].append(f"{a}={V[a][i]}&{b}={V[b][i]}")
    return K


def enriched(K, y, idx, ref):
    """Keys significantly enriched among abnormal lots of idx (counts from idx only) - new-factor test."""
    sub = pd.DataFrame({"k": [k for i in idx for k in K[i]], "y": [y[i] for i in idx for _ in K[i]]})
    if sub.empty or y[idx].sum() == 0:
        return {}
    g = sub.groupby("k")["y"].agg(["sum", "size"]); N, Kp = len(idx), int(y[idx].sum())
    g = g[(g["sum"] >= NMIN) & (g["sum"] / g["size"] >= RMIN)]
    p = hypergeom.sf(g["sum"].values - 1, N, Kp, g["size"].values)
    sig = sorted(((float(pv), k) for k, pv in zip(g.index, p) if pv < PMIN and k not in ref))
    # parsimony: greedy cover of the abnormal lots - a key is kept only if it explains >= NMIN abnormal lots that no
    # more significant key explains already (one cause = one factor, not every pair that contains it)
    ab = {i for i in idx if y[i] == 1}; covered, out = set(), {}
    for pv, k in sig:
        hit = {i for i in ab if k in K[i]}
        if len(hit - covered) >= NMIN:
            out[k] = pv; covered |= hit
    return out


def lifecycle(K, y, cal, recent, prev):
    """Register of new factors with a life cycle: keys significant in the newest labelled period are registered;
    keys significant only over the recent window stay registered if the newest period still confirms them
    (abnormal rate >= RMIN) or has no lot with them yet; otherwise they are RETIRED (the episode is over)."""
    reg = enriched(K, y, cal, {})
    for k, pv in enriched(K, y, recent, {}).items():
        if k in reg:
            continue
        m = [i for i in cal if k in K[i]]
        if not m or np.mean(y[m]) >= RMIN:
            reg[k] = pv
    retired = sorted(k for k in prev if k not in reg)
    return reg, retired


def build(d, keep, lab, seed, day):
    per = d.lots["period"].values; last = per[lab].max()
    cal = lab[per[lab] == last]; tr = lab[per[lab] < last]
    E, names, ns, D = lfe.factors(d, tr, cal, seed)
    V = {c: np.asarray(v).astype(str) for c, v in D.vals.items()}; PE, pn = [], []
    for a, b in itertools.combinations(list(V), 2):
        kk = [[f"{a}={V[a][i]}&{b}={V[b][i]}"] for i in range(len(d.ybin))]
        PE.append(B.memory_lift(kk, d.ybin, tr, prior=40, seed=seed)[0]); pn.append(f"jalur: {a} x {b}")
    E = np.hstack([E, np.column_stack(PE)]); names = names + pn; y = d.ybin
    br = S3.branches_of(names); Sc = {}; base_auc = {}
    for k, cols in br.items():
        m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
                                           class_weight="balanced", random_state=0).fit(E[tr][:, cols], y[tr])
        Sc[k] = m.predict_proba(E[:, cols])[:, 1]
        base_auc[k] = roc_auc_score(y[cal], Sc[k][cal]) if 0 < y[cal].sum() < len(cal) else np.nan
    Sc["jaring pengaman (tanpa label)"] = E[:, :ns].max(1)
    # level 1: recent-pattern memory over all labelled lots of the last RW days (cal included, out-of-fold)
    cols = [c for c in V if not c.lower().startswith(("waktu", "week"))]
    K = ctx_keys(V, cols); recent = lab[day[lab] >= day[lab].max() - RW]
    rl = B.memory_lift(K, y, recent, prior=10, seed=seed)[0]
    # as-of memory for the calibration lots: built only from labels before the calibration period, so the combiner and
    # the limit see the same situation as a new lot (no out-of-fold vs full-memory mismatch)
    prior_lab = lab[per[lab] < last]
    if len(prior_lab):
        rprev = prior_lab[day[prior_lab] >= day[prior_lab].max() - RW]
        rl[cal] = B.memory_lift(K, y, rprev, prior=10, seed=seed)[0][cal]
    Sc["pola terbaru konteks (jendela bergerak)"] = rl
    base_auc["pola terbaru konteks (jendela bergerak)"] = roc_auc_score(y[cal], rl[cal]) if 0 < y[cal].sum() < len(cal) else np.nan
    keys = list(Sc); lg = lambda v: np.log(np.clip(v, 1e-4, 1 - 1e-4) / (1 - np.clip(v, 1e-4, 1 - 1e-4))) if v.max() <= 1 and v.min() >= 0 else v
    X = np.column_stack([lg(Sc[k]) for k in keys]); mu, sd = X[cal].mean(0), X[cal].std(0) + 1e-9; X = (X - mu) / sd
    comb = LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000).fit(X[cal], y[cal])
    s = comb.decision_function(X); cn = cal[y[cal] == 0]; thr = np.quantile(s[cn], 1 - FAR)
    # level 2: new-factor register from the recent labelled window
    reg, retired = lifecycle(K, y, cal, recent, PREV_REG)
    PREV_REG.clear(); PREV_REG.update(reg)
    rule = np.array([any(k in reg for k in K[i]) for i in range(len(y))])
    lo, hi = 1e-6, FAR                                            # fusion limit so that fusion OR rule holds FAR of cal normals
    for _ in range(40):
        mid = (lo + hi) / 2
        u = float(((s[cn] > np.quantile(s[cn], 1 - mid)) | rule[cn]).mean())
        lo, hi = (mid, hi) if u <= FAR else (lo, mid)
    tf = np.quantile(s[cn], 1 - lo); h4 = (s > tf) | rule
    # safety-net limit and unknown abnormal (T4) as v3: the net alarms, no supervised branch and no rule does
    Sm = np.column_stack([Sc[k] for k in keys]); tk = np.quantile(Sm[cn], 1 - FAR, axis=0); bx = Sm > tk
    net = keys.index("jaring pengaman (tanpa label)"); sup = [j for j in range(len(keys)) if j != net]
    unknown = bx[:, net] & ~bx[:, sup].any(1) & ~h4
    recall = float(h4[cal][y[cal] == 1].mean()) if y[cal].sum() else 1.0
    ref = cal[y[cal] == 0]; env = np.quantile(E[ref][:, :ns].max(1), 0.995)
    seen = {c: set(V[c][lab]) for c in cols}
    return dict(s=s, thr=thr, hx=h4, h4=h4, rule=rule, reg=reg, retired=retired, K=K, unknown=unknown, q=lo, recall=recall, S=Sc,
                base_auc=base_auc, env=env, ns=ns, E=E, seen=seen, V=V, weights=dict(zip(keys, np.round(comb.coef_[0], 2))))


def triggers(M, d, idx):
    T, dsi = S3.triggers(M, d, idx)
    y = d.ybin; esc = idx[(y[idx] == 1) & ~M["h4"][idx]]
    new = enriched(M["K"], y, idx, M["reg"]) if len(esc) >= NMIN else {}
    new = {k: v for k, v in new.items() if sum(k in M["K"][i] for i in esc) >= NMIN}   # the key must explain escapes
    if new:
        T.append("T5 new factor: " + ", ".join(sorted(new, key=new.get)[:2]))
    return T, dsi


def run():
    t0 = time.time()
    meta, maps = J.load_wm811k(J.find_public(J.PUBLIC_DATA_DIR, ["LSWMD.pkl"])); meta = meta.reset_index(drop=True)
    d = J.make_lotbench(meta, maps, SEED, n_lots=20000); d.ctx_cols = []
    if MW > 0:
        S3.recentre(d, MW)
    lots = d.lots; day = (pd.to_datetime(lots.time) - pd.to_datetime(lots.time).min()).dt.days.values
    lots["period"] = np.minimum(day // 30, NP - 1).astype(int) + 1
    exist = ~(lots.scenario.isin(["F5", "F6"]).values & (day < 180))
    y = d.ybin; per = lots.period.values; eta = lots.eta.values; sc = lots.scenario.values
    print("lots in stream", int(exist.sum()), "abnormal", int(y[exist].sum()), flush=True)
    res = {"setup": {"version": VER, "moving_window_days": MW, "recent_window_days": RW, "seed": SEED, "periods": NP,
                     "warm": WARM, "far": FAR, "lots": int(exist.sum()), "abnormal": int(y[exist].sum())}}
    cache = {}
    key = hashlib.sha1(open(__file__, "rb").read().split(b"def triggers")[0] + open(S3.__file__, "rb").read().split(b"def triggers")[0]).hexdigest()[:10]
    def getb(p):
        if p not in cache:
            f = os.path.join(HERE, "private", "cache_build", f"v4_s{SEED}_mw{MW}_rw{RW}_p{p}_{key}.pkl")
            if os.path.exists(f):
                cache[p] = pickle.load(open(f, "rb"))
            else:
                tb = time.time(); cache[p] = build(d, exist, np.where(exist & (per <= p))[0], SEED, day)
                os.makedirs(os.path.dirname(f), exist_ok=True); pickle.dump(cache[p], open(f, "wb"))
                print("build up to period", p, round(time.time() - tb), "s; registered:", list(cache[p]["reg"]), "retired:", cache[p]["retired"], flush=True)
        return cache[p]
    for strat in os.environ.get("STRAT", "STATIC,TRIGGERED,PERIODIC").split(","):
        M = getb(WARM); rebuilds = 1; rows = []
        for p in range(WARM + 1, NP + 1):
            idx = np.where(exist & (per == p))[0]; yy = y[idx]
            def st(hold):
                return {"TP": int((hold & (yy == 1)).sum()), "FN": int((~hold & (yy == 1)).sum()), "FP": int((hold & (yy == 0)).sum()),
                        "TN": int((~hold & (yy == 0)).sum()), "FN_strong": int((~hold & (yy == 1) & (eta[idx] >= 0.2)).sum()),
                        "FN_by_fault": {f: int((~hold & (sc[idx] == f)).sum()) for f in ("F1", "F2", "F3", "F4", "F5", "F6")}}
            r = {"period": p, "lots": len(idx), "abnormal": int(yy.sum()), "H4": st(M["h4"][idx]), "FUS": st(M["s"][idx] > M["thr"]),
                 "rule_held": int(M["rule"][idx].sum()), "registered": list(M["reg"])[:6],
                 "AUROC": round(roc_auc_score(yy, M["s"][idx]), 4) if 0 < yy.sum() < len(yy) else None}
            T, dsi = triggers(M, d, idx); r["triggers"] = T; r["DSI"] = round(dsi, 4)
            if p < NP and (strat == "PERIODIC" or (strat == "TRIGGERED" and T)):
                M = getb(p); rebuilds += 1; r["rebuilt"] = True
            rows.append(r)
            print(strat, p, "H4", {k: r["H4"][k] for k in ("FN", "FP", "FN_strong")}, "FUS", {k: r["FUS"][k] for k in ("FN", "FP", "FN_strong")},
                  "rule", r["rule_held"], [t[:40] for t in T], "rebuilt" if r.get("rebuilt") else "", round(time.time() - t0), "s", flush=True)
        tot = {"builds": rebuilds}
        for rule in ("H4", "FUS"):
            t = {k: sum(r[rule][k] for r in rows) for k in ("TP", "FN", "FP", "TN", "FN_strong")}
            t["FN_by_fault"] = {f: sum(r[rule]["FN_by_fault"][f] for r in rows) for f in ("F1", "F2", "F3", "F4", "F5", "F6")}
            t["overkill"] = round(t["FP"] / max(1, t["FP"] + t["TN"]), 4); tot[rule] = t
        res[strat] = {"periods": rows, "total": tot}
        print("TOTAL", strat, json.dumps(tot), flush=True)
        json.dump(res, open(os.path.join(HERE, "out", f"stream_{VER}_seed{SEED}_{os.environ.get('STRAT', 'all')}.json"), "w"),
                  indent=1, ensure_ascii=False, default=float)


if __name__ == "__main__":
    run()
