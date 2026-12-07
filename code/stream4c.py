"""FMB-U v4c: v4b + online factor verification from inspection feedback (development on seed 70 only).

Finding on v4b (seed 70): the route-step factor was registered while its episode ran (periods 6-7, every lot abnormal) and
was retired only at the next rebuild. The episode ended at the period boundary, so in period 8 the register and the
recent-pattern memory still held 495 of 1,525 normal lots (overkill 6.7% instead of about 3.8%).
v4c keeps every v4b build unchanged (same cache) and adds one step to the life cycle, inside the period:
  every held lot is inspected, so its label is known at once. For every factor that DROVE a hold (a registered factor the
  lot carries, or the context key that gives the lot its recent-memory score) the system counts held lots and abnormal ones.
  If the abnormal rate is significantly below RMIN (one-sided binomial, p < 0.01, at least NMIN held lots), the factor is
  SUSPENDED at once: it leaves the register and its key, and every context pair that contains it, no longer feeds the
  memory score of the next lots.
  A suspension lasts until the next rebuild, where the label-based life cycle decides again.
Only labels of HELD lots are used inside the period (they are inspected); released lots are labelled later, as before.
"""
import os, sys, json, time, pickle, hashlib, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.stats import binom
from sklearn.metrics import roc_auc_score
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import stream4 as S4
S3, J = S4.S3, S4.J
SEED, NP, WARM, FAR, MW, RW = S4.SEED, S4.NP, S4.WARM, S4.FAR, S4.MW, S4.RW
NMIN, RMIN, PSUS = S4.NMIN, S4.RMIN, 0.01
MEM = "pola terbaru konteks (jendela bergerak)"; VER = os.environ.get("VER", "v4c")


def lg(v):
    return np.log(np.clip(v, 1e-4, 1 - 1e-4) / (1 - np.clip(v, 1e-4, 1 - 1e-4))) if v.max() <= 1 and v.min() >= 0 else v


def prepare(M, y, exist, per, day, pb):
    """Exact affine map from the memory column to the fused score, the fusion limit, and per-key recent lifts."""
    keys = list(M["S"]); X = np.column_stack([lg(M["S"][k]) for k in keys])
    A = np.column_stack([X, np.ones(len(X))]); w, *_ = np.linalg.lstsq(A, M["s"], rcond=None)
    err = float(np.abs(A @ w - M["s"]).max())
    lab = np.where(exist & (per <= pb))[0]; cal = lab[per[lab] == pb]; cn = cal[y[cal] == 0]
    tf = np.quantile(M["s"][cn], 1 - M["q"])
    agree = float(np.mean(((M["s"] > tf) | M["rule"]) == M["h4"]))
    recent = lab[day[lab] >= day[lab].max() - RW]
    kv = pd.Series([k for i in recent for k in M["K"][i]]); yy = np.repeat(y[recent], [len(M["K"][i]) for i in recent])
    g = pd.DataFrame({"k": kv.values, "y": yy}).groupby("k")["y"].agg(["sum", "size"])
    base = max(float(y[recent].mean()), 1e-6)
    lift = np.log10(((g["sum"] + 10 * base) / (g["size"] + 10)) / base).to_dict()
    v = M["S"][MEM]; logit = bool(v.max() <= 1 and v.min() >= 0)       # same per-column rule as the build
    test = np.where(exist & (per > pb))[0][:2000]
    rep = float(np.abs(np.array([mem_score(M["K"][i], lift, set())[0] for i in test]) - v[test]).max()) if len(test) else 0.0
    assert rep < 1e-6, f"memory score not reproduced ({rep})"
    return dict(w=float(w[keys.index(MEM)]), tf=tf, lift=lift, err=err, agree=agree, logit=logit)


def off(k, sus):
    """A key is off if it or one of its parts is suspended (one cause = one factor: the pairs that carry a suspended
    value go with it)."""
    return k in sus or any(c in sus for c in k.split("&"))


def mem_score(K_i, lift, sus):
    ks = [k for k in K_i if not off(k, sus)]
    return (max(lift.get(k, 0.0) for k in ks), max(ks, key=lambda k: lift.get(k, 0.0))) if ks else (0.0, None)


def run():
    t0 = time.time()
    meta, maps = J.load_wm811k(J.find_public(J.PUBLIC_DATA_DIR, ["LSWMD.pkl"])); meta = meta.reset_index(drop=True)
    d = J.make_lotbench(meta, maps, SEED, n_lots=20000); d.ctx_cols = []
    if MW > 0:
        S3.recentre(d, MW)
    lots = d.lots; tt = pd.to_datetime(lots.time); day = (tt - tt.min()).dt.days.values
    lots["period"] = np.minimum(day // 30, NP - 1).astype(int) + 1
    exist = ~(lots.scenario.isin(["F5", "F6"]).values & (day < 180))
    y = d.ybin; per = lots.period.values; eta = lots.eta.values; sc = lots.scenario.values
    print("lots in stream", int(exist.sum()), "abnormal", int(y[exist].sum()), flush=True)
    res = {"setup": {"version": VER, "moving_window_days": MW, "recent_window_days": RW, "seed": SEED, "periods": NP,
                     "warm": WARM, "far": FAR, "suspend_p": PSUS, "lots": int(exist.sum()), "abnormal": int(y[exist].sum())}}
    key = hashlib.sha1(open(S4.__file__, "rb").read().split(b"def triggers")[0] + open(S3.__file__, "rb").read().split(b"def triggers")[0]).hexdigest()[:10]
    cache = {}
    def getb(p):
        if p not in cache:
            f = os.path.join(HERE, "private", "cache_build", f"v4_s{SEED}_mw{MW}_rw{RW}_p{p}_{key}.pkl")
            if os.path.exists(f):
                M = pickle.load(open(f, "rb"))
            else:
                tb = time.time(); M = S4.build(d, exist, np.where(exist & (per <= p))[0], SEED, day)
                os.makedirs(os.path.dirname(f), exist_ok=True); pickle.dump(M, open(f, "wb"))
                print("build up to period", p, round(time.time() - tb), "s", flush=True)
            P = prepare(M, y, exist, per, day, p)
            print(f"  model p{p}: affine fit err {P['err']:.2e}, H4 reproduced {P['agree']:.4f}, registered {list(M['reg'])}", flush=True)
            cache[p] = (M, P)
        return cache[p]
    for strat in os.environ.get("STRAT", "STATIC,TRIGGERED,PERIODIC").split(","):
        M, P = getb(WARM); rebuilds = 1; rows = []; sus = set(); cnt = {}
        for p in range(WARM + 1, NP + 1):
            idx = np.where(exist & (per == p))[0]; idx = idx[np.argsort(tt.values[idx], kind="stable")]
            hold = np.zeros(len(y), bool); s_now = M["s"].copy(); new_sus = []
            for i in idx:
                regk = [k for k in M["K"][i] if k in M["reg"] and not off(k, sus)]
                if sus:
                    m0, _ = mem_score(M["K"][i], P["lift"], set()); m1, _ = mem_score(M["K"][i], P["lift"], sus)
                    L = (lambda v: float(lg(np.array([v, 0.0, 1.0]))[0])) if P["logit"] else (lambda v: v)
                    s_now[i] = M["s"][i] + P["w"] * (L(m1) - L(m0))
                if s_now[i] > P["tf"] or regk:
                    hold[i] = True                                            # held -> inspected -> label known now
                    drv = set(regk); mk = mem_score(M["K"][i], P["lift"], sus)
                    if s_now[i] > P["tf"] and mk[1] is not None and mk[0] > 0:
                        drv.add(mk[1])
                    for k in drv:
                        a, n = cnt.get(k, (0, 0)); cnt[k] = (a + int(y[i]), n + 1); a, n = cnt[k]
                        if n >= NMIN and binom.cdf(a, n, RMIN) < PSUS:
                            sus.add(k); new_sus.append(k)
            yy = y[idx]
            def st(h):
                return {"TP": int((h & (yy == 1)).sum()), "FN": int((~h & (yy == 1)).sum()), "FP": int((h & (yy == 0)).sum()),
                        "TN": int((~h & (yy == 0)).sum()), "FN_strong": int((~h & (yy == 1) & (eta[idx] >= 0.2)).sum()),
                        "FN_by_fault": {f: int((~h & (sc[idx] == f)).sum()) for f in ("F1", "F2", "F3", "F4", "F5", "F6")}}
            r = {"period": p, "lots": len(idx), "abnormal": int(yy.sum()), "H4C": st(hold[idx]), "H4": st(M["h4"][idx]),
                 "FUS": st(M["s"][idx] > M["thr"]), "suspended_now": new_sus, "suspended": sorted(sus), "registered": list(M["reg"])}
            Mx = dict(M); hx = M["h4"].copy(); hx[idx] = hold[idx]; Mx["h4"] = hx; Mx["hx"] = hx
            T, dsi = S4.triggers(Mx, d, idx); r["triggers"] = T; r["DSI"] = round(dsi, 4)
            if p < NP and (strat == "PERIODIC" or (strat == "TRIGGERED" and T)):
                M, P = getb(p); rebuilds += 1; r["rebuilt"] = True; sus = set(); cnt = {}
            rows.append(r)
            print(strat, p, "H4C", {k: r["H4C"][k] for k in ("FN", "FP", "FN_strong")}, "H4", {k: r["H4"][k] for k in ("FN", "FP")},
                  "suspended", new_sus[:4], [t[:40] for t in T], "rebuilt" if r.get("rebuilt") else "", round(time.time() - t0), "s", flush=True)
        tot = {"builds": rebuilds}
        for rule in ("H4C", "H4", "FUS"):
            t = {k: sum(r[rule][k] for r in rows) for k in ("TP", "FN", "FP", "TN", "FN_strong")}
            t["FN_by_fault"] = {f: sum(r[rule]["FN_by_fault"][f] for r in rows) for f in ("F1", "F2", "F3", "F4", "F5", "F6")}
            t["overkill"] = round(t["FP"] / max(1, t["FP"] + t["TN"]), 4); tot[rule] = t
        res[strat] = {"periods": rows, "total": tot}
        print("TOTAL", strat, json.dumps(tot), flush=True)
        json.dump(res, open(os.path.join(HERE, "out", f"stream_{VER}_seed{SEED}_{os.environ.get('STRAT', 'all')}.json"), "w"),
                  indent=1, ensure_ascii=False, default=float)


if __name__ == "__main__":
    run()
