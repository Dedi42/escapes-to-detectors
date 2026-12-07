"""Sensitivity to the label cycle (co-author request, written before any run).
The frozen system (stream4c, TRIGGERED) is run unchanged except for the label cycle C (env CYCLE, days): the stream is
cut into periods of C days (the last one takes the rest of the 365 days); labels of released lots arrive at the end of
each period, builds, calibration and registration use the newest labelled period as before. Everything else is fixed:
recent window 60 days, moving window 14 days, FAR, T1-T5, V, alpha_D, alpha_V, n_min, r_min.
Warm-up: 60 days for C = 15 and 30 (4 and 2 periods); 90 days for C = 45 (2 periods; one 45-day period leaves no
training block). Totals are reported over the scored periods and over the common window days 90-364.
Delay per context cause (F4 route step, F5 batch): first faulty lot d0; registration day d_reg = start of the first
period in which the rule holds a lot of that cause; delay = d_reg - d0; lots escaped before registration = lots of
that cause before d_reg that were passed.
C = 30 reuses the frozen builds (same cache key) and must reproduce the confirmed runs.
Output: out/cycle_c{C}_seed{S}.json."""
import os, sys, json, time, pickle, hashlib, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.stats import binom
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import stream4 as S4
import stream4c as S4C
S3, J = S4.S3, S4.J
SEED, FAR, MW, RW = S4.SEED, S4.FAR, S4.MW, S4.RW
NMIN, RMIN, PSUS = S4.NMIN, S4.RMIN, S4C.PSUS
C = int(os.environ.get("CYCLE", 30)); NP = 365 // C; WARM = {15: 4, 30: 2, 45: 2}.get(C, max(2, -(-60 // C)))
off, mem_score, lg, prepare = S4C.off, S4C.mem_score, S4C.lg, S4C.prepare


def run():
    t0 = time.time()
    meta, maps = J.load_wm811k(J.find_public(J.PUBLIC_DATA_DIR, ["LSWMD.pkl"])); meta = meta.reset_index(drop=True)
    d = J.make_lotbench(meta, maps, SEED, n_lots=20000); d.ctx_cols = []
    if MW > 0:
        S3.recentre(d, MW)
    lots = d.lots; tt = pd.to_datetime(lots.time); day = (tt - tt.min()).dt.days.values
    lots["period"] = np.minimum(day // C, NP - 1).astype(int) + 1
    exist = ~(lots.scenario.isin(["F5", "F6"]).values & (day < 180))
    y = d.ybin; per = lots.period.values; eta = lots.eta.values; sc = lots.scenario.values
    key = hashlib.sha1(open(S4.__file__, "rb").read().split(b"def triggers")[0] + open(S3.__file__, "rb").read().split(b"def triggers")[0]).hexdigest()[:10]
    tag = "" if C == 30 else f"_c{C}"
    cache = {}
    def getb(p):
        if p not in cache:
            f = os.path.join(HERE, "private", "cache_build", f"v4_s{SEED}_mw{MW}_rw{RW}{tag}_p{p}_{key}.pkl")
            if os.path.exists(f):
                M = pickle.load(open(f, "rb"))
            else:
                tb = time.time(); M = S4.build(d, exist, np.where(exist & (per <= p))[0], SEED, day)
                os.makedirs(os.path.dirname(f), exist_ok=True); pickle.dump(M, open(f, "wb"))
                print("build up to period", p, round(time.time() - tb), "s", flush=True)
            cache[p] = (M, prepare(M, y, exist, per, day, p))
            for q in [q for q in cache if q != p]:
                del cache[q]                                     # keep memory flat: only the active build
        return cache[p]
    M, P = getb(WARM); builds = 1; sus = set(); cnt = {}; trig_log = []
    hold = np.zeros(len(y), bool); byrule = np.zeros(len(y), bool); scored = np.zeros(len(y), bool)
    for p in range(WARM + 1, NP + 1):
        idx = np.where(exist & (per == p))[0]; idx = idx[np.argsort(tt.values[idx], kind="stable")]; scored[idx] = True
        for i in idx:
            regk = [k for k in M["K"][i] if k in M["reg"] and not off(k, sus)]
            s_now = M["s"][i]
            if sus:
                m0, _ = mem_score(M["K"][i], P["lift"], set()); m1, _ = mem_score(M["K"][i], P["lift"], sus)
                L = (lambda v: float(lg(np.array([v, 0.0, 1.0]))[0])) if P["logit"] else (lambda v: v)
                s_now = M["s"][i] + P["w"] * (L(m1) - L(m0))
            if s_now > P["tf"] or regk:
                hold[i] = True; byrule[i] = bool(regk)
                drv = set(regk); mk = mem_score(M["K"][i], P["lift"], sus)
                if s_now > P["tf"] and mk[1] is not None and mk[0] > 0:
                    drv.add(mk[1])
                for k in drv:
                    a, n = cnt.get(k, (0, 0)); cnt[k] = (a + int(y[i]), n + 1); a, n = cnt[k]
                    if n >= NMIN and binom.cdf(a, n, RMIN) < PSUS:
                        sus.add(k)
        Mx = dict(M); hx = M["h4"].copy(); hx[idx] = hold[idx]; Mx["h4"] = hx; Mx["hx"] = hx
        T, _ = S4.triggers(Mx, d, idx)
        if p < NP and T:
            M, P = getb(p); builds += 1; sus = set(); cnt = {}
        trig_log.append({"period": p, "start_day": int((p - 1) * C), "triggers": [t[:60] for t in T]})
        print(f"C{C} p{p}", "esc", int((~hold[idx] & (y[idx] == 1)).sum()), "FP", int((hold[idx] & (y[idx] == 0)).sum()),
              [t[:30] for t in T], round(time.time() - t0), "s", flush=True)

    def tot(mask):
        h = hold[mask]; yy = y[mask]
        t = {"lots": int(mask.sum()), "escapes": int((~h & (yy == 1)).sum()), "strong": int((~h & (yy == 1) & (eta[mask] >= 0.2)).sum()),
             "FP": int((h & (yy == 0)).sum()), "N": int((yy == 0).sum())}
        t["by_fault"] = {f: int((~h & (sc[mask] == f)).sum()) for f in ("F1", "F2", "F3", "F4", "F5", "F6")}
        t["F4+F5"] = t["by_fault"]["F4"] + t["by_fault"]["F5"]; t["overkill"] = round(t["FP"] / max(1, t["N"]), 4)
        return t
    delay = {}
    for f in ("F4", "F5"):
        m = exist & (sc == f) & scored
        d0 = int(day[m].min()); r = m & byrule
        dreg = int((per[r].min() - 1) * C) if r.any() else None
        before = m & (day < dreg) if dreg is not None else m
        delay[f] = {"lots": int(m.sum()), "first_day": d0, "registered_day": dreg,
                    "delay_days": None if dreg is None else dreg - d0,
                    "lots_before": int(before.sum()), "escaped_before": int((before & ~hold).sum()),
                    "escaped_after": int((m & ~before & ~hold).sum())}
    res = {"setup": {"cycle_days": C, "periods": NP, "warm": WARM, "seed": SEED, "far": FAR, "rw": RW, "mw": MW},
           "builds": builds, "scored": tot(scored & exist), "days90": tot(scored & exist & (day >= 90)), "delay": delay,
           "periods": trig_log}
    print("RESULT", json.dumps({k: res[k] for k in ("builds", "scored", "days90", "delay")}), flush=True)
    json.dump(res, open(os.path.join(HERE, "out", f"cycle_c{C}_seed{SEED}.json"), "w"), indent=1)


if __name__ == "__main__":
    run()
