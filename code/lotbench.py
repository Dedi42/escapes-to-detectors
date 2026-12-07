"""LotBench-811K: lot-level benchmark built on the public WM-811K wafer maps (extracted public part)."""
import glob, os, sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PUBLIC_DATA_DIR = os.environ.get("LOTBENCH_DATA", "data")   # folder that holds LSWMD.pkl (searched recursively)


ETA_LEVELS = [0.05, 0.1, 0.2, 0.3]


WMLOT_K = 3


WMLOT_MIN_W = 20


S_MAX = 25        # slot per lot


ETAS = list(ETA_LEVELS)


LOG = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


class LotData:
    """One collection of lots. lots: 1 row per lot; W: 1 row per wafer (sorted by li, slot).
    lots columns: lot (alias), y (0 = normal, 1..D = type), tool, time, month, ctx..., subset_same, split, ...
    W columns   : li (lot index), slot (1..25), chamber (global id), pm, features..., key_<group>_<level>, wbad, map_i
    route       : dict rt_tool [L,K] (step number), rt_id [L,K] (tool per step), rt_feat [L,K,F], rt_mask [L,K]"""

    def __init__(self, name, lots, W, groups, keys, ctx_cols, types, maps=None, route=None, mapfeat=None, notes=None):
        self.name, self.lots, self.groups, self.keys, self.ctx_cols, self.types = name, lots.reset_index(drop=True), groups, keys, ctx_cols, types
        W = W.copy(); W["slot"] = pd.to_numeric(W["slot"], errors="coerce")
        n0 = len(W)
        W = W[(W["slot"] >= 1) & (W["slot"] <= S_MAX)].copy(); W["slot"] = W["slot"].astype(int)
        W = W.drop_duplicates(["li", "slot"])
        if len(W) < n0:
            print(f"   [{name}] {n0 - len(W)} wafer rows dropped (slot outside 1-{S_MAX} or duplicate slot within a lot)")
        W = W.sort_values(["li", "slot"]).reset_index(drop=True)
        self.W, self.maps, self.route, self.mapfeat, self.notes = W, maps, route, mapfeat, dict(notes or {})
        if len(W) < n0:
            self.notes["wafers_dropped_slot"] = int(n0 - len(W))
        self.feats = [f for g in groups.values() for f in g]
        self.off = np.zeros(len(self.lots) + 1, int)
        cnt = W.groupby("li").size().reindex(range(len(self.lots)), fill_value=0).values
        self.off[1:] = np.cumsum(cnt)
        ch = W["chamber"].astype(str)
        self.ch_vocab = {c: i + 1 for i, c in enumerate(sorted(ch.unique()))}
        self.W["ch_id"] = ch.map(self.ch_vocab).astype(int)
        self.W["ch_loc"] = self.W.groupby("li")["ch_id"].transform(lambda s: pd.factorize(s)[0])
        self.ctx_vocab = {c: {v: i + 1 for i, v in enumerate(sorted(self.lots[c].astype(str).unique()))} for c in ctx_cols}
        self.ctx_all = list(ctx_cols)

    @property
    def y(self):
        return self.lots["y"].values.astype(int)

    @property
    def ybin(self):
        return (self.lots["y"].values > 0).astype(int)

    def rows(self, i):
        return slice(self.off[i], self.off[i + 1])


def _as_lotdata(d):
    return None if d is None else LotData(**d)


NR, NT = 16, 32          # polar map: 16 rings x 32 angles


_POLAR_CACHE = {}


def polar_index(h, w):
    k = (h, w)
    if k not in _POLAR_CACHE:
        yy, xx = np.mgrid[0:h, 0:w]
        cy, cx = (h - 1) / 2, (w - 1) / 2
        r = np.sqrt(((yy - cy) / (h / 2)) ** 2 + ((xx - cx) / (w / 2)) ** 2)
        th = (np.arctan2(yy - cy, xx - cx) + np.pi) / (2 * np.pi)
        ri = np.clip((r * NR).astype(int), 0, NR - 1); ti = np.clip((th * NT).astype(int), 0, NT - 1)
        _POLAR_CACHE[k] = (ri * NT + ti).ravel()
    return _POLAR_CACHE[k]


def to_polar(m):
    """WM-811K map (0 = no die, 1 = pass, 2 = fail) -> failing fraction per polar cell [16, 32]."""
    m = np.asarray(m)
    idx = polar_index(*m.shape)
    die = (m.ravel() > 0).astype(float); fail = (m.ravel() == 2).astype(float)
    nd = np.bincount(idx, die, NR * NT); nf = np.bincount(idx, fail, NR * NT)
    return (nf / np.maximum(nd, 1)).reshape(NR, NT).astype(np.float32)


def load_wm811k(path):
    import pandas as _pd
    sys.modules.setdefault("pandas.indexes", _pd.core.indexes)
    df = pd.read_pickle(path)
    def ft(v):
        try:
            v = np.asarray(v).ravel()
            return str(v[0]) if len(v) else None
        except Exception:
            return None
    out = pd.DataFrame({"lot": df["lotName"].astype(str), "slot": pd.to_numeric(df["waferIndex"], errors="coerce").astype(int),
                        "die": pd.to_numeric(df["dieSize"], errors="coerce"), "ftype": df["failureType"].map(ft)})
    out["ftype"] = out["ftype"].where(out["ftype"].isin(["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Random", "Scratch", "none"]))
    return out, df["waferMap"].values


def find_public(folder, names):
    """Return the first file (recursive search) that has one of the given names."""
    if not folder or not os.path.isdir(folder):
        return None
    for n in names:
        c = sorted(glob.glob(os.path.join(folder, "**", n), recursive=True), key=len)
        if c:
            return c[0]
    return None


def map_feats(P):
    """Hand-crafted map features for the baselines: ring profile (16) + failing fraction (1)."""
    P = np.asarray(P, np.float32)
    return np.concatenate([P.mean(-1), P.mean((-1, -2))[..., None]], -1)


SCEN = ["F1", "F2", "F3", "F4", "F5", "F6"]


PATTERN = {"F1": 1, "F2": 3, "F3": 2, "F4": 0, "F5": 0, "F6": 3}     # 0 whole lot, 1 chamber alternation, 2 trend, 3 local


def make_lotbench(meta, maps, seed, n_lots=20000, frac=0.08, J=20, K=8, polar_cache=None):
    """LotBench-811K (Table 4): host = WM-811K lot with >= 20 wafers; simulated process context; F1-F6 injected."""
    rng = np.random.default_rng(seed)
    cnt = meta.groupby("lot").size()
    hosts = cnt[cnt >= 20].index.values
    hosts = rng.permutation(hosts)[:min(n_lots, len(hosts))]
    split = np.array(["train"] * len(hosts), dtype=object)
    n = len(hosts); split[int(.70 * n):int(.85 * n)] = "cal"; split[int(.85 * n):] = "test"
    dsz = meta.groupby("lot")["die"].median()
    qs = np.quantile(dsz.loc[hosts], [.2, .4, .6, .8])
    mu = rng.normal(0, 1, (4, 3, J)); sig = rng.uniform(.5, 1.5, J); a_s = rng.normal(0, 1, J); d_r = rng.normal(0, .5, J)
    t_win = 150.0; k_star = 3; b_star = 0
    gidx = meta.groupby("lot").indices
    # defect templates per split and die-size group
    lab = meta[meta["ftype"].notna() & (meta["ftype"] != "none")]
    host_split = dict(zip(hosts, split))
    lab = lab[lab["lot"].isin(host_split)]
    lab_split = {s: lab[lab["lot"].map(host_split) == s] for s in ("train", "cal", "test")}
    def polar(i):
        if polar_cache is not None:
            return polar_cache[i]
        return to_polar(maps[i])
    abn = rng.random(n) < frac
    scen = np.where(abn, rng.integers(0, 6, n), -1)
    lots, Wrows, P = [], [], []
    rt_tool = np.zeros((n, K), int); rt_id = np.zeros((n, K), int); rt_feat = np.zeros((n, K, 3), np.float32)
    for li, h in enumerate(hosts):
        ii = gidx[h]; sub = meta.iloc[ii].sort_values("slot")
        ii = sub.index.values; slots = sub["slot"].values.clip(1, 25)
        _, uq = np.unique(slots, return_index=True); ii, slots = ii[uq], slots[uq]
        prod = int(np.searchsorted(qs, dsz.loc[h])); tool = int(rng.integers(0, 4)); kk = 2 if tool < 2 else 3
        t = float(rng.uniform(0, 365)); pm_lot = float(rng.uniform(0, 2000))
        recipe = prod * 3 + int(rng.integers(0, 3)); batch = int(rng.integers(0, 40))
        steps = rng.integers(0, 3, K)
        sc = SCEN[scen[li]] if scen[li] >= 0 else "N"; eta = float(rng.choice(ETAS)) if sc != "N" else 0.0
        if sc == "F2":
            pm_lot = float(rng.uniform(0, 200))
        if sc == "F4":
            t = float(rng.uniform(t_win, t_win + 60)); steps[k_star] = 0
        elif t_win <= t <= t_win + 60 and steps[k_star] == 0:
            steps[k_star] = int(rng.integers(1, 3))
        if sc == "F5":
            batch = b_star
        elif batch == b_star:
            batch = int(rng.integers(1, 40))
        order = np.arange(len(ii)); ch = (slots - 1) % kk; pmw = pm_lot + order
        x = mu[tool, ch] + a_s * np.exp(-pmw / 150)[:, None] + d_r * (t / 365) + rng.normal(0, 1, (len(ii), J)) * sig * .3
        Pw = np.stack([polar(i) for i in ii]).astype(np.float32)
        w_out = np.zeros(len(ii)); aff = np.zeros(len(ii), bool); fj = rng.choice(J, 5, replace=False); tch = -1
        if sc == "F1":
            c = int(rng.choice(np.unique(ch))); aff = ch == c; x[np.ix_(aff, fj)] += eta * 3 * sig[fj]; w_out[aff] = eta; tch = tool * 3 + c
        elif sc == "F2":
            na = 1 + int(round(4 * eta)); aff = order < na; dec = np.exp(-order / 2.0)
            x[:, fj] += (eta * 3 * sig[fj])[None, :] * (dec * aff)[:, None]; w_out = eta * dec * aff; tch = tool * 3 + int(ch[0])
        elif sc == "F3":
            r = order / max(1, len(ii) - 1); x[:, fj] += (eta * 3 * sig[fj])[None, :] * r[:, None]; w_out = eta * r; aff = r >= .5
        elif sc in ("F4", "F5"):
            w_out[:] = eta * (.6 if sc == "F4" else .4); aff[:] = True
        elif sc == "F6":
            na = int(rng.integers(1, 4)); pick = rng.choice(len(ii), na, replace=False); aff[pick] = True
            x[np.ix_(aff, fj)] += eta * 4 * sig[fj]; w_out[aff] = eta; tch = tool * 3 + int(ch[pick[0]])
        if sc != "N":
            L_ = lab_split[split[li]]; cand = L_[(L_["die"] <= np.r_[qs, np.inf][prod]) & (L_["die"] > np.r_[-np.inf, qs][prod])]
            cand = cand if len(cand) else L_
            tmpl = polar(int(rng.choice(cand.index.values))) if len(cand) else np.ones((NR, NT), np.float32) * .3
            Pw = np.clip(Pw + w_out[:, None, None] * tmpl[None], 0, 1)
        q = rng.lognormal(0, .5, K); pmk = rng.uniform(0, 2000, K); dur = rng.normal(1, .1, K)
        rt_tool[li] = np.arange(K); rt_id[li] = np.arange(K) * 3 + steps; rt_feat[li] = np.stack([np.log1p(q), pmk / 2000, dur], 1)
        base = len(P)
        P.append(Pw)
        for j in range(len(ii)):
            Wrows.append([li, int(slots[j]), f"{tool}|{int(ch[j])}", float(pmw[j]), float(aff[j]), base + j, str(tool)] + list(x[j]))
        lots.append({"lot": f"H{li:05d}", "y": (SCEN.index(sc) + 1) if sc != "N" else 0, "scenario": sc, "eta": eta,
                     "tool": f"V{tool}", "rot": kk, "product": prod, "recipe": recipe, "batch": batch, "week": int(t // 7),
                     "time": pd.Timestamp("2025-01-01") + pd.Timedelta(days=t), "split": split[li],
                     "pattern": PATTERN.get(sc, -1), "true_ch": f"{tool}|{tch - tool * 3}" if tch >= 0 else "",
                     "true_step": k_star if sc == "F4" else -1, "subset_same": True, "host": h})
    P = np.concatenate(P).astype(np.float16)
    fcols = [f"FDC:{j:02d}" for j in range(J)]
    W = pd.DataFrame(Wrows, columns=["li", "slot", "chamber", "pm", "wbad", "map_i", "tool"] + fcols)
    W["key_FDC_0"] = W["chamber"] + "|" + W["li"].map(lambda i: str(lots[i]["recipe"])); W["key_FDC_1"] = W["chamber"]
    L = pd.DataFrame(lots); L["month"] = L["time"].dt.to_period("M").astype(str)
    route = {"rt_tool": rt_tool, "rt_id": rt_id, "rt_feat": rt_feat, "rt_mask": np.ones((n, K), bool)}
    return LotData("lotbench", L, W, {"FDC": fcols}, {"FDC": ["key_FDC_0", "key_FDC_1"]}, ["product", "recipe", "batch", "week"],
                   SCEN, maps=P, route=route, mapfeat=map_feats(P), notes={"lot": n, "abnormal": int(abn.sum()), "seed": seed, "etas": list(ETAS)})


def crn(data, ref_lots, use=True, min_n=20):
    """Chamber-relative normalization (Eq. 2): robust z against wafers of NORMAL lots in the training fold, per key
    tool|chamber|recipe (falling back to tool|chamber and then to global if the reference has < min_n wafers).
    use=False (ablation): one global reference per feature."""
    W = data.W
    ref = W["li"].isin(set(ref_lots)).values
    out = []
    for g, fs in data.groups.items():
        X = W[fs].values.astype(np.float64)
        gmed = np.nanmedian(X[ref], 0); gsd = np.nanstd(X[ref], 0) + 1e-6
        if not use:
            mad = np.nanmedian(np.abs(X[ref] - gmed), 0)
            Z = (X - gmed) / np.where(mad > 0, 1.4826 * mad, gsd)
        else:
            Z = np.full_like(X, np.nan); done = np.zeros(len(W), bool)
            for k in data.keys[g] + [None]:
                kv = np.zeros(len(W), int) if k is None else pd.factorize(W[k].astype(str))[0]
                df = pd.DataFrame(X[ref]); kr = kv[ref]
                med = df.groupby(kr).median()
                cnt = df.groupby(kr).count().min(1)
                dev = (df - med.reindex(kr).values).abs()
                mad = dev.groupby(kr).median()
                okk = cnt.index[cnt >= (min_n if k is not None else 1)]
                rows = (~done) & np.isin(kv, okk)
                if rows.any():
                    m_ = med.reindex(kv[rows]).values; d_ = mad.reindex(kv[rows]).values
                    den = np.where(d_ > 0, 1.4826 * d_, gsd[None, :])
                    Z[rows] = (X[rows] - m_) / den
                    done |= rows
        out.append(np.clip(Z, -20, 20))
    Zall = np.hstack(out).astype(np.float32)
    data.obs = ~np.isnan(Zall)                      # features that were actually measured per wafer
    return np.nan_to_num(Zall, nan=0.0)


def lot_summary(data, Xn, with_ctx=True, ctx_only=False, extra=None):
    """Lot summary features (B3, B5, B6): mean/std/min/max of x̃, chamber deviation, mean |x̃|, map features, route, context."""
    L = len(data.lots); W = data.W; li = W["li"].values; parts, names = [], []
    if not ctx_only:
        df = pd.DataFrame(Xn); df["li"] = li
        g = df.groupby("li")
        for fn in ("mean", "std", "min", "max"):
            v = getattr(g, fn)().reindex(range(L)).fillna(0).values; parts.append(v); names += [f"{fn}_{j}" for j in range(Xn.shape[1])]
        a = pd.DataFrame({"li": li, "ch": W["ch_id"].values, "a": np.abs(Xn).mean(1)})
        chm = a.groupby(["li", "ch"])["a"].mean()
        parts.append(np.c_[chm.groupby(level=0).max().reindex(range(L)).fillna(0).values,
                           a.groupby("li")["a"].mean().reindex(range(L)).fillna(0).values,
                           a.groupby("li")["a"].max().reindex(range(L)).fillna(0).values,
                           W.groupby("li").size().reindex(range(L)).fillna(0).values])
        names += ["chamber_absz", "mean_absz", "max_absz", "n_wafer"]
        if data.mapfeat is not None:
            mf = pd.DataFrame(data.mapfeat[W["map_i"].values].astype(np.float32)); mf["li"] = li
            for fn in ("mean", "max"):
                parts.append(getattr(mf.groupby("li"), fn)().reindex(range(L)).fillna(0).values); names += [f"map{fn}_{j}" for j in range(17)]
        if data.route is not None:
            R = data.route
            parts.append(R["rt_feat"].reshape(L, -1)); names += [f"rt{k}" for k in range(R["rt_feat"].reshape(L, -1).shape[1])]
            oh = np.zeros((L, int(R["rt_id"].max()) + 1)); oh[np.arange(L)[:, None], R["rt_id"]] = 1
            parts.append(oh); names += [f"tool{k}" for k in range(oh.shape[1])]
    if with_ctx or ctx_only:
        for c in data.ctx_cols:
            d = pd.get_dummies(data.lots[c].astype(str), prefix=c).astype(float)
            parts.append(d.values); names += list(d.columns)
    if extra is not None:
        parts.append(extra); names += [f"extra{j}" for j in range(extra.shape[1])]
    return np.hstack(parts).astype(np.float32), names


def lot_arrays(data, Xn, Xp):
    """Dense arrays [L, 25, ...] per fold (slot = position)."""
    L = len(data.lots); J = Xn.shape[1]; W = data.W
    li = W["li"].values; sl = W["slot"].values.astype(int) - 1
    A = {"x": np.zeros((L, S_MAX, J), np.float32), "xp": np.zeros((L, S_MAX, J), np.float32),
         "m": np.zeros((L, S_MAX), bool), "ch": np.zeros((L, S_MAX), np.int64), "cl": np.zeros((L, S_MAX), np.int64),
         "pm": np.zeros((L, S_MAX), np.float32), "wbad": np.full((L, S_MAX), np.nan, np.float32),
         "mi": np.full((L, S_MAX), -1, np.int64)}
    A["x"][li, sl] = Xn; A["xp"][li, sl] = Xp; A["m"][li, sl] = True
    A["ch"][li, sl] = W["ch_id"].values; A["cl"][li, sl] = W["ch_loc"].values
    A["pm"][li, sl] = np.log1p(np.maximum(W["pm"].values.astype(float), 0)) / 8.0
    A["wbad"][li, sl] = W["wbad"].values.astype(np.float32)
    if "map_i" in W:
        A["mi"][li, sl] = W["map_i"].values
    A["ctx"] = np.stack([data.lots[c].astype(str).map(data.ctx_vocab[c]).fillna(0).astype(np.int64).values for c in data.ctx_cols], 1) \
        if data.ctx_cols else np.zeros((L, 0), np.int64)
    A["y"] = data.y.astype(np.int64); A["pat"] = data.lots["pattern"].values.astype(np.int64) if "pattern" in data.lots else np.full(L, -1, np.int64)
    if data.route is not None:
        for k, v in data.route.items():
            A[k] = v
    if data.mapfeat is not None:
        mf = np.zeros((L, S_MAX, 17), np.float32); mf[li, sl] = data.mapfeat[W["map_i"].values]; A["mf"] = mf
    return A


def split_train(tr, yb, seed, cal_frac=0.15, va_frac=0.10):
    rng = np.random.default_rng(seed); tr = np.asarray(tr)
    nrm = tr[yb[tr] == 0]; nc = max(10, int(round(cal_frac * len(nrm)))) if len(nrm) > 30 else max(3, len(nrm) // 5)
    cal = rng.choice(nrm, nc, replace=False); fit = np.setdiff1d(tr, cal)
    va = np.array([], int)
    if (yb[fit] == 1).sum() >= 8:
        fit, va = train_test_split(fit, test_size=va_frac, stratify=yb[fit], random_state=seed)
    return np.asarray(fit), np.asarray(va), cal


def make_wmlot(meta, maps):
    g = meta.groupby("lot")
    full = g["ftype"].apply(lambda s: bool(s.notna().all())); n = g["slot"].apply(lambda s: int(((s >= 1) & (s <= S_MAX)).sum()))
    ok = full.index[full.values & (n.values >= WMLOT_MIN_W)]
    sub = meta[meta["lot"].isin(set(ok)) & (meta["slot"] >= 1) & (meta["slot"] <= S_MAX)].sort_values(["lot", "slot"])
    sub = sub[~sub.duplicated(["lot", "slot"])].copy()
    log(f"   [wmlot] {len(ok)} fully labelled lots with >= {WMLOT_MIN_W} wafers; converting {len(sub)} maps to polar ...")
    P = np.stack([to_polar(maps[i]) for i in sub.index]).astype(np.float16)
    mf = map_feats(P); sub["map_i"] = np.arange(len(sub)); sub["wbad"] = (sub["ftype"] != "none").astype(float)
    names = sorted(sub["lot"].unique()); li = {l: k for k, l in enumerate(names)}
    dsz = sub.groupby("lot")["die"].median().reindex(names)
    qs = np.nanquantile(dsz.values, [.2, .4, .6, .8])
    def dom(s):
        s = s[s != "none"]
        return s.value_counts().index[0] if len(s) else "none"
    lots = pd.DataFrame({"lot": names, "nbad": sub.groupby("lot")["wbad"].sum().reindex(names).values,
                         "n": sub.groupby("lot").size().reindex(names).values,
                         "dominant": sub.groupby("lot")["ftype"].apply(dom).reindex(names).values,
                         "product": np.searchsorted(qs, dsz.values).astype(int)})
    lots["y"] = (lots["nbad"] >= WMLOT_K).astype(int); lots["tool"] = "T"; lots["subset_same"] = True
    lots["time"] = pd.NaT; lots["month"] = "NA"
    fcols = [f"MAP:{j:02d}" for j in range(mf.shape[1])]
    W = pd.DataFrame(mf, columns=fcols)
    W["li"] = sub["lot"].map(li).values; W["slot"] = sub["slot"].values; W["chamber"] = "C0"; W["pm"] = 0.0
    W["wbad"] = sub["wbad"].values; W["map_i"] = sub["map_i"].values
    W["key_MAP_0"] = W["li"].map(dict(enumerate(lots["product"].astype(str)))); W["key_MAP_1"] = "all"
    notes = {"lot": int(len(lots)), "abnormal_(>=%d_patterned)" % WMLOT_K: int(lots.y.sum()), "wafer": int(len(W)),
             "patterned_wafers": int(W.wbad.sum()), "mixed_lots": int(((lots.nbad > 0) & (lots.nbad < lots.n)).sum()),
             "dominant_pattern_abnormal_lots": lots.loc[lots.y == 1, "dominant"].value_counts().to_dict()}
    d = LotData("wmlot", lots, W, {"MAP": fcols}, {"MAP": ["key_MAP_0", "key_MAP_1"]}, [], ["defect-pattern lot"],
                maps=P, mapfeat=mf, notes=notes)
    d.ftype_w = sub["ftype"].values                     # per-wafer pattern label (in map_i order), for pretraining the map encoder
    return d


def subset_data(data, mask):
    keep = np.where(mask)[0]; mp = {o: n for n, o in enumerate(keep)}
    lots = data.lots.iloc[keep].reset_index(drop=True)
    W = data.W[data.W["li"].isin(keep)].copy(); W["li"] = W["li"].map(mp)
    W = W.drop(columns=["ch_id", "ch_loc"])
    d = LotData(data.name, lots, W, data.groups, data.keys, getattr(data, "ctx_all", data.ctx_cols), data.types, maps=data.maps,
                route=None if data.route is None else {k: v[keep] for k, v in data.route.items()}, mapfeat=data.mapfeat, notes=data.notes)
    d.ctx_cols = list(data.ctx_cols)
    return d


