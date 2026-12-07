"""Summaries for the two co-author analyses: loop on GB-W (11 seeds) and label-cycle sensitivity. Prints and writes CSVs
for the repository (benchmark numbers only)."""
import json, os, glob, csv
import numpy as np
from scipy.stats import t as tdist
HERE = os.path.dirname(os.path.abspath(__file__)); O = os.path.join(HERE, "out")
SEEDS = [73, 74, 77, 78, 79, 80, 81, 82, 83, 84, 85]
REPO = os.environ.get("REPO", "")


def ci(v):
    v = np.asarray(v, float); h = tdist.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return f"{v.mean():.1f} +- {h:.1f} [{v.min():g}-{v.max():g}]"


def trig(seed):
    f = glob.glob(os.path.join(O, f"stream_v4c_seed{seed}_*.json")); f = [x for x in f if "STATIC,TRIGGERED,PERIODIC" in x or x.endswith("_all.json")]
    R = json.load(open(sorted(f)[-1]))["TRIGGERED"]["total"]["H4C"]
    return R


rows = []; agg = {}
for s in SEEDS:
    f = os.path.join(O, f"loop_gbw_seed{s}.json")
    if not os.path.exists(f):
        continue
    L = json.load(open(f)); T = trig(s)
    for name, t in [("TRIGGERED", T), ("GB-W", L["GB-W"]["total"]), ("GB-W+T5", L["GB-W+T5"]["total"]), ("GB-W+T5+V", L["GB-W+T5+V"]["total"])]:
        fb = t["FN_by_fault"]
        r = {"seed": s, "variant": name, "escapes": t["FN"], "strong": t["FN_strong"], "F4+F5": fb["F4"] + fb["F5"],
             "F1-F3+F6": fb["F1"] + fb["F2"] + fb["F3"] + fb["F6"], "overkill_pct": round(100 * t["overkill"], 2)}
        rows.append(r); agg.setdefault(name, []).append(r)
print("seeds", sorted({r["seed"] for r in rows}))
for name, rr in agg.items():
    print(f"{name:10s}", " | ".join(f"{k} {ci([r[k] for r in rr])}" for k in ("escapes", "strong", "F4+F5", "F1-F3+F6", "overkill_pct")))
if "GB-W+T5+V" in agg:
    a = {r["seed"]: r for r in agg["TRIGGERED"]}; b = {r["seed"]: r for r in agg["GB-W+T5+V"]}; g = {r["seed"]: r for r in agg["GB-W"]}
    d = [b[s]["strong"] - a[s]["strong"] for s in b]; print("strong, GB-W+T5+V minus TRIGGERED per seed:", d, ci(d))
    dd = [b[s]["F4+F5"] - a[s]["F4+F5"] for s in b]; print("F4+F5 diff:", dd, ci(dd))
    red = [100 * (1 - b[s]["strong"] / g[s]["strong"]) for s in b]; print("loop on GB-W: strong reduction % vs GB-W", ci(red))
    do = [b[s]["overkill_pct"] - a[s]["overkill_pct"] for s in b]; print("overkill diff points:", ci(do))
if REPO:
    with open(os.path.join(REPO, "loop_on_gbw.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
# label cycle
cyc = []
for f in sorted(glob.glob(os.path.join(O, "cycle_c*_seed*.json"))):
    R = json.load(open(f)); c = R["setup"]["cycle_days"]; s = R["setup"]["seed"]
    for win in ("scored", "days90"):
        t = R[win]
        cyc.append({"cycle_days": c, "seed": s, "window": win, "builds": R["builds"], "escapes": t["escapes"], "strong": t["strong"],
                    "F4+F5": t["F4+F5"], "overkill_pct": round(100 * t["overkill"], 2),
                    "F4_delay_days": R["delay"]["F4"]["delay_days"], "F4_escaped_before": R["delay"]["F4"]["escaped_before"],
                    "F4_lots": R["delay"]["F4"]["lots"], "F4_escaped_after": R["delay"]["F4"]["escaped_after"],
                    "F5_delay_days": R["delay"]["F5"]["delay_days"], "F5_escaped_before": R["delay"]["F5"]["escaped_before"],
                    "F5_lots": R["delay"]["F5"]["lots"], "F5_escaped_after": R["delay"]["F5"]["escaped_after"]})
for r in cyc:
    print(r)
if REPO and cyc:
    with open(os.path.join(REPO, "label_cycle_sensitivity.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cyc[0])); w.writeheader(); w.writerows(cyc)
