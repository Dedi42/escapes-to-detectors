"""Apply the v4c confirmation endpoints Q1-Q5 (RAL/PROTOCOL_FMBU.md, section v4c) to seeds 73 and 74. Changes nothing."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ok_all = True
for seed in [int(x) for x in os.environ.get("SEEDS", "73,74").split(",")]:
    f = os.path.join(HERE, "out", f"stream_v4c_seed{seed}_" + os.environ.get("SUF", "STATIC,TRIGGERED,PERIODIC") + ".json")
    if not os.path.exists(f):
        print("seed", seed, "missing"); ok_all = False; continue
    R = json.load(open(f)); st, tr, pe = (R[s]["total"] for s in ("STATIC", "TRIGGERED", "PERIODIC"))
    c, h, s0, p0 = tr["H4C"], tr["H4"], st["H4C"], pe["H4C"]
    ff = lambda t: t["FN_by_fault"]["F5"] + t["FN_by_fault"]["F6"]
    Q = {"Q1 overkill <= 4.0%": (c["overkill"] <= 0.040, f"{100*c['overkill']:.2f}%"),
         "Q2 strong escapes <= 0.70 x STATIC": (c["FN_strong"] <= 0.70 * s0["FN_strong"], f"{c['FN_strong']} vs {s0['FN_strong']}"),
         "Q3 F5+F6 escapes <= 0.70 x STATIC": (ff(c) <= 0.70 * ff(s0), f"{ff(c)} vs {ff(s0)}"),
         "Q4 online verification no worse (overkill <= H4, strong <= H4 + 10)":
             (c["overkill"] <= h["overkill"] and c["FN_strong"] <= h["FN_strong"] + 10,
              f"overkill {100*c['overkill']:.2f}% vs {100*h['overkill']:.2f}%, strong {c['FN_strong']} vs {h['FN_strong']}"),
         "Q5 fewer builds than PERIODIC, strong <= 1.10 x PERIODIC + 5":
             (tr["builds"] < pe["builds"] and c["FN_strong"] <= 1.10 * p0["FN_strong"] + 5,
              f"builds {tr['builds']} vs {pe['builds']}, strong {c['FN_strong']} vs {p0['FN_strong']}")}
    for k, (ok, txt) in Q.items():
        print(f"seed {seed} | {k}: {'PASS' if ok else 'FAIL'} ({txt})"); ok_all &= ok
print("OVERALL:", "PASS" if ok_all else "FAIL")
