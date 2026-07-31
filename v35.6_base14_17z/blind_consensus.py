"""Blind consensus evaluation (NO true time, NO cascade-with-truth).
For each circuit: run ALL zone models. Keep predictions that fall inside that zone's
own training time-range (self-consistency). Take the MEDIAN of survivors as the answer.
Compare to single-route blind. Report within-10% and within-15%."""
import csv, sys
import numpy as np
from collections import defaultdict
from inference import Predictor
from dataset_utils import FEATURE_COLS

pred = Predictor()
Z = defaultdict(list)
for r in csv.DictReader(open("dataset_children.csv")):
    Z[r["zone"]].append(float(r["execution_time"]))
zrange = {z: (min(v), max(v)) for z, v in Z.items()}
zones = list(zrange.keys())
MLO, MHI = 0.8, 1.25  # accept predictions within [min*0.8, max*1.25] of a zone's range

def evaluate(path):
    rows = list(csv.DictReader(open(path)))
    R = {"single": {10: 0, 15: 0}, "consensus": {10: 0, 15: 0}}
    n = 0; surv = []
    for r in rows:
        feat = {c: float(r[c]) for c in FEATURE_COLS}; tt = float(r["true_time_s"])
        if tt <= 0: continue
        n += 1
        ps = pred.predict(feat)["execution_time_s"]                  # blind single-route
        preds = {z: pred.predict_for_zone(feat, z)["execution_time_s"] for z in zones}
        keep = [p for z, p in preds.items() if zrange[z][0]*MLO <= p <= zrange[z][1]*MHI]
        surv.append(len(keep))
        pc = float(np.median(keep)) if keep else ps                  # consensus (median of in-range)
        for t in (10, 15):
            if abs(ps-tt)/tt*100 <= t: R["single"][t] += 1
            if abs(pc-tt)/tt*100 <= t: R["consensus"][t] += 1
    return R, n, np.mean(surv)

print(f"{'set':12} {'n':>4} | {'single 15%':>10} {'consensus 15%':>13} | {'single 10%':>10} {'consensus 10%':>13} | surv")
for name, path in [("External","test_premeasured_full.csv"),
                   ("QAOA p1-12","qaoa_p1-12_premeasured.csv"),
                   ("VQE-HEA","vqe_hea_premeasured.csv")]:
    R, n, sv = evaluate(path)
    def pc(d,t): return f"{100*d[t]/n:.1f}%"
    print(f"{name:12} {n:>4} | {pc(R['single'],15):>10} {pc(R['consensus'],15):>13} | "
          f"{pc(R['single'],10):>10} {pc(R['consensus'],10):>13} | {sv:.1f}")
