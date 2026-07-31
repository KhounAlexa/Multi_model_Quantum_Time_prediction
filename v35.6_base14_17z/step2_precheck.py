"""Pre-check (no retraining): do candidate LOCALITY features raise within-zone
feature->time R²? If yes for the weak zones, they're worth adding. Samples per zone for speed."""
import csv, random
import numpy as np
from pathlib import Path
from collections import defaultdict
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score
import re
from dataset_utils import FEATURE_COLS

CIRC = Path("../v34.3_support_25qubit/circuits")
SAMPLE = 200
random.seed(0)
_QPAT = re.compile(r"q\[(\d+)\]")

def locality(path):
    # fast text parse: a 2-qubit gate line has exactly two q[N] refs
    d = []
    with open(path) as f:
        for line in f:
            if line.startswith(("measure","barrier","reset","gate","//","OPENQASM","include","qubit","bit")):
                continue
            idx = _QPAT.findall(line)
            if len(idx) == 2:
                d.append(abs(int(idx[0]) - int(idx[1])))
    if not d: return [0.0, 0.0, 0.0]
    d = np.array(d)
    return [float(d.mean()), float(d.max()), float((d == 1).mean())]  # avg_dist, max_dist, local_frac

rows = list(csv.DictReader(open("dataset_children.csv")))
byzone = defaultdict(list)
for r in rows: byzone[r["zone"]].append(r)

print("extracting locality features (sampled)...")
data = {}  # zone -> (X_base, X_new, y)
for z, rs in byzone.items():
    samp = rs if len(rs) <= SAMPLE else random.sample(rs, SAMPLE)
    Xb, Xn, y = [], [], []
    for r in samp:
        p = CIRC / r["circuit_name"]
        try: loc = locality(p)
        except Exception: continue
        Xb.append([float(r[c]) for c in FEATURE_COLS])
        Xn.append([float(r[c]) for c in FEATURE_COLS] + loc)
        y.append(np.log(float(r["execution_time"])))
    if len(y) >= 20:
        data[z] = (np.array(Xb), np.array(Xn), np.array(y))

def r2(X, y): return cross_val_score(Ridge(alpha=1.0), X, y, cv=3, scoring="r2").mean()

print(f"\n{'zone':5} {'n':>4} {'R2 base':>8} {'R2 +loc':>8} {'gain':>7}")
gains = []
for z in sorted(data, key=lambda x: int(x[1:])):
    Xb, Xn, y = data[z]
    rb, rn = r2(Xb, y), r2(Xn, y)
    gains.append((z, rb, rn-rb))
    print(f"{z:5} {len(y):>4} {rb:>8.3f} {rn:>8.3f} {rn-rb:>+7.3f}")
weak = [g for g in gains if g[1] < 0.85]
print(f"\nweak zones (base R2<0.85): {len(weak)}")
if weak:
    print(f"  avg R2 gain on weak zones: {np.mean([g[2] for g in weak]):+.3f}")
print(f"avg R2 gain (all zones): {np.mean([g[2] for g in gains]):+.3f}")
