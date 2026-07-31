"""Pre-check: do PARALLELIZATION-aware features raise within-zone R²?
In statevector sim a gate on qubit k strides 2^k across the amplitude array, so the
*qubit indices* gates act on drive memory/parallel behavior — info NOT in gate counts.
Candidates: avg qubit index, fraction of touches on the top-3 qubits, index spread."""
import csv, random, re
import numpy as np
from pathlib import Path
from collections import defaultdict
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score
from dataset_utils import FEATURE_COLS

CIRC = Path("../v34.3_support_25qubit/circuits")
SAMPLE = 200
random.seed(0)
_QPAT = re.compile(r"q\[(\d+)\]")

def pfeats(path):
    idx = []
    with open(path) as f:
        for line in f:
            if line.startswith(("measure","barrier","reset","gate","//","OPENQASM","include","qubit","bit")):
                continue
            idx += [int(x) for x in _QPAT.findall(line)]
    if not idx: return [0.0, 0.0, 0.0]
    a = np.array(idx); n = a.max() + 1
    return [float(a.mean()), float((a >= n-3).mean()), float(a.std())]  # avg_idx, top3_frac, idx_std

rows = list(csv.DictReader(open("dataset_children.csv")))
byzone = defaultdict(list)
for r in rows: byzone[r["zone"]].append(r)

print("extracting parallelization features (sampled)...")
data = {}
for z, rs in byzone.items():
    samp = rs if len(rs) <= SAMPLE else random.sample(rs, SAMPLE)
    Xb, Xn, y = [], [], []
    for r in samp:
        try: pf = pfeats(CIRC / r["circuit_name"])
        except Exception: continue
        base = [float(r[c]) for c in FEATURE_COLS]
        Xb.append(base); Xn.append(base + pf); y.append(np.log(float(r["execution_time"])))
    if len(y) >= 20: data[z] = (np.array(Xb), np.array(Xn), np.array(y))

def r2(X, y): return cross_val_score(Ridge(alpha=1.0), X, y, cv=3, scoring="r2").mean()

print(f"\n{'zone':5} {'n':>4} {'R2 base':>8} {'R2 +par':>8} {'gain':>7}")
gains = []
for z in sorted(data, key=lambda x: int(x[1:])):
    Xb, Xn, y = data[z]
    rb, rn = r2(Xb, y), r2(Xn, y); gains.append((z, rb, rn-rb))
    print(f"{z:5} {len(y):>4} {rb:>8.3f} {rn:>8.3f} {rn-rb:>+7.3f}")
weak = [g for g in gains if g[1] < 0.5]
print(f"\nweakest zones (base R2<0.5): {[g[0] for g in weak]}")
if weak: print(f"  avg R2 gain on those: {np.mean([g[2] for g in weak]):+.3f}")
print(f"avg R2 gain (all): {np.mean([g[2] for g in gains]):+.3f}")
