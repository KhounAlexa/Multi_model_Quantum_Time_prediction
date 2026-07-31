"""Generate 21-25q EXTERNAL test circuits (held-out), same 6 types as the existing
external set (dense/sparse/random/layered/geometric/unified). QASM only — timing is
done by premeasure.py (multithread cold-mean, matching v34.6 training).
"""
import sys, random
from pathlib import Path
sys.path.insert(0, ".")
from data_generation import (
    random_circuit, random_circuit_sparse, random_circuit_random,
    random_circuit_layered, random_circuit_geometric, random_circuit_unified,
    _save_circuit_qasm,
)

OUT = Path("test_ext_21_25q"); OUT.mkdir(exist_ok=True)
TYPES = {
    "dense":     random_circuit,
    "sparse":    random_circuit_sparse,
    "random":    random_circuit_random,
    "layered":   random_circuit_layered,
    "geometric": random_circuit_geometric,
    "unified":   random_circuit_unified,
}
PER_TYPE   = 2          # per type, per qubit count -> 6*2=12 per qubit, 60 total over 21-25q
DEPTH_RANGE = (2, 600)
rng = random.Random(20259999)   # distinct seed (held-out from train/test)

idx = 0
for nq in range(21, 26):
    for ctype, fn in TYPES.items():
        for _ in range(PER_TYPE):
            random.seed(rng.randint(0, 2**31))
            nd = rng.randint(*DEPTH_RANGE)
            qc = fn(nq, nd)
            _save_circuit_qasm(qc, OUT, f"test_{ctype}_{idx:04d}_{nq}q_{nd}d")
            idx += 1
print(f"generated {idx} circuits (21-25q, {PER_TYPE}/type/qubit) in {OUT}/")
