"""
v34.2 — add the nd_blocks fusion-aware feature to existing CSVs WITHOUT re-simulation.

For each row, load its circuit, normalize, recompute features, and insert nd_blocks.
Labels (execution_time / true_time_s) are preserved untouched. Verifies total_gates
matches the stored value as a consistency check (recompute path == original path).

Usage:
  python augment_nd_blocks.py --csv dataset_raw.csv         --circuits circuits
  python augment_nd_blocks.py --csv test_premeasured.csv    --circuits test
  python augment_nd_blocks.py --csv qaoa_premeasured.csv    --circuits test/qaoa
"""
import argparse, sys
from pathlib import Path
import pandas as pd
from qiskit import qasm3
from qiskit import qasm2

sys.path.insert(0, str(Path(__file__).parent))
from data_generation import extract_features, normalize_circuit


def load_any(path: Path):
    txt = path.read_text()
    if "OPENQASM 3" in txt or path.suffix == ".qasm3":
        return qasm3.loads(txt)
    try:
        return qasm2.loads(txt)
    except Exception:
        return qasm3.loads(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, type=Path)
    ap.add_argument("--circuits", required=True, type=Path)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    cdir = args.circuits

    nd_vals = []
    mismatches = 0
    missing = 0
    for i, row in df.iterrows():
        name = row["circuit_name"]
        # find the file (name may or may not include extension)
        cand = cdir / name
        if not cand.exists():
            for ext in (".qasm", ".qasm3"):
                if (cdir / (name + ext)).exists():
                    cand = cdir / (name + ext); break
                if (cdir / (Path(name).stem + ext)).exists():
                    cand = cdir / (Path(name).stem + ext); break
        if not cand.exists():
            nd_vals.append(None); missing += 1; continue

        qc = normalize_circuit(load_any(cand))
        f  = extract_features(qc)
        nd_vals.append(f["nd_blocks"])
        # consistency check
        if "total_gates" in df.columns and abs(int(f["total_gates"]) - int(row["total_gates"])) > 0:
            mismatches += 1

        if (i + 1) % 2000 == 0:
            print(f"  {i+1}/{len(df)} processed")

    df["nd_blocks"] = nd_vals
    df.to_csv(args.csv, index=False)
    print(f"Done: {args.csv}  rows={len(df)}  missing={missing}  total_gates_mismatch={mismatches}")
    print(f"  nd_blocks: min={df.nd_blocks.min()} max={df.nd_blocks.max()} mean={df.nd_blocks.mean():.1f}")


if __name__ == "__main__":
    main()
