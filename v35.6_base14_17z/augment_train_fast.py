"""Fast parallel nd_blocks augment for training CSV.
Skips normalize (proven no-op for nd_blocks on canonical generator output) and
parallelizes load+extract across cores. Verifies total_gates matches stored values.
"""
import sys
from pathlib import Path
from multiprocessing import Pool
import pandas as pd
from qiskit import qasm3

sys.path.insert(0, str(Path(__file__).parent))
from data_generation import extract_features

CDIR = Path(__file__).parent / "circuits"


def work(name):
    p = CDIR / name
    if not p.exists():
        p = CDIR / (Path(name).stem + ".qasm")
    qc = qasm3.load(str(p))
    f = extract_features(qc)
    return name, f["nd_blocks"], int(f["total_gates"])


def main():
    df = pd.read_csv("dataset_raw.csv")
    names = df["circuit_name"].tolist()
    with Pool(10) as pool:
        results = pool.map(work, names, chunksize=50)
    nd = {n: b for n, b, _ in results}
    tg = {n: g for n, _, g in results}
    df["nd_blocks"] = df["circuit_name"].map(nd)
    mism = sum(1 for _, r in df.iterrows()
               if "total_gates" in df.columns and int(tg[r["circuit_name"]]) != int(r["total_gates"]))
    df.to_csv("dataset_raw.csv", index=False)
    print(f"Done: rows={len(df)} nulls={df.nd_blocks.isna().sum()} total_gates_mismatch={mism}")
    print(f"nd_blocks: min={df.nd_blocks.min()} max={df.nd_blocks.max()} mean={df.nd_blocks.mean():.1f}")


if __name__ == "__main__":
    main()
