"""
Pre-measure a directory of QASM circuits and save results to CSV.
Used to avoid re-simulating on every test run.

Output CSV columns: circuit_name, format, num_qubits, depth, true_time_s, <FEATURE_COLS>

Usage:
  python v34/premeasure.py --dir v34/test            --out v34/test_premeasured.csv
  python v34/premeasure.py --dir v34/test/qaoa       --out v34/qaoa_premeasured.csv
"""

import argparse
import csv
import time
from pathlib import Path

from qiskit import qasm2, qasm3
from qiskit.circuit.library import (
    SXGate, SXdgGate, UGate, RGate, PhaseGate, CSXGate,
    CUGate, CPhaseGate, CRXGate, CRYGate, RXXGate, RZZGate, SwapGate,
    C3SXGate, CSwapGate, RCCXGate, RYYGate, CHGate, RC3XGate,
)

from data_generation import extract_features, measure_execution_time, normalize_circuit
from dataset_utils import FEATURE_COLS

_QASM2_CUSTOM = [
    qasm2.CustomInstruction("sx",      0, 1, SXGate,      builtin=True),
    qasm2.CustomInstruction("sxdg",    0, 1, SXdgGate,    builtin=True),
    qasm2.CustomInstruction("u",       3, 1, UGate,        builtin=True),
    qasm2.CustomInstruction("r",       2, 1, RGate,        builtin=True),
    qasm2.CustomInstruction("p",       1, 1, PhaseGate,    builtin=True),
    qasm2.CustomInstruction("ch",      0, 2, CHGate,       builtin=True),
    qasm2.CustomInstruction("csx",     0, 2, CSXGate,      builtin=True),
    qasm2.CustomInstruction("cu",      4, 2, CUGate,       builtin=True),
    qasm2.CustomInstruction("cp",      1, 2, CPhaseGate,   builtin=True),
    qasm2.CustomInstruction("crx",     1, 2, CRXGate,      builtin=True),
    qasm2.CustomInstruction("cry",     1, 2, CRYGate,      builtin=True),
    qasm2.CustomInstruction("rxx",     1, 2, RXXGate,      builtin=True),
    qasm2.CustomInstruction("ryy",     1, 2, RYYGate,      builtin=True),
    qasm2.CustomInstruction("rzz",     1, 2, RZZGate,      builtin=True),
    qasm2.CustomInstruction("swap",    0, 2, SwapGate,     builtin=True),
    qasm2.CustomInstruction("c3sqrtx", 0, 4, C3SXGate,    builtin=True),
    qasm2.CustomInstruction("c3sx",    0, 4, C3SXGate,    builtin=True),
    qasm2.CustomInstruction("cswap",   0, 3, CSwapGate,    builtin=True),
    qasm2.CustomInstruction("rccx",    0, 3, RCCXGate,     builtin=True),
    qasm2.CustomInstruction("rcccx",   0, 4, RC3XGate,     builtin=True),
]


def load_circuit(path: Path):
    if path.suffix == ".qasm3":
        try:
            return qasm3.load(str(path))
        except Exception:
            pass
    content = path.read_text()
    if content.lstrip().startswith("OPENQASM 3"):
        return qasm3.load(str(path))
    return qasm2.load(str(path), custom_instructions=_QASM2_CUSTOM)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=Path, required=True, help="Directory of QASM files")
    parser.add_argument("--out", type=Path, required=True, help="Output CSV path")
    args = parser.parse_args()

    qasm_files = sorted(args.dir.glob("*.qasm*"))
    total = len(qasm_files)
    print(f"Found {total} circuits in {args.dir}")

    fieldnames = ["circuit_name", "format", "num_qubits", "depth", "true_time_s"] + FEATURE_COLS

    # Resume: skip already done
    already_done = set()
    if args.out.exists():
        import pandas as _pd
        try:
            _df = _pd.read_csv(args.out)
            already_done = set(_df["circuit_name"].tolist())
            print(f"Resuming — {len(already_done)} already done")
        except Exception:
            pass

    done = len(already_done)
    skipped = 0
    errors = 0
    t_start = time.perf_counter()

    with args.out.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if done == 0:
            writer.writeheader()

        for idx, fpath in enumerate(qasm_files, 1):
            name = fpath.stem
            if name in already_done or fpath.name in already_done:
                continue

            try:
                qc_raw = load_circuit(fpath)
                qc = normalize_circuit(qc_raw)
            except Exception as e:
                print(f"  [{idx}/{total}] LOAD ERROR {fpath.name}: {e}")
                errors += 1
                continue

            true_time, _ = measure_execution_time(qc)
            if true_time is None:
                print(f"  [{idx}/{total}] TIMEOUT {fpath.name} — skipping")
                skipped += 1
                continue

            features = extract_features(qc)
            writer.writerow({
                "circuit_name": fpath.name,
                "format":       fpath.suffix,
                "num_qubits":   qc.num_qubits,
                "depth":        qc.depth(),
                "true_time_s":  round(true_time, 9),
                **features,
            })
            f.flush()
            done += 1

            elapsed = time.perf_counter() - t_start
            new_done = done - len(already_done)
            rate = new_done / elapsed if elapsed > 0 else 1
            remaining = total - idx
            eta = remaining / rate if rate > 0 else 0
            print(f"  [{idx}/{total}] {fpath.name}  {true_time*1000:.2f}ms  ETA={eta:.0f}s")

    elapsed = time.perf_counter() - t_start
    print(f"\nDone: {done} saved, {skipped} timeouts, {errors} errors in {elapsed:.0f}s → {args.out}")


if __name__ == "__main__":
    main()
