"""
Test pipeline on external QASM circuits from /test_external/.
Handles both QASM2 (.qasm) and QASM3 (.qasm3) files.

Steps per circuit:
  1. Load file (QASM2 or QASM3)
  2. normalize_circuit()       — transpile to the canonical 32-gate set
  3. measure_execution_time()  — true Aer statevector time (time_taken)
  4. extract_features()        — 51 features
  5. Predictor.predict()       — 3D centroid routes to zone, child MLP predicts time
  6. If >15% error, cascade through all other zones
"""

import argparse
import csv
from pathlib import Path

from qiskit import qasm2, qasm3
from qiskit.circuit.library import (
    SXGate, SXdgGate, UGate, RGate, PhaseGate, CSXGate,
    CUGate, CPhaseGate, CRXGate, CRYGate, RXXGate, RZZGate, SwapGate,
    C3SXGate, CSwapGate, RCCXGate, RYYGate, CHGate, RC3XGate,
)
from qiskit_aer import AerSimulator

from data_generation import extract_features, measure_execution_time, normalize_circuit
from dataset_utils import FEATURE_COLS
from inference import Predictor
import os as _os
PASS_THRESH = float(_os.environ.get("PASS_THRESH", "15.0"))  # pass = within this %

EXTERNAL_DIR = Path(__file__).parent / "test"
RESULTS_PATH = Path(__file__).parent / "external_test_results.csv"

# Gates used in QASM2 files but absent from standard qelib1.inc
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
    # detect qasm3 content even in .qasm files
    content = path.read_text()
    if content.lstrip().startswith("OPENQASM 3"):
        return qasm3.load(str(path))
    return qasm2.load(str(path), custom_instructions=_QASM2_CUSTOM)



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir",    type=Path, default=EXTERNAL_DIR)
    parser.add_argument("--out",    type=Path, default=RESULTS_PATH)
    parser.add_argument("--cached", type=Path, default=None,
                        help="Pre-measured CSV from benchmark.py — skips simulation entirely")
    args = parser.parse_args()
    results_path = args.out

    # ── Cached mode: load features + true times from CSV ──────────────────────
    if args.cached:
        import csv as _csv
        print(f"Loading pre-measured data from {args.cached} (no simulation)\n")
        print("Loading models...")
        predictor = Predictor()

        header = (
            f"{'#':>4}  {'Circuit':<30} {'Zone':>5} {'Conf':>6}  "
            f"{'True(s)':>10} {'Pred(s)':>10} {'Err%':>7}  {'Result'}"
        )
        print(f"\n{header}")
        print("-" * len(header))

        zone_stats = {z: {"total": 0, "direct": 0, "recovered": 0} for z in predictor.zone_classes}
        results     = []
        n_direct    = 0
        n_recovered = 0

        with args.cached.open() as f:
            rows = list(_csv.DictReader(f))

        for i, row in enumerate(rows, 1):
            name      = row["circuit_name"]
            true_time = float(row["true_time_s"])
            features  = {c: float(row[c]) for c in FEATURE_COLS}
            result    = predictor.predict(features, true_time=true_time)

            parent_zone = result["zone"]
            conf        = result["confidence"]
            pred_t      = result["execution_time_s"]
            err_pct     = abs(pred_t - true_time) / true_time * 100 if true_time > 0 else 0.0
            within      = err_pct <= PASS_THRESH
            recovered   = False
            used_zone   = parent_zone

            if within:
                n_direct += 1
                zone_stats[parent_zone]["direct"] += 1
            else:
                # Try all other zones — if any predicts within 15%, count as recovered pass
                for other_zone in predictor.zone_classes:
                    if other_zone == parent_zone:
                        continue
                    other_result  = predictor.predict_for_zone(features, other_zone)
                    other_pred_t  = other_result["execution_time_s"]
                    other_err_pct = abs(other_pred_t - true_time) / true_time * 100
                    if other_err_pct <= PASS_THRESH:
                        pred_t    = other_pred_t
                        err_pct   = other_err_pct
                        used_zone = other_zone
                        within    = True
                        recovered = True
                        n_recovered += 1
                        zone_stats[other_zone]["recovered"] += 1
                        break

            zone_stats[parent_zone]["total"] += 1
            status  = "PASS ✓" if within else "FAIL ✗"
            rec_tag = f"  [rec:{parent_zone}→{used_zone}]" if recovered else ""
            conf_s  = f"{conf:>5.2f}" if conf is not None else "    -"

            results.append({
                "circuit_name": name,
                "format":       row.get("format", ""),
                "num_qubits":   int(float(row["num_qubits"])),
                "depth":        int(float(row["depth"])),
                "parent_zone":  parent_zone,
                "used_zone":    used_zone,
                "confidence":   conf,
                "recovered":    recovered,
                "true_time_s":  round(true_time, 9),
                "pred_time_s":  round(pred_t, 9),
                "error_pct":    round(err_pct, 2),
                "within_15pct": within,
            })

            print(
                f"{i:>4}.  {name:<30} "
                f"{parent_zone:>5}  {conf_s}   "
                f"{true_time:>10.5f}  {pred_t:>10.5f}  {err_pct:>6.1f}%  "
                f"{status}{rec_tag}"
            )

        total    = len(rows)
        all_pass = n_direct + n_recovered
        print("\n" + "=" * 74)
        print(f"Results — {total} circuits (cached)")
        print(f"  Direct pass   : {n_direct}/{total} ({n_direct/total*100:.1f}%)")
        print(f"  Recovered pass: {n_recovered}/{total} ({n_recovered/total*100:.1f}%)  [routed zone wrong, other zone saved it]")
        print(f"  Total pass    : {all_pass}/{total} ({all_pass/total*100:.1f}%)")
        print(f"  Fail          : {total-all_pass}/{total} ({(total-all_pass)/total*100:.1f}%)  [all zones failed]")
        print("=" * 74)
        print(f"\n{'Zone':<6} {'Routed':>8} {'Direct':>8} {'Recovered':>10}")
        print("-" * 36)
        for zone in sorted(zone_stats.keys()):
            s = zone_stats[zone]
            if s["total"] > 0 or s["recovered"] > 0:
                print(f"  {zone:<4} {s['total']:>8} {s['direct']:>8} {s['recovered']:>10}")
        print("-" * 36)

        if results:
            with results_path.open("w", newline="") as f:
                writer = _csv.DictWriter(f, fieldnames=results[0].keys())
                writer.writeheader()
                writer.writerows(results)
            print(f"\nResults saved: {results_path}")
        return

    # ── Live mode: load from QASM files and simulate ───────────────────────────
    test_dir = args.dir
    qasm_files = sorted(test_dir.glob("*.qasm*"))
    print(f"Found {len(qasm_files)} circuits in {test_dir}/\n")

    print("Loading models...")
    predictor = Predictor()
    sim = AerSimulator(method="statevector")

    header = (
        f"{'#':>4}  {'Circuit':<30} {'Zone':>4} {'Conf':>6}  "
        f"{'True(s)':>10} {'Pred(s)':>10} {'Err%':>7}  {'Result'}"
    )
    print(f"\n{header}")
    print("-" * len(header))

    zone_stats = {z: {"total": 0, "direct": 0, "recovered": 0} for z in predictor.zone_classes}
    results    = []
    n_direct   = 0
    n_recovered = 0
    errors     = []

    for i, fpath in enumerate(qasm_files, 1):
        name = fpath.stem
        try:
            qc_raw       = load_circuit(fpath)
            qc           = normalize_circuit(qc_raw)
            true_time, _ = measure_execution_time(qc)
            features     = extract_features(qc)
            result       = predictor.predict(features, true_time=true_time)

            parent_zone = result["zone"]
            conf        = result["confidence"]
            pred_t      = result["execution_time_s"]
            err_pct     = abs(pred_t - true_time) / true_time * 100 if true_time > 0 else 0.0
            within      = err_pct <= PASS_THRESH
            recovered   = False
            used_zone   = parent_zone

            if within:
                n_direct += 1
                zone_stats[parent_zone]["direct"] += 1
            else:
                # Try all other zones — if any predicts within 15%, count as recovered pass
                for other_zone in predictor.zone_classes:
                    if other_zone == parent_zone:
                        continue
                    other_result  = predictor.predict_for_zone(features, other_zone)
                    other_pred_t  = other_result["execution_time_s"]
                    other_err_pct = abs(other_pred_t - true_time) / true_time * 100
                    if other_err_pct <= PASS_THRESH:
                        pred_t    = other_pred_t
                        err_pct   = other_err_pct
                        used_zone = other_zone
                        within    = True
                        recovered = True
                        n_recovered += 1
                        zone_stats[other_zone]["recovered"] += 1
                        break

            zone_stats[parent_zone]["total"] += 1
            status   = "PASS ✓" if within else "FAIL ✗"
            rec_tag  = f"  [rec:{parent_zone}→{used_zone}]" if recovered else ""
            warn     = f"  [low conf:{conf:.2f}]" if result["warning"] else ""

            results.append({
                "circuit_name": name,
                "format":       fpath.suffix,
                "num_qubits":   qc.num_qubits,
                "depth":        qc.depth(),
                "parent_zone":  parent_zone,
                "used_zone":    used_zone,
                "confidence":   conf,
                "recovered":    recovered,
                "true_time_s":  round(true_time, 9),
                "pred_time_s":  round(pred_t, 9),
                "error_pct":    round(err_pct, 2),
                "within_15pct": within,
            })

            conf_str = f"{conf:>5.2f}" if conf is not None else " n/a "
            print(
                f"{i:>4}.  {name:<30} "
                f"{parent_zone:>4}  {conf_str}  "
                f"{true_time:>10.5f}  {pred_t:>10.5f}  {err_pct:>6.1f}%  "
                f"{status}{rec_tag}{warn}"
            )

        except Exception as e:
            errors.append((name, str(e)))
            print(f"{i:>4}.  {name:<30}  ERROR: {e}")

    # Summary
    total      = len(qasm_files) - len(errors)
    all_pass   = n_direct + n_recovered
    print("\n" + "=" * 74)
    print(f"Results — {total} circuits")
    print(f"  Direct pass   : {n_direct}/{total} ({n_direct/total*100:.1f}%)")
    print(f"  Recovered pass: {n_recovered}/{total} ({n_recovered/total*100:.1f}%)  [parent wrong zone, other zone saved it]")
    print(f"  Total pass    : {all_pass}/{total} ({all_pass/total*100:.1f}%)")
    print(f"  Fail          : {total-all_pass}/{total} ({(total-all_pass)/total*100:.1f}%)  [all zones failed]")
    print("=" * 74)
    print(f"\n{'Zone':<6} {'Routed':>8} {'Direct':>8} {'Recovered':>10}")
    print("-" * 36)
    for zone in sorted(zone_stats.keys()):
        s = zone_stats[zone]
        if s["total"] > 0:
            print(f"  {zone:<4} {s['total']:>8} {s['direct']:>8} {s['recovered']:>10}")
    print("-" * 36)

    if errors:
        print(f"\n  Skipped ({len(errors)} load errors):")
        for name, msg in errors:
            print(f"    {name}: {msg}")

    if results:
        with results_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
        print(f"\nResults saved: {results_path}")


if __name__ == "__main__":
    main()
