"""
Quantum circuit dataset generator — v31.

Unified generator: one function, 5 strategies sampled per circuit:
  sparse     (35%) — 2-4 gate types, 10-35% qubits active
  medium     (25%) — 5-8 gate types, 30-70% qubits active
  dense      (10%) — 10+ gate types, 70-100% qubits active
  layered    (15%) — alternating rotation + random-2q entanglement
  cx_layered (15%) — alternating rotation + CX-only on ALL qubits

K=16 zones. 3D routing (log_time, nq, depth) at inference.
Timing: result.results[0].time_taken (pure C++ time, no Python overhead).

Usage:
  python v31/generate_dataset.py

Outputs:
  v31/dataset_raw.csv
  v31/circuits/*.qasm
  v31/logs/generate.log
"""

import argparse
import csv
import logging
import random
import time
from pathlib import Path

import numpy as np
from qiskit_aer import AerSimulator

from data_generation import (
    random_circuit_unified,
    normalize_circuit, extract_features,
    measure_execution_time, _save_circuit_qasm,
)
from dataset_utils import FEATURE_COLS

QUBIT_RANGE    = (1, 25)
DEPTH_RANGE    = (2, 600)
TIMING_RUNS    = 3
TOTAL_CIRCUITS = 18000
TOTAL_TEST     = 200
DEFAULT_OUT    = Path(__file__).parent

CIRCUIT_TYPES = {
    "unified": random_circuit_unified,
}


def _setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("generate_dataset")
    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter("%(asctime)s  %(levelname)-8s  %(message)s", datefmt="%H:%M:%S")
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


def resim_existing(out_dir: Path, log):
    """Re-simulate existing circuit files in out_dir/circuits/ using the new timing method."""
    from qiskit.qasm3 import load as qasm3_load

    circuit_dir = out_dir / "circuits"
    qasm_files  = sorted(circuit_dir.glob("*.qasm"))
    total       = len(qasm_files)
    log.info(f"Re-simulating {total} existing circuits from {circuit_dir}")

    timing_cols = [f"time_run_{i+1}" for i in range(TIMING_RUNS)]
    fieldnames  = FEATURE_COLS + ["execution_time"] + timing_cols + ["circuit_name", "ctype"]
    raw_path    = out_dir / "dataset_raw.csv"

    # Resume: skip circuits already in dataset_raw.csv
    already_done = set()
    if raw_path.exists():
        import pandas as _pd
        try:
            _df = _pd.read_csv(raw_path)
            already_done = set(_df["circuit_name"].tolist())
            log.info(f"Resuming — {len(already_done)} circuits already done")
        except Exception:
            already_done = set()

    done = len(already_done)
    skipped = 0
    t_start = time.perf_counter()

    with raw_path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if done == 0:
            writer.writeheader()

        for idx, qasm_path in enumerate(qasm_files):
            if qasm_path.name in already_done:
                continue

            # skip circuits outside qubit range
            import re as _re
            _m = _re.search(r'_(\d+)q_', qasm_path.name)
            if _m and int(_m.group(1)) > QUBIT_RANGE[1]:
                skipped += 1
                continue

            ctype = qasm_path.stem.split("_")[0]
            try:
                qc_raw = qasm3_load(str(qasm_path))
            except Exception as e:
                log.warning(f"LOAD ERROR {qasm_path.name}: {e} — skipping")
                skipped += 1
                continue

            qc = normalize_circuit(qc_raw)
            median_time, run_times = measure_execution_time(qc, runs=TIMING_RUNS)

            if median_time is None:
                log.warning(f"TIMEOUT {qasm_path.name} — skipping")
                skipped += 1
                continue

            features = extract_features(qc)
            writer.writerow({
                **features,
                "execution_time": round(median_time, 9),
                **{f"time_run_{j+1}": round(t, 9) for j, t in enumerate(run_times)},
                "circuit_name": qasm_path.name,
                "ctype": ctype,
            })
            done += 1

            if done % 100 == 0:
                elapsed = time.perf_counter() - t_start
                remaining = total - done - skipped
                rate = (done - len(already_done)) / elapsed if elapsed > 0 else 1
                eta  = remaining / rate if rate > 0 else 0
                log.info(f"  {done}/{total}  skipped={skipped}  elapsed={elapsed:.0f}s  ETA={eta:.0f}s")

    elapsed = time.perf_counter() - t_start
    log.info(f"Resim done: {done} saved, {skipped} skipped in {elapsed:.0f}s  →  {raw_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--total", type=int, default=TOTAL_CIRCUITS)
    parser.add_argument("--seed",  type=int, default=42)
    parser.add_argument("--out",   type=Path, default=DEFAULT_OUT)
    parser.add_argument("--resim", action="store_true",
                        help="Re-simulate existing circuits instead of generating new ones")
    args = parser.parse_args()

    out_dir     = args.out
    circuit_dir = out_dir / "circuits"
    test_dir    = out_dir / "test"
    logs_dir    = out_dir / "logs"

    total   = args.total
    n_types = len(CIRCUIT_TYPES)
    n_each  = total // n_types

    out_dir.mkdir(exist_ok=True)
    circuit_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    log = _setup_logger(logs_dir / "generate.log")

    if args.resim:
        log.info("=" * 60)
        log.info("Re-simulation mode (--resim): timing existing circuits")
        log.info("=" * 60)
        resim_existing(out_dir, log)
        return

    log.info("=" * 60)
    log.info("Dataset generation started (v13)")
    log.info(f"Total circuits : {total}  ({n_each} x {n_types} types)")
    log.info(f"Qubit range    : {QUBIT_RANGE[0]}-{QUBIT_RANGE[1]}")
    log.info(f"Depth range    : {DEPTH_RANGE[0]}-{DEPTH_RANGE[1]}")
    log.info(f"Features       : {len(FEATURE_COLS)}")
    log.info(f"Timing runs    : {TIMING_RUNS}")
    log.info(f"Seed           : {args.seed}")
    log.info("=" * 60)

    master_rng = random.Random(args.seed)
    type_seeds = {ct: master_rng.randint(0, 2**31) for ct in CIRCUIT_TYPES}

    timing_cols = [f"time_run_{i+1}" for i in range(TIMING_RUNS)]
    fieldnames  = FEATURE_COLS + ["execution_time"] + timing_cols + ["circuit_name", "ctype"]

    raw_path = out_dir / "dataset_raw.csv"
    log.info("measure_execution_time: subprocess mode (measure_all + time_taken, timeout=180s)")

    total_start = time.perf_counter()
    global_idx  = 0

    with raw_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()

        for ctype, circuit_fn in CIRCUIT_TYPES.items():
            seed = type_seeds[ctype]
            rng  = random.Random(seed)
            t_start = time.perf_counter()
            log.info(f"[{ctype}] Starting -- {n_each} circuits, seed={seed}")

            saved = 0
            attempts = 0
            while saved < n_each:
                random.seed(rng.randint(0, 2**31))
                nq = rng.randint(*QUBIT_RANGE)
                nd = rng.randint(*DEPTH_RANGE)
                attempts += 1

                t0     = time.perf_counter()
                qc_raw = circuit_fn(nq, nd)
                median_time, run_times = measure_execution_time(qc_raw, runs=TIMING_RUNS)
                elapsed = time.perf_counter() - t0

                if median_time is None:
                    log.warning(f"[{ctype}] {nq}q/{nd}d timed out ({elapsed:.1f}s) — skipping")
                    continue

                qc       = normalize_circuit(qc_raw)
                features = extract_features(qc)

                circuit_name = f"{ctype}_{global_idx:05d}_{nq}q_{nd}d"
                _save_circuit_qasm(qc, circuit_dir, circuit_name)

                row = {
                    **features,
                    "execution_time": round(median_time, 9),
                    **{f"time_run_{j+1}": round(t, 9) for j, t in enumerate(run_times)},
                    "circuit_name": circuit_name + ".qasm",
                    "ctype": ctype,
                }
                writer.writerow(row)
                global_idx += 1
                saved += 1

                log.debug(
                    f"[{ctype}] {saved:>4}/{n_each}  {nq}q/{nd}d  "
                    f"time={median_time:.6f}s  elapsed={elapsed:.2f}s"
                )

                if (i + 1) % 100 == 0:
                    el   = time.perf_counter() - t_start
                    rate = (i + 1) / el
                    eta  = (n_each - i - 1) / rate if rate > 0 else 0
                    log.info(f"[{ctype}] {i+1}/{n_each} | elapsed={el:.1f}s | ETA={eta:.1f}s")

            el = time.perf_counter() - t_start
            log.info(f"[{ctype}] Done -- {n_each} in {el:.1f}s ({el/n_each:.2f}s/circuit)")

    # --- test circuits ---
    n_test_each = TOTAL_TEST // n_types
    log.info(f"Generating {TOTAL_TEST} test circuits ({n_test_each} x {n_types} types) → {test_dir}")
    test_rng  = random.Random(args.seed + 9999)
    test_path = out_dir / "test_raw.csv"
    test_idx  = 0
    with test_path.open("w", newline="") as tf:
        test_writer = csv.DictWriter(tf, fieldnames=fieldnames, extrasaction="ignore")
        test_writer.writeheader()
        for ctype, circuit_fn in CIRCUIT_TYPES.items():
            t_start = time.perf_counter()
            saved_test = 0
            while saved_test < n_test_each:
                random.seed(test_rng.randint(0, 2**31))
                nq = test_rng.randint(*QUBIT_RANGE)
                nd = test_rng.randint(*DEPTH_RANGE)
                qc_raw = circuit_fn(nq, nd)
                median_time, run_times = measure_execution_time(qc_raw, runs=TIMING_RUNS)
                if median_time is None:
                    log.warning(f"[test/{ctype}] {nq}q/{nd}d timed out — skipping")
                    continue
                qc       = normalize_circuit(qc_raw)
                features = extract_features(qc)
                circuit_name = f"test_{ctype}_{test_idx:04d}_{nq}q_{nd}d"
                _save_circuit_qasm(qc, test_dir, circuit_name)
                test_writer.writerow({
                    **features,
                    "execution_time": round(median_time, 9),
                    **{f"time_run_{j+1}": round(t, 9) for j, t in enumerate(run_times)},
                    "circuit_name": circuit_name + ".qasm",
                    "ctype": ctype,
                })
                test_idx += 1
                saved_test += 1
            el = time.perf_counter() - t_start
            log.info(f"[test/{ctype}] {n_test_each} circuits in {el:.1f}s")

    total_elapsed = time.perf_counter() - total_start
    log.info("=" * 60)
    log.info(f"Train circuits : {global_idx}  →  {raw_path}")
    log.info(f"Test circuits  : {test_idx}   →  {test_path}")
    log.info(f"Total time     : {total_elapsed:.1f}s")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
