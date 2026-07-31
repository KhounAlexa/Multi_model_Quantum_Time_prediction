"""
Dataset preparation — K-means zones (default K=16, no TQ zone).

Pipeline:
  1. Run K-means on (log_time, num_qubits, depth), StandardScaled
  2. Sort clusters by mean log(time) → T1=fastest, TK=slowest
  3. Save zone_boundaries.json
  4. Save dataset_children.csv, dataset_parent.csv

Usage:
    python v34/prepare_dataset.py --input v34/dataset_raw.csv --out v34
"""

import argparse
import csv
import json
import logging
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from dataset_utils import FEATURE_COLS

TIMING_RUNS = 3
N_CLUSTERS  = 32   # v35.0: K=32 — best config (tighter zones lift external + QAOA together)


def _setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("prepare_dataset")
    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter("%(asctime)s  %(levelname)-8s  %(message)s", datefmt="%H:%M:%S")
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--k",     type=int, default=N_CLUSTERS)
    parser.add_argument("--max-span", type=float, default=0.0,
                        help="If >0, recursively split any zone wider than this span (x) until all <= it")
    parser.add_argument("--min-split", type=int, default=120,
                        help="don't split a zone if either half would drop below this many circuits")
    parser.add_argument("--equal-span", type=float, default=0.0,
                        help="If >1, use equal-width time bands of this span (x) each instead of K-means")
    parser.add_argument("--out",   type=Path, default=Path(__file__).parent)
    args = parser.parse_args()

    out_dir  = args.out
    logs_dir = out_dir / "logs"
    out_dir.mkdir(exist_ok=True)

    log = _setup_logger(logs_dir / "prepare_dataset.log")
    log.info("=" * 60)
    log.info(f"Dataset prep — K-means K={args.k}, no TQ zone")
    log.info(f"  Input : {args.input}")
    log.info(f"  K     : {args.k}")
    log.info(f"  Output: {out_dir}")
    log.info("=" * 60)

    with args.input.open() as f:
        rows = list(csv.DictReader(f))
    log.info(f"Loaded {len(rows)} circuits")

    times   = np.array([float(r["execution_time"]) for r in rows])
    nqubits = np.array([float(r["num_qubits"])     for r in rows])
    depths  = np.array([float(r["depth"])          for r in rows])

    X_raw  = np.column_stack([np.log(times), nqubits, depths])
    scaler = StandardScaler()
    X      = scaler.fit_transform(X_raw)

    if args.equal_span and args.equal_span > 1.0:
        # EQUAL-SPAN bands: tile the log-time axis into bands each exactly `equal_span`x wide.
        # zone1=[t,Ft], zone2=[Ft,F^2 t], ... -> few wide zones (e.g. 25x -> ~4-5 bands).
        logt = np.log(times); lo = logt.min()
        labels = np.floor((logt - lo) / np.log(args.equal_span)).astype(int)
        log.info(f"Equal-span bands: {args.equal_span}x each -> {len(np.unique(labels))} bands")
    else:
        km     = KMeans(n_clusters=args.k, random_state=42, n_init=10)
        labels = km.fit_predict(X)

    # --max-span: recursively split any zone wider than max_span (sub-K-means K=2) until all
    # zones are <= max_span. ONLY touches zones that exceed the cap; tight low zones untouched.
    if args.max_span and args.max_span > 0:
        MIN_SPLIT = args.min_split  # don't split if a half would fall below this (avoid thin zones)
        next_lbl = int(labels.max()) + 1
        changed = True
        while changed:
            changed = False
            for lbl in np.unique(labels):
                m  = labels == lbl
                zt = times[m]
                if zt.min() > 0 and zt.max()/zt.min() > args.max_span and m.sum() >= 2*MIN_SPLIT:
                    idx = np.where(m)[0]
                    sub = KMeans(n_clusters=2, random_state=42, n_init=10).fit_predict(X[idx])
                    labels[idx[sub == 1]] = next_lbl
                    next_lbl += 1
                    changed = True
        log.info(f"After max-span={args.max_span}x split: {len(np.unique(labels))} zones (from K={args.k})")

    uniq    = np.unique(labels)
    K_final = len(uniq)
    mean_log_time = np.array([np.log(times)[labels == u].mean() for u in uniq])
    order   = np.argsort(mean_log_time)
    remap   = {int(uniq[o]): new for new, o in enumerate(order)}
    labels  = np.array([remap[l] for l in labels])
    zone_names     = [f"T{i+1}" for i in range(K_final)]
    sorted_centers = np.array([X[labels == i].mean(axis=0) for i in range(K_final)])

    log.info(f"Zones (K={args.k}, max_span={args.max_span} → {K_final} final zones):")
    for i in range(K_final):
        mask = labels == i
        zt   = times[mask]
        nq_z = nqubits[mask]
        d_z  = depths[mask]
        span = zt.max() / zt.min() if zt.min() > 0 else 0
        log.info(
            f"  T{i+1}: {zt.min()*1000:.3f}ms – {zt.max()*1000:.3f}ms  span={span:.1f}x  "
            f"nq={int(nq_z.min())}-{int(nq_z.max())}  "
            f"depth={int(d_z.min())}-{int(d_z.max())}  count={mask.sum()}"
        )

    for i, r in enumerate(rows):
        r["zone"] = f"T{labels[i]+1}"

    counts = {z: sum(1 for r in rows if r["zone"] == z) for z in zone_names}
    log.info(f"Zone counts: {counts}")

    (out_dir / "zone_boundaries.json").write_text(json.dumps({
        "zone_names":     zone_names,
        "method":         f"kmeans_log_time_nq_depth_k{args.k}_maxspan{args.max_span}",
        "k":              K_final,
        "kmeans_centers": sorted_centers.tolist(),
        "scaler_mean":    scaler.mean_.tolist(),
        "scaler_scale":   scaler.scale_.tolist(),
    }, indent=2))
    log.info(f"Saved: {out_dir / 'zone_boundaries.json'}")

    timing_cols = [f"time_run_{i+1}" for i in range(TIMING_RUNS)]
    fieldnames  = FEATURE_COLS + ["execution_time"] + timing_cols + ["zone", "circuit_name"]

    for fname in ("dataset_children.csv", "dataset_parent.csv"):
        path = out_dir / fname
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        log.info(f"Saved: {path}  ({len(rows)} rows)")

    log.info("=" * 60)
    log.info(f"Done — {len(rows)} circuits across {args.k} zones (T1-T{args.k})")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
