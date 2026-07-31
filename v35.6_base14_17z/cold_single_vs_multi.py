"""3-cold-start single-thread vs multithread, same circuit. Each run = fresh process
(spawn) => truly cold, no warmup. Mean of 3. This matches the v34.x cold-mean method."""
import sys, glob, os
import numpy as np
import multiprocessing as mp
from qiskit import qasm3, transpile
from qiskit_aer import AerSimulator


def _cold_run(qasm_path, threads, q):
    qc = qasm3.load(qasm_path)
    kw = dict(method="statevector", max_parallel_experiments=1)
    if threads:
        kw["max_parallel_threads"] = threads
    sim = AerSimulator(**kw)
    qc.measure_all()
    tc = transpile(qc, sim, optimization_level=0)
    q.put(sim.run(tc, shots=1).result().results[0].time_taken)


def cold_mean(qasm_path, threads, runs=3):
    ctx = mp.get_context("spawn")
    ts = []
    for _ in range(runs):
        q = ctx.Queue()
        p = ctx.Process(target=_cold_run, args=(qasm_path, threads, q))
        p.start(); p.join()
        ts.append(q.get())
    return float(np.mean(ts)) * 1000


if __name__ == "__main__":
    picks = []
    for tag in ["_8q_", "_15q_", "_18q_", "_20q_", "_24q_"]:
        f = [p for p in sorted(glob.glob("circuits/*.qasm")) if tag in p]
        if f: picks.append(f[0])
    print(f'{"circuit":32} {"1-thread cold(ms)":>18} {"multi cold(ms)":>16} {"speedup":>8}', flush=True)
    print("-" * 76, flush=True)
    for f in picks:
        t1 = cold_mean(f, 1); tm = cold_mean(f, 0)
        print(f"{os.path.basename(f):32} {t1:>18.2f} {tm:>16.2f} {t1/tm:>7.2f}x", flush=True)
