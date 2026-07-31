import time
import random
import numpy as np
from pathlib import Path
from multiprocessing import Process, Queue

from qiskit import QuantumCircuit, qasm3, transpile
from qiskit_aer import AerSimulator
from qiskit.circuit.library import (
    CXGate, CCXGate, CPhaseGate, CRXGate, CRYGate, CRZGate,
    CSwapGate, CSXGate, CUGate, CU3Gate, CYGate, CZGate,
    HGate, IGate, PhaseGate,
    RXGate, RXXGate, RYGate, RZGate, RZZGate,
    SGate, SdgGate, SwapGate, SXGate, SXdgGate,
    TGate, TdgGate, U2Gate, U3Gate, XGate, YGate, ZGate,
)

# (gate_class, n_params, n_qubits) — 32 canonical gates (same as qasm2_qasm3 best model)
GATE_REGISTRY = {
    # 1-qubit no params (11)
    'h':    (HGate,      0, 1),
    'id':   (IGate,      0, 1),
    's':    (SGate,      0, 1),
    'sdg':  (SdgGate,    0, 1),
    'sx':   (SXGate,     0, 1),
    'sxdg': (SXdgGate,   0, 1),
    't':    (TGate,      0, 1),
    'tdg':  (TdgGate,    0, 1),
    'x':    (XGate,      0, 1),
    'y':    (YGate,      0, 1),
    'z':    (ZGate,      0, 1),
    # 1-qubit 1-param (4)
    'p':    (PhaseGate,  1, 1),
    'rx':   (RXGate,     1, 1),
    'ry':   (RYGate,     1, 1),
    'rz':   (RZGate,     1, 1),
    # 1-qubit 2-param (1)
    'u2':   (U2Gate,     2, 1),
    # 1-qubit 3-param (1)
    'u3':   (U3Gate,     3, 1),
    # 2-qubit no params (5)
    'cx':   (CXGate,     0, 2),
    'cy':   (CYGate,     0, 2),
    'cz':   (CZGate,     0, 2),
    'csx':  (CSXGate,    0, 2),
    'swap': (SwapGate,   0, 2),
    # 2-qubit 1-param (6)
    'cp':   (CPhaseGate, 1, 2),
    'crx':  (CRXGate,    1, 2),
    'cry':  (CRYGate,    1, 2),
    'crz':  (CRZGate,    1, 2),
    'rxx':  (RXXGate,    1, 2),
    'rzz':  (RZZGate,    1, 2),
    # 2-qubit 3-param (1)
    'cu3':  (CU3Gate,    3, 2),
    # 2-qubit 4-param (1)
    'cu':   (CUGate,     4, 2),
    # 3-qubit no params (2)
    'ccx':  (CCXGate,    0, 3),
    'cswap': (CSwapGate, 0, 3),
}

CANONICAL_GATES = [
    'ccx', 'cp',  'crx', 'cry', 'crz',
    'cswap', 'csx', 'cu', 'cu3',
    'cx',  'cy',  'cz',
    'h',   'id',  'p',
    'rx',  'rxx', 'ry',  'rz',  'rzz',
    's',   'sdg', 'swap', 'sx', 'sxdg',
    't',   'tdg', 'u2',  'u3',
    'x',   'y',   'z',
]  # 32 gates — used for feature extraction and normalization

# Diagonal gates (in the computational basis) — phase-only, so they fuse into any
# ongoing block essentially for free. Used by the nd_blocks fusion-aware feature (v34.2).
_DIAGONAL_GATES = {'z', 's', 'sdg', 't', 'tdg', 'rz', 'p', 'id', 'cz', 'cp', 'crz', 'rzz'}

GENERATION_REGISTRY = GATE_REGISTRY  # all 32 gates

_GATE_WEIGHTS = {
    # 1-qubit no params
    'h':    4.0,  'x':    2.5,  't':    3.5,  'tdg':  3.5,
    's':    1.5,  'sdg':  1.5,  'y':    0.8,  'z':    0.8,
    'sx':   0.3,  'sxdg': 0.3,  'id':   0.1,
    # 1-qubit with params
    'rz':   3.5,  'rx':   2.0,  'ry':   1.5,  'p':    3.0,
    'u2':   0.5,  'u3':   1.0,
    # 2-qubit — cx strongly dominates
    'cx':   5.0,  'cz':   0.6,  'cy':   0.3,  'swap': 0.6,  'csx':  0.1,
    'cp':   0.8,  'crx':  0.4,  'cry':  0.4,  'crz':  0.8,
    'rxx':  0.3,  'rzz':  0.5,
    'cu3':  0.3,  'cu':   0.3,
    # 3-qubit
    'ccx':  1.0,  'cswap': 0.3,
}


_ROT_GATES   = [k for k, (_, _, nq) in GATE_REGISTRY.items() if nq == 1]
_ROT_WEIGHTS = [_GATE_WEIGHTS[k] for k in _ROT_GATES]
_ENT_GATES   = [k for k, (_, _, nq) in GATE_REGISTRY.items() if nq == 2]
_ENT_WEIGHTS = [_GATE_WEIGHTS[k] for k in _ENT_GATES]


def _place_layer(qc: QuantumCircuit, qubits: list) -> None:
    """Place random gates on the given qubit list, consuming all of them."""
    idx = 0
    while idx < len(qubits):
        remaining = len(qubits) - idx
        candidates = [(n, i) for n, i in GENERATION_REGISTRY.items() if i[2] <= remaining]
        if not candidates:
            break
        weights = [_GATE_WEIGHTS[n] for n, _ in candidates]
        (name, info), = random.choices(candidates, weights=weights, k=1)
        gate_cls, n_params, n_q = info
        params = [random.uniform(0, 2 * np.pi) for _ in range(n_params)]
        qc.append(gate_cls(*params), [qubits[idx + k] for k in range(n_q)])
        idx += n_q


# --- v5 original (dense only) — kept for reference ---
# def random_circuit(num_qubits: int, depth: int) -> QuantumCircuit:
#     qc = QuantumCircuit(num_qubits)
#     for _ in range(depth):
#         qubits_available = list(range(num_qubits))
#         random.shuffle(qubits_available)
#         idx = 0
#         while idx < len(qubits_available):
#             remaining = len(qubits_available) - idx
#             candidates = [(n, i) for n, i in GENERATION_REGISTRY.items() if i[2] <= remaining]
#             weights = [_GATE_WEIGHTS[n] for n, _ in candidates]
#             (name, info), = random.choices(candidates, weights=weights, k=1)
#             gate_cls, n_params, n_q = info
#             params = [random.uniform(0, 2 * np.pi) for _ in range(n_params)]
#             qargs = [qubits_available[idx + k] for k in range(n_q)]
#             qc.append(gate_cls(*params), qargs)
#             idx += n_q
#     return qc
# ------------------------------------------------------


def random_circuit(num_qubits: int, depth: int) -> QuantumCircuit:
    """Dense: every layer fills all qubits (same behaviour as v5)."""
    qc = QuantumCircuit(num_qubits)
    for _ in range(depth):
        qubits = list(range(num_qubits))
        random.shuffle(qubits)
        _place_layer(qc, qubits)
    return qc


def random_circuit_sparse(num_qubits: int, depth: int) -> QuantumCircuit:
    """Sparse: each layer activates only 10–35% of qubits, rest idle."""
    qc = QuantumCircuit(num_qubits)
    for _ in range(depth):
        n_active = max(1, int(num_qubits * random.uniform(0.10, 0.35)))
        qubits = random.sample(range(num_qubits), n_active)
        random.shuffle(qubits)
        _place_layer(qc, qubits)
    return qc


def random_circuit_random(num_qubits: int, depth: int) -> QuantumCircuit:
    """Random: each layer activates a random fraction (20–100%) of qubits."""
    qc = QuantumCircuit(num_qubits)
    for _ in range(depth):
        n_active = max(1, int(num_qubits * random.uniform(0.20, 1.00)))
        qubits = random.sample(range(num_qubits), n_active)
        random.shuffle(qubits)
        _place_layer(qc, qubits)
    return qc


def random_circuit_layered(num_qubits: int, depth: int) -> QuantumCircuit:
    """Layered: alternating rotation (single-qubit) and entanglement (2-qubit) layers."""
    qc = QuantumCircuit(num_qubits)
    for i in range(depth):
        if i % 2 == 0:
            # rotation layer — one random single-qubit gate per qubit
            for q in range(num_qubits):
                name = random.choices(_ROT_GATES, weights=_ROT_WEIGHTS, k=1)[0]
                gate_cls, n_params, _ = GATE_REGISTRY[name]
                params = [random.uniform(0, 2 * np.pi) for _ in range(n_params)]
                qc.append(gate_cls(*params), [q])
        else:
            # entanglement layer — random 2-qubit gates on shuffled pairs
            qubits = list(range(num_qubits))
            random.shuffle(qubits)
            for j in range(0, len(qubits) - 1, 2):
                name = random.choices(_ENT_GATES, weights=_ENT_WEIGHTS, k=1)[0]
                gate_cls, n_params, _ = GATE_REGISTRY[name]
                params = [random.uniform(0, 2 * np.pi) for _ in range(n_params)]
                qc.append(gate_cls(*params), [qubits[j], qubits[j + 1]])
    return qc


_CX_HEAVY_REGISTRY = {
    'h':  (HGate,  0, 1),
    'rx': (RXGate, 1, 1),
    'rz': (RZGate, 1, 1),
    'cx': (CXGate, 0, 2),
}
_CX_HEAVY_WEIGHTS = {'h': 2.0, 'rx': 3.0, 'rz': 3.0, 'cx': 5.0}


_QAOA_GATES = ['cx', 'rz', 'rx', 'h']


def random_circuit_geometric(num_qubits: int, depth: int) -> QuantumCircuit:
    """Geometric gate-set: picks 2–N gate types via geometric distribution (p_stop=0.3).
    100% random sparse — no QAOA bias.
    """
    eligible = [g for g, (_, _, nq) in GATE_REGISTRY.items() if nq <= num_qubits]
    n_types = 2
    while random.random() > 0.3 and n_types < len(eligible):
        n_types += 1
    active = random.sample(eligible, n_types)
    active_registry = {g: GATE_REGISTRY[g] for g in active}

    qc = QuantumCircuit(num_qubits)
    for _ in range(depth):
        n_active = max(1, int(num_qubits * random.uniform(0.20, 1.00)))
        qubits = random.sample(range(num_qubits), n_active)
        random.shuffle(qubits)
        idx = 0
        while idx < len(qubits):
            remaining = len(qubits) - idx
            candidates = [(n, info) for n, info in active_registry.items() if info[2] <= remaining]
            if not candidates:
                break
            weights = [_GATE_WEIGHTS[n] for n, _ in candidates]
            (name, info), = random.choices(candidates, weights=weights, k=1)
            gate_cls, n_params, n_q = info
            params = [random.uniform(0, 2 * np.pi) for _ in range(n_params)]
            qc.append(gate_cls(*params), [qubits[idx + k] for k in range(n_q)])
            idx += n_q
    return qc


def random_circuit_qaoa_like(num_qubits: int, depth: int) -> QuantumCircuit:
    """QAOA-like: always uses exactly {cx, rz, rx, h} — the QAOA gate set."""
    active = [g for g in _QAOA_GATES if GATE_REGISTRY[g][2] <= num_qubits]
    active_registry = {g: GATE_REGISTRY[g] for g in active}

    qc = QuantumCircuit(num_qubits)
    for _ in range(depth):
        n_active = max(1, int(num_qubits * random.uniform(0.20, 1.00)))
        qubits = random.sample(range(num_qubits), n_active)
        random.shuffle(qubits)
        idx = 0
        while idx < len(qubits):
            remaining = len(qubits) - idx
            candidates = [(n, info) for n, info in active_registry.items() if info[2] <= remaining]
            if not candidates:
                break
            weights = [_GATE_WEIGHTS[n] for n, _ in candidates]
            (name, info), = random.choices(candidates, weights=weights, k=1)
            gate_cls, n_params, n_q = info
            params = [random.uniform(0, 2 * np.pi) for _ in range(n_params)]
            qc.append(gate_cls(*params), [qubits[idx + k] for k in range(n_q)])
            idx += n_q
    return qc


def random_circuit_cx_heavy(num_qubits: int, depth: int) -> QuantumCircuit:
    """CX-heavy: only cx, h, rx, rz — matches QAOA-style gate distribution."""
    qc = QuantumCircuit(num_qubits)
    for _ in range(depth):
        n_active = max(1, int(num_qubits * random.uniform(0.20, 1.00)))
        qubits = random.sample(range(num_qubits), n_active)
        random.shuffle(qubits)
        idx = 0
        while idx < len(qubits):
            remaining = len(qubits) - idx
            candidates = [(n, info) for n, info in _CX_HEAVY_REGISTRY.items() if info[2] <= remaining]
            if not candidates:
                break
            w = [_CX_HEAVY_WEIGHTS[n] for n, _ in candidates]
            (name, info), = random.choices(candidates, weights=w, k=1)
            gate_cls, n_params, n_q = info
            params = [random.uniform(0, 2 * np.pi) for _ in range(n_params)]
            qc.append(gate_cls(*params), [qubits[idx + k] for k in range(n_q)])
            idx += n_q
    return qc


def normalize_circuit(qc: QuantumCircuit) -> QuantumCircuit:
    """Transpile any circuit to the canonical 32-gate set for consistent feature extraction.
    Call this BEFORE timing — both training data and test circuits are timed on the
    normalized circuit (normalize-before-measure, v13 fix).
    """
    return transpile(qc, basis_gates=CANONICAL_GATES, optimization_level=0)


_SIM_TIMEOUT = 900  # seconds per circuit (bumped from 180 for 21-25q)


def _sim_worker(qc: QuantumCircuit, result_q: Queue):
    """COLD-START worker (v34.6: MULTITHREAD): a freshly-spawned process runs the circuit
    exactly ONCE, with NO warmup, so the run pays the full cold cost (memory alloc, cache,
    OpenMP thread-pool spin-up) which time_taken includes. MULTITHREAD — no max_parallel_threads
    cap, so Aer uses all available cores. Machine is dedicated for this run, so there's no
    cross-job contention (Part A); the remaining variance is the structure-dependent parallel
    speedup (Part B). Returns the one cold time_taken (seconds)."""
    try:
        from qiskit import transpile as _tp
        from qiskit_aer import AerSimulator
        sim = AerSimulator(method="statevector",
                           max_parallel_experiments=1)  # no thread cap => all cores (multithread)
        qc_m = qc.copy()
        qc_m.measure_all()
        tc = _tp(qc_m, sim, optimization_level=0)
        r = sim.run(tc, shots=1).result()  # the single cold run — nothing warms it first
        result_q.put(float(r.results[0].time_taken))
    except Exception:
        result_q.put(None)


def measure_execution_time(qc: QuantumCircuit, simulator: AerSimulator = None, runs: int = 3):
    """COLD-START timing: each of the `runs` runs executes in its OWN fresh subprocess
    (no warmup, no simulator reuse), so every run is a true cold start. The next run can't
    start until the previous process has died, taking its warm state with it. Returns the
    MEAN of the `runs` cold times (matches the production protocol: 3 runs, average).
    (mean_time, [times]) or (None, []) on timeout/error.
    """
    times = []
    for _ in range(runs):
        q = Queue()
        p = Process(target=_sim_worker, args=(qc, q), daemon=True)
        p.start()
        p.join(_SIM_TIMEOUT)
        if p.is_alive():
            p.terminate()
            p.join()
            return None, []
        val = q.get_nowait() if not q.empty() else None
        if val is None:
            return None, []
        times.append(val)
    return float(np.mean(times)), times


def extract_features(qc: QuantumCircuit) -> dict:
    """Extract features from a circuit (9 basic + 11 topology + 32 per-gate counts = 50 used;
    also returns 32 mask_<gate> keys which are ignored by FEATURE_COLS).

    The 9th basic feature is `nd_blocks` — a fusion-aware proxy (v34.2): the number of
    non-diagonal fusable blocks. Aer merges runs of gates whose combined qubit-support
    stays <=5 into single unitaries; diagonal gates extend a run cheaply. Fewer blocks =
    better fusion = faster sim. On single-thread labels this lifts slow-region R2 0.87->0.97.

    No decomposition needed — features reflect the circuit as-is.
    Unknown gate names are silently ignored in per-gate counts.
    """
    gate_counts = {f"n_{g}": 0 for g in CANONICAL_GATES}
    n_by_size = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}

    qubit_index = {q: i for i, q in enumerate(qc.qubits)}
    qubit_multi_degree = [0] * qc.num_qubits
    unique_pairs = set()

    # fusion-aware proxy: greedy non-diagonal fusable blocks (Aer max_fused_qubits=5)
    nd_blocks    = 0
    cur_support  = set()

    for inst in qc.data:
        name = inst.operation.name
        key = f"n_{name}"
        if key in gate_counts:
            gate_counts[key] += 1
        n_q = len(inst.qubits)
        if n_q in n_by_size:
            n_by_size[n_q] += 1

        if n_q >= 2:
            indices = tuple(qubit_index[q] for q in inst.qubits)
            for idx in indices:
                qubit_multi_degree[idx] += 1
            if n_q == 2:
                unique_pairs.add(frozenset(indices))

        # fusion block tracking — diagonal gates extend any run for free
        if name not in _DIAGONAL_GATES:
            idxs   = tuple(qubit_index[q] for q in inst.qubits)
            merged = cur_support | set(idxs)
            if len(merged) <= 5:
                cur_support = merged
            else:
                nd_blocks  += 1
                cur_support = set(idxs)
    if cur_support:
        nd_blocks += 1

    depth      = qc.depth()
    total      = len(qc.data)
    n_two      = n_by_size[2]
    num_qubits = qc.num_qubits

    entangled_qubits   = [d for d in qubit_multi_degree if d > 0]
    entanglement_width = len(entangled_qubits)
    n_pairs            = len(unique_pairs)
    max_pairs          = num_qubits * (num_qubits - 1) / 2 if num_qubits > 1 else 1

    degree_avg = sum(qubit_multi_degree) / num_qubits if num_qubits > 0 else 0.0
    degree_std = (
        sum((d - degree_avg) ** 2 for d in qubit_multi_degree) / num_qubits
    ) ** 0.5 if num_qubits > 0 else 0.0

    adj = {i: set() for i in range(num_qubits)}
    for pair in unique_pairs:
        a, b = tuple(pair)
        adj[a].add(b)
        adj[b].add(a)

    def _bfs_max_dist(src):
        dist = {src: 0}
        queue = [src]
        while queue:
            node = queue.pop(0)
            for nb in adj[node]:
                if nb not in dist:
                    dist[nb] = dist[node] + 1
                    queue.append(nb)
        return max(dist.values()) if len(dist) > 1 else 0

    diameter = max((_bfs_max_dist(i) for i in range(num_qubits)), default=0)

    return {
        # basic
        "num_qubits":            num_qubits,
        "depth":                 depth,
        "total_gates":           total,
        "n_single_qubit":        n_by_size[1],
        "n_two_qubit":           n_two,
        "n_three_qubit":         n_by_size[3],
        "n_four_qubit":          n_by_size[4],
        "n_five_qubit":          n_by_size[5],
        "nd_blocks":             nd_blocks,   # fusion-aware proxy (v34.2)
        # topology
        "parallelism_ratio":     total / depth if depth > 0 else 0.0,
        "two_qubit_density":     n_two / (num_qubits * depth) if num_qubits * depth > 0 else 0.0,
        "n_unique_pairs":        n_pairs,
        "entanglement_width":    entanglement_width,
        "entanglement_ratio":    entanglement_width / num_qubits if num_qubits > 0 else 0.0,
        "qubit_degree_max":      max(qubit_multi_degree) if qubit_multi_degree else 0,
        "qubit_degree_avg":      degree_avg,
        "qubit_degree_std":      degree_std,
        "graph_density":         n_pairs / max_pairs,
        "diameter":              diameter,
        "avg_pair_interactions": n_two / n_pairs if n_pairs > 0 else 0.0,
        # per-gate counts (32)
        **gate_counts,
        # gate mask — 1 if gate appears at least once, 0 if completely absent (32)
        **{f"mask_{g}": int(gate_counts[f"n_{g}"] > 0) for g in CANONICAL_GATES},
    }


_STRATEGY_WEIGHTS = [0.35, 0.25, 0.10, 0.15, 0.15]   # sparse, medium, dense, layered, cx_layered
_STRATEGIES       = ['sparse', 'medium', 'dense', 'layered', 'cx_layered']


def random_circuit_unified(num_qubits: int, depth: int) -> QuantumCircuit:
    """Unified generator — picks strategy per circuit.

    sparse     (35%): 2–4 gate types, 10–35% qubits active per layer
    medium     (25%): 5–8 gate types, 30–70% qubits active per layer
    dense      (10%): 10+ gate types, 70–100% qubits active per layer
    layered    (15%): alternating rotation + random-2q entanglement layers
    cx_layered (15%): alternating rotation + CX-only entanglement on ALL qubits
                      covers shallow-to-deep, all qubit counts, entanglement_ratio→1.0
    """
    strategy = random.choices(_STRATEGIES, weights=_STRATEGY_WEIGHTS, k=1)[0]
    eligible = [g for g, (_, _, nq) in GATE_REGISTRY.items() if nq <= num_qubits]

    if strategy == 'layered':
        qc = QuantumCircuit(num_qubits)
        for layer in range(depth):
            if layer % 2 == 0:
                for q in range(num_qubits):
                    name = random.choices(_ROT_GATES, weights=_ROT_WEIGHTS, k=1)[0]
                    gate_cls, n_params, _ = GATE_REGISTRY[name]
                    params = [random.uniform(0, 2 * np.pi) for _ in range(n_params)]
                    qc.append(gate_cls(*params), [q])
            else:
                qubits_list = list(range(num_qubits))
                random.shuffle(qubits_list)
                for j in range(0, len(qubits_list) - 1, 2):
                    name = random.choices(_ENT_GATES, weights=_ENT_WEIGHTS, k=1)[0]
                    gate_cls, n_params, _ = GATE_REGISTRY[name]
                    params = [random.uniform(0, 2 * np.pi) for _ in range(n_params)]
                    qc.append(gate_cls(*params), [qubits_list[j], qubits_list[j + 1]])
        return qc

    if strategy == 'cx_layered':
        # Alternating: rotation on ALL qubits, then CX on ALL qubits (shuffled pairs).
        # Shuffle ensures different pairs connect each layer → entanglement_ratio → 1.0.
        # No depth restriction — covers p1 (shallow) through high-p (deep) naturally.
        qc = QuantumCircuit(num_qubits)
        for layer in range(depth):
            if layer % 2 == 0:
                for q in range(num_qubits):
                    name = random.choices(_ROT_GATES, weights=_ROT_WEIGHTS, k=1)[0]
                    gate_cls, n_params, _ = GATE_REGISTRY[name]
                    params = [random.uniform(0, 2 * np.pi) for _ in range(n_params)]
                    qc.append(gate_cls(*params), [q])
            else:
                if num_qubits >= 2:
                    qubits_list = list(range(num_qubits))
                    random.shuffle(qubits_list)
                    for j in range(0, len(qubits_list) - 1, 2):
                        qc.cx(qubits_list[j], qubits_list[j + 1])
        return qc

    if strategy == 'sparse':
        n_types  = min(max(2, int(random.gauss(3, 1))), min(4, len(eligible)))
        frac_lo, frac_hi = 0.10, 0.35
    elif strategy == 'medium':
        n_types  = min(max(4, int(random.gauss(6, 1))), min(8, len(eligible)))
        frac_lo, frac_hi = 0.30, 0.70
    else:  # dense
        n_types  = min(max(8, int(random.gauss(12, 2))), len(eligible))
        frac_lo, frac_hi = 0.70, 1.00

    n_types = max(1, min(n_types, len(eligible)))
    active  = random.sample(eligible, n_types)
    active_registry = {g: GATE_REGISTRY[g] for g in active}

    qc = QuantumCircuit(num_qubits)
    for _ in range(depth):
        n_active = max(1, int(num_qubits * random.uniform(frac_lo, frac_hi)))
        qubits_active = random.sample(range(num_qubits), n_active)
        random.shuffle(qubits_active)
        idx = 0
        while idx < len(qubits_active):
            remaining  = len(qubits_active) - idx
            candidates = [(n, info) for n, info in active_registry.items() if info[2] <= remaining]
            if not candidates:
                break
            weights = [_GATE_WEIGHTS[n] for n, _ in candidates]
            (name, info), = random.choices(candidates, weights=weights, k=1)
            gate_cls, n_params, n_q = info
            params = [random.uniform(0, 2 * np.pi) for _ in range(n_params)]
            qc.append(gate_cls(*params), [qubits_active[idx + k] for k in range(n_q)])
            idx += n_q
    return qc


def _save_circuit_qasm(qc: QuantumCircuit, folder: Path, name: str) -> str:
    path = folder / f"{name}.qasm"
    path.write_text(qasm3.dumps(qc))
    return f"{name}.qasm"
