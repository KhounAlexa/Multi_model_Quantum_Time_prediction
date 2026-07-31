import random
import numpy as np
from pathlib import Path
from qiskit import QuantumCircuit, qasm3
from utils import GATE_REGISTRY, _GATE_WEIGHTS

# 'id' is already excluded from GATE_REGISTRY — no filtering needed
GENERATION_REGISTRY = GATE_REGISTRY  # 30 gates

_ROT_GATES   = [k for k, (_, _, nq) in GENERATION_REGISTRY.items() if nq == 1]
_ROT_WEIGHTS = [_GATE_WEIGHTS[k] for k in _ROT_GATES]
_ENT_GATES   = [k for k, (_, _, nq) in GENERATION_REGISTRY.items() if nq == 2]
_ENT_WEIGHTS = [_GATE_WEIGHTS[k] for k in _ENT_GATES]


# ---------------------------------------------------------------------------
# Shared helper: fill a layer of qubits with randomly chosen gates
# ---------------------------------------------------------------------------
def _place_layer(qc: QuantumCircuit, qubits: list) -> None:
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


# ---------------------------------------------------------------------------
# Unstructured strategies: sparse / medium / dense
# ---------------------------------------------------------------------------
def random_circuit(num_qubits: int, depth: int) -> QuantumCircuit:
    """Dense: every layer fills all qubits."""
    qc = QuantumCircuit(num_qubits)
    for _ in range(depth):
        qubits = list(range(num_qubits))
        random.shuffle(qubits)
        _place_layer(qc, qubits)
    return qc


def random_circuit_sparse(num_qubits: int, depth: int) -> QuantumCircuit:
    """10-35% of qubits active per layer."""
    qc = QuantumCircuit(num_qubits)
    for _ in range(depth):
        n_active = max(1, int(num_qubits * random.uniform(0.10, 0.35)))
        qubits = random.sample(range(num_qubits), n_active)
        random.shuffle(qubits)
        _place_layer(qc, qubits)
    return qc


def random_circuit_medium(num_qubits: int, depth: int) -> QuantumCircuit:
    """30-70% of qubits active per layer."""
    qc = QuantumCircuit(num_qubits)
    for _ in range(depth):
        n_active = max(1, int(num_qubits * random.uniform(0.30, 0.70)))
        qubits = random.sample(range(num_qubits), n_active)
        random.shuffle(qubits)
        _place_layer(qc, qubits)
    return qc


# ---------------------------------------------------------------------------
# Semi-structured strategies: layered / cx_layered
# (fixed rotation/entangle alternation, but RANDOM pairing every layer)
# ---------------------------------------------------------------------------
def random_circuit_layered(num_qubits: int, depth: int) -> QuantumCircuit:
    qc = QuantumCircuit(num_qubits)
    for i in range(depth):
        if i % 2 == 0:
            for q in range(num_qubits):
                name = random.choices(_ROT_GATES, weights=_ROT_WEIGHTS, k=1)[0]
                gate_cls, n_params, _ = GENERATION_REGISTRY[name]
                params = [random.uniform(0, 2 * np.pi) for _ in range(n_params)]
                qc.append(gate_cls(*params), [q])
        else:
            qubits = list(range(num_qubits))
            random.shuffle(qubits)
            for j in range(0, len(qubits) - 1, 2):
                name = random.choices(_ENT_GATES, weights=_ENT_WEIGHTS, k=1)[0]
                gate_cls, n_params, _ = GENERATION_REGISTRY[name]
                params = [random.uniform(0, 2 * np.pi) for _ in range(n_params)]
                qc.append(gate_cls(*params), [qubits[j], qubits[j + 1]])
    return qc


def random_circuit_cx_layered(num_qubits: int, depth: int) -> QuantumCircuit:
    qc = QuantumCircuit(num_qubits)
    for i in range(depth):
        if i % 2 == 0:
            for q in range(num_qubits):
                name = random.choices(_ROT_GATES, weights=_ROT_WEIGHTS, k=1)[0]
                gate_cls, n_params, _ = GENERATION_REGISTRY[name]
                params = [random.uniform(0, 2 * np.pi) for _ in range(n_params)]
                qc.append(gate_cls(*params), [q])
        else:
            if num_qubits >= 2:
                qubits = list(range(num_qubits))
                random.shuffle(qubits)
                for j in range(0, len(qubits) - 1, 2):
                    qc.cx(qubits[j], qubits[j + 1])
    return qc


# ---------------------------------------------------------------------------
# Fully structured strategies: qaoa_like / ansatz_like
# (fixed rotation/entangle alternation, FIXED topology, narrow gate vocab)
# ---------------------------------------------------------------------------
from qiskit.circuit.library import HGate, RZZGate, RXGate, RYGate, UGate, CXGate


def _make_edges(num_qubits: int, topology: str) -> list:
    if topology == 'linear':
        return [(i, i + 1) for i in range(num_qubits - 1)]
    elif topology == 'circular':
        edges = [(i, i + 1) for i in range(num_qubits - 1)]
        if num_qubits > 2:
            edges.append((num_qubits - 1, 0))
        return edges
    elif topology == 'full':
        return [(i, j) for i in range(num_qubits) for j in range(i + 1, num_qubits)]
    raise ValueError(f"Unknown topology: {topology}")


def _pick_topology(num_qubits: int) -> str:
    # avoid 'full' at high qubit counts — O(n^2) edges explode circuit size
    if num_qubits > 15:
        return random.choice(['linear', 'circular'])
    return random.choice(['linear', 'circular', 'full'])


def random_circuit_qaoa_like(num_qubits: int, depth: int, topology: str = None) -> QuantumCircuit:
    """Fixed 3-gate vocabulary: H, RZZ, RX. depth = number of [cost+mixer] reps."""
    if topology is None:
        topology = _pick_topology(num_qubits)
    edges = _make_edges(num_qubits, topology)

    qc = QuantumCircuit(num_qubits)
    for q in range(num_qubits):
        qc.append(HGate(), [q])
    for _ in range(depth):
        for (i, j) in edges:
            qc.append(RZZGate(random.uniform(0, 2 * np.pi)), [i, j])
        for q in range(num_qubits):
            qc.append(RXGate(random.uniform(0, 2 * np.pi)), [q])
    return qc


def random_circuit_ansatz_like(
    num_qubits: int, depth: int, topology: str = None, rotation_gate: str = None
) -> QuantumCircuit:
    """Fixed 2-gate vocabulary: one rotation type ('u' or 'ry') + CX. depth = number of reps."""
    if topology is None:
        topology = _pick_topology(num_qubits)
    if rotation_gate is None:
        rotation_gate = random.choice(['u', 'ry'])
    edges = _make_edges(num_qubits, topology)

    qc = QuantumCircuit(num_qubits)
    for _ in range(depth):
        for q in range(num_qubits):
            if rotation_gate == 'u':
                params = [random.uniform(0, 2 * np.pi) for _ in range(3)]
                qc.append(UGate(*params), [q])
            else:
                qc.append(RYGate(random.uniform(0, 2 * np.pi)), [q])
        for (i, j) in edges:
            qc.append(CXGate(), [i, j])
    return qc


# ---------------------------------------------------------------------------
# Unified dispatcher
# ---------------------------------------------------------------------------
_STRATEGIES       = ['sparse', 'medium', 'dense', 'layered', 'cx_layered', 'qaoa_like', 'ansatz_like']
_STRATEGY_WEIGHTS = [0.30,     0.20,     0.10,    0.15,      0.05,         0.10,        0.10]


def random_circuit_unified(num_qubits: int, depth: int) -> QuantumCircuit:
    strategy = random.choices(_STRATEGIES, weights=_STRATEGY_WEIGHTS, k=1)[0]

    if strategy == 'sparse':
        return random_circuit_sparse(num_qubits, depth)
    elif strategy == 'medium':
        return random_circuit_medium(num_qubits, depth)
    elif strategy == 'dense':
        return random_circuit(num_qubits, depth)
    elif strategy == 'layered':
        return random_circuit_layered(num_qubits, depth)
    elif strategy == 'cx_layered':
        return random_circuit_cx_layered(num_qubits, depth)
    elif strategy in ('qaoa_like', 'ansatz_like'):
        # these strategies pack far more gates per depth unit — use a
        # much smaller depth range regardless of the depth passed in,
        # so overall circuit size stays comparable to the other strategies
        structured_depth = random.randint(25, 45)
        if strategy == 'qaoa_like':
            return random_circuit_qaoa_like(num_qubits, structured_depth)
        else:
            return random_circuit_ansatz_like(num_qubits, structured_depth)


def _save_circuit_qasm(qc: QuantumCircuit, folder: Path, name: str) -> str:
    path = folder / f"{name}.qasm"
    path.write_text(qasm3.dumps(qc))
    return f"{name}.qasm"

def _save_circuit_qasm_named(qc, folder, index):
    """Save with a filename that reflects the ACTUAL circuit, not the input params."""
    n_qubits = qc.num_qubits
    real_depth = qc.depth()
    n_gates = qc.size()
    name = f"circuit_{n_qubits}q_{real_depth}d_{n_gates}g_{index:04d}"
    return _save_circuit_qasm(qc, folder, name)




