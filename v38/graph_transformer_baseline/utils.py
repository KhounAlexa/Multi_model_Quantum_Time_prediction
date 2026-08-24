
from dataclasses import dataclass
from qiskit.circuit.library import (
    CXGate, CCXGate, CPhaseGate, CRXGate, CRYGate, CRZGate,
    CSwapGate, CSXGate, CUGate, CU3Gate, CYGate, CZGate,
    HGate, PhaseGate,
    RXGate, RXXGate, RYGate, RZGate, RZZGate,
    SGate, SdgGate, SwapGate, SXGate, SXdgGate,
    TGate, TdgGate, UGate, XGate, YGate, ZGate,
)

import numpy as np
from qiskit import QuantumCircuit


# 'id' removed — never generated, contributes nothing to timing, and caused
# a qasm3.load() bug (silently became 'u(0,0,0)' and crashed clean_circuit()).
# u2/u3 merged into a single 'u' (UGate) — the modern general single-qubit rotation.

DIAGONAL_GATES = {'z', 's', 'sdg', 't', 'tdg', 'rz', 'p', 'cz', 'cp', 'crz', 'rzz'}


def get_canonical_gates():
    return [
        "ccx", "cp",  "crx", "cry", "crz",
        "cswap", "csx", "cu", "cu3",
        "cx",  "cy",  "cz",
        "h",   "p",
        "rx",  "rxx", "ry",  "rz",  "rzz",
        "s",   "sdg", "swap", "sx", "sxdg",
        "t",   "tdg", "u",
        "x",   "y",   "z",
    ]  # 30 gates


_GATE_WEIGHTS = {
    'h':    4.0,  'x':    2.5,  't':    3.5,  'tdg':  3.5,
    's':    1.5,  'sdg':  1.5,  'y':    0.8,  'z':    0.8,
    'sx':   0.3,  'sxdg': 0.3,
    'rz':   3.5,  'rx':   2.0,  'ry':   1.5,  'p':    3.0,
    'u':    1.5,
    'cx':   5.0,  'cz':   0.6,  'cy':   0.3,  'swap': 0.6,  'csx':  0.1,
    'cp':   0.8,  'crx':  0.4,  'cry':  0.4,  'crz':  0.8,
    'rxx':  0.3,  'rzz':  0.5,
    'cu3':  0.3,  'cu':   0.3,
    'ccx':  1.0,  'cswap': 0.3,
}

GATE_REGISTRY = {
    'h':    (HGate,      0, 1),
    's':    (SGate,      0, 1),
    'sdg':  (SdgGate,    0, 1),
    'sx':   (SXGate,     0, 1),
    'sxdg': (SXdgGate,   0, 1),
    't':    (TGate,      0, 1),
    'tdg':  (TdgGate,    0, 1),
    'x':    (XGate,      0, 1),
    'y':    (YGate,      0, 1),
    'z':    (ZGate,      0, 1),
    'p':    (PhaseGate,  1, 1),
    'rx':   (RXGate,     1, 1),
    'ry':   (RYGate,     1, 1),
    'rz':   (RZGate,     1, 1),
    'u':    (UGate,      3, 1),
    'cx':   (CXGate,     0, 2),
    'cy':   (CYGate,     0, 2),
    'cz':   (CZGate,     0, 2),
    'csx':  (CSXGate,    0, 2),
    'swap': (SwapGate,   0, 2),
    'cp':   (CPhaseGate, 1, 2),
    'crx':  (CRXGate,    1, 2),
    'cry':  (CRYGate,    1, 2),
    'crz':  (CRZGate,    1, 2),
    'rxx':  (RXXGate,    1, 2),
    'rzz':  (RZZGate,    1, 2),
    'cu3':  (CU3Gate,    3, 2),
    'cu':   (CUGate,     4, 2),
    'ccx':  (CCXGate,    0, 3),
    'cswap': (CSwapGate, 0, 3),
}

FEATURE_COLS = (
    ["num_qubits", "depth", "total_gates",
     "n_single_qubit", "n_two_qubit", "n_three_qubit", "nd_blocks"]
    + ["two_qubit_density", "n_unique_pairs",
       "entanglement_width", "qubit_degree_max", "qubit_degree_avg",
       "qubit_degree_std", "diameter", "avg_pair_interactions",
       "program_communication", "critical_depth", "entanglement_ratio",
       "parallelism", "liveness"]
    + [f"n_{g}" for g in get_canonical_gates()]
)


@dataclass
class SupermarqFeatures:
    program_communication: float
    critical_depth: float
    entanglement_ratio: float
    parallelism: float
    liveness: float

def calc_qubit_index(qargs, qregs, index: int) -> int:
    offset = 0
    for reg in qregs:
        if qargs[index] not in reg:
            offset += reg.size
        else:
            qubit_index = offset + reg.index(qargs[index])
            return qubit_index
    error_msg = f"Global qubit index for local qubit {index} index not found."
    raise ValueError(error_msg)



def calc_supermarq_features(qc: QuantumCircuit) -> SupermarqFeatures:
    connectivity_collection = [[] for _ in range(qc.num_qubits)]
    liveness_A_matrix = 0
    for instruction, qargs, _ in qc.data:
        if instruction.name in ("barrier", "measure"):
            continue
        liveness_A_matrix += len(qargs)
        first_qubit = calc_qubit_index(qargs, qc.qregs, 0)
        all_indices = [first_qubit]
        if len(qargs) == 2:
            second_qubit = calc_qubit_index(qargs, qc.qregs, 1)
            all_indices.append(second_qubit)
        for qubit_index in all_indices:
            to_be_added_entries = all_indices.copy()
            to_be_added_entries.remove(int(qubit_index))
            connectivity_collection[int(qubit_index)].extend(to_be_added_entries)

    connectivity = [len(set(connectivity_collection[i])) for i in range(qc.num_qubits)]
    count_ops = qc.count_ops()
    num_gates = sum(count_ops.values())
    if "measure" in count_ops:
        num_gates -= count_ops.get("measure")
    if "barrier" in count_ops:
        num_gates -= count_ops.get("barrier")

    num_multiple_qubit_gates = qc.num_nonlocal_gates()
    depth = qc.depth(lambda x: x[0].name not in ("barrier", "measure"))
    if qc.num_qubits <= 1:
        program_communication = 0.0
    else:
        program_communication = np.sum(connectivity) / (qc.num_qubits * (qc.num_qubits - 1))
    
    if num_multiple_qubit_gates == 0:
        critical_depth = 0.0
    else:
        critical_depth = (
            qc.depth(filter_function=lambda x: len(x[1]) > 1 and x[0].name != "barrier") / num_multiple_qubit_gates
        )
    if num_gates == 0:
        entanglement_ratio = 0.0
    else:
        entanglement_ratio = num_multiple_qubit_gates / num_gates
        assert num_multiple_qubit_gates <= num_gates

    if qc.num_qubits <= 1 or depth == 0:
        parallelism = 0.0
        liveness = 0.0
    else:
        parallelism = (num_gates / depth - 1) / (qc.num_qubits - 1)
        liveness = liveness_A_matrix / (depth * qc.num_qubits)

    assert 0 <= program_communication <= 1
    assert 0 <= critical_depth <= 1
    assert 0 <= entanglement_ratio <= 1
    assert 0 <= parallelism <= 1
    assert 0 <= liveness <= 1

    return SupermarqFeatures(program_communication, critical_depth, entanglement_ratio, parallelism, liveness)



