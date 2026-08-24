
from qiskit import QuantumCircuit, qasm3
from utils import DIAGONAL_GATES, get_canonical_gates, calc_supermarq_features
import torch
from qiskit import transpile
from pathlib import Path
from qiskit import QuantumCircuit, qasm3
from validate_circuit import load_qasm_any
import copy
import numpy as np
CANONICAL_GATES = get_canonical_gates()



def dict_to_featurevector(gate_dict: dict) -> dict:
    """Calculates and returns the feature vector of a given quantum circuit gate dictionary."""
    res_dct = dict.fromkeys(CANONICAL_GATES, 0)
    for key, val in dict(gate_dict).items():
        if key in res_dct:
            res_dct[key] = val
    return res_dct


PATH_LENGTH = 260


def create_feature_dict(qc):
    if not isinstance(qc, QuantumCircuit):
        if len(qc) < PATH_LENGTH and Path(qc).exists():
            qc = load_qasm_any(qc)          # handles both QASM2 and QASM3 files
        elif "OPENQASM" in qc:
            qc = qasm3.loads(qc)            # matches how your pipeline actually saves circuits
        else:
            raise ValueError("Invalid input for 'qc' parameter.")

    ops_list = qc.count_ops()
    ops_list_dict = dict_to_featurevector(ops_list)
    basic_topo = extract_features(qc)
    feature_dict = {}
    for key in ops_list_dict:
        feature_dict[key] = float(ops_list_dict[key]) # 30 gates
    
    feature_dict["num_qubits"] = float(qc.num_qubits) # 31
    feature_dict["depth"] = float(qc.depth()) # 32

    # Basic + topology features +15 = 47
    feature_dict.update({k: float(v) for k, v in basic_topo.items()}) 

    supermarq_features = calc_supermarq_features(qc) # +5 = 52
    feature_dict["program_communication"] = supermarq_features.program_communication
    feature_dict["critical_depth"] = supermarq_features.critical_depth
    feature_dict["entanglement_ratio"] = supermarq_features.entanglement_ratio
    feature_dict["parallelism"] = supermarq_features.parallelism
    feature_dict["liveness"] = supermarq_features.liveness
    # TOTAL FEATURE : 52
    return feature_dict


def create_feature_dict_paper(qc):
    """Paper's original global-feature set -- 30 gate counts + num_qubits + depth +
    5 SupermarQ metrics (37 total). No topology/basic features (those are our own
    engineering addition, not part of the published architecture's input). Used to
    test whether the graph-transformer's edge over zone+MLP survives once it's
    restricted to what the paper itself actually used, instead of our enhanced
    50-feature set."""
    if not isinstance(qc, QuantumCircuit):
        if len(qc) < PATH_LENGTH and Path(qc).exists():
            qc = load_qasm_any(qc)
        elif "OPENQASM" in qc:
            qc = qasm3.loads(qc)
        else:
            raise ValueError("Invalid input for 'qc' parameter.")

    ops_list = qc.count_ops()
    ops_list_dict = dict_to_featurevector(ops_list)
    feature_dict = {}
    for key in ops_list_dict:
        feature_dict[key] = float(ops_list_dict[key]) # 30 gates

    feature_dict["num_qubits"] = float(qc.num_qubits) # 31
    feature_dict["depth"] = float(qc.depth()) # 32

    supermarq_features = calc_supermarq_features(qc) # +5 = 37
    feature_dict["program_communication"] = supermarq_features.program_communication
    feature_dict["critical_depth"] = supermarq_features.critical_depth
    feature_dict["entanglement_ratio"] = supermarq_features.entanglement_ratio
    feature_dict["parallelism"] = supermarq_features.parallelism
    feature_dict["liveness"] = supermarq_features.liveness
    # TOTAL FEATURE : 37
    return feature_dict


def refine_training_data(
    sample
):
    training_data = copy.deepcopy(sample)
    global_features_list = []
    for td in training_data:
        # print(td.global_features)
        global_features_list.append(np.array(td.global_features))
    # print(global_features_list)
    global_features_list = np.array(global_features_list)
    non_zero_indices = []
    for i in range(len(global_features_list[0])):
        if sum(global_features_list[:, i]) > 0:
                non_zero_indices.append(i)
    for td in training_data:
        td.global_features = torch.tensor(np.array(td.global_features)[non_zero_indices]).unsqueeze(0)
    print(non_zero_indices)
    # non_zero_indices must be saved and reapplied unchanged at eval time (external/QAOA
    # circuits) -- recomputing it independently on a different, smaller set of circuits
    # would select a different set of columns and silently break the model's input shape.
    return training_data, non_zero_indices


def standardization_training_data(
    sample
):
    training_data = copy.deepcopy(sample)
    x = torch.cat([td.x for td in training_data])
    global_features = torch.cat([td.global_features for td in training_data])

    means_x = x.mean(0)
    stds_x = x.std(0)
    means_gf = global_features.mean(0)
    stds_gf = global_features.std(0)

    for td in training_data:
        td.x = (td.x - means_x) / (1e-8 + stds_x)
        td.global_features = (td.global_features - means_gf) / (
            1e-8 + stds_gf
        )
    # means/stds must be saved and reapplied unchanged at eval time -- same reasoning as
    # non_zero_indices above: a scaler fit on training data must never be refit on test data.
    return training_data, {
        "means_x": means_x, "stds_x": stds_x,
        "means_gf": means_gf, "stds_gf": stds_gf,
    }


def extract_features(qc: QuantumCircuit) -> dict:
    
    n_by_size = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}

    qubit_index = {q: i for i, q in enumerate(qc.qubits)}
    qubit_multi_degree = [0] * qc.num_qubits
    unique_pairs = set()

    # fusion-aware proxy: greedy non-diagonal fusable blocks (Aer max_fused_qubits=5)
    nd_blocks    = 0
    cur_support  = set()

    for inst in qc.data:
        name = inst.operation.name
        n_q = len(inst.qubits)
        if n_q in n_by_size:
            n_by_size[n_q] += 1

        indices = None
        if n_q >= 2:
            indices = tuple(qubit_index[q] for q in inst.qubits)
            for idx in indices:
                qubit_multi_degree[idx] += 1
            if n_q == 2:
                unique_pairs.add(frozenset(indices))

        # fusion block tracking — diagonal gates extend any run for free
        if name not in DIAGONAL_GATES:
            idxs   = indices if indices is not None else tuple(qubit_index[q] for q in inst.qubits)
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
        "total_gates":           total,
        "n_single_qubit":        n_by_size[1],
        "n_two_qubit":           n_two,
        "n_three_qubit":         n_by_size[3],
        "n_four_qubit":          n_by_size[4],
        "n_five_qubit":          n_by_size[5],
        "nd_blocks":             nd_blocks,   # fusion-aware proxy (v34.2)
        # topology
        "two_qubit_density":     n_two / (num_qubits * depth) if num_qubits * depth > 0 else 0.0,
        "n_unique_pairs":        n_pairs,
        "entanglement_width":    entanglement_width,
        "qubit_degree_max":      max(qubit_multi_degree) if qubit_multi_degree else 0,
        "qubit_degree_avg":      degree_avg,
        "qubit_degree_std":      degree_std,
        "diameter":              diameter,
        "avg_pair_interactions": n_two / n_pairs if n_pairs > 0 else 0.0,    
    }
