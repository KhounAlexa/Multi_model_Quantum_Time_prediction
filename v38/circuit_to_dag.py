from qiskit import qasm3,qasm2, transpile
from qiskit.converters import circuit_to_dag
import torch
import string
from qiskit import QuantumCircuit
import networkx as nx
from torch_geometric.data import Data
from torch_geometric.utils.convert import from_networkx
from utils import get_canonical_gates
from qiskit.dagcircuit import DAGInNode, DAGOpNode, DAGOutNode
from qiskit.transpiler.passes import RemoveBarriers, RemoveFinalMeasurements
MAX_QUBITS = 25  # matches project's QUBIT_RANGE = (1, 25); not just circuits_filtered's 2-10

# For clean_circuit()'s membership checks (fast "is this gate allowed?")
CANONICAL_GATE_SET = set(get_canonical_gates())

# For get_global_features()'s fixed tensor positions (gate name -> index)
GATE_DICT = {gate: i for i, gate in enumerate(get_canonical_gates())}

# Gates that are not considered for feature extraction
IGNORED_INSTRUCTIONS = {"measure", "barrier", "reset","save_statevector"}

NUM_NODE_TYPE = 2 + len(GATE_DICT)  # 2 boundary types (in/out) + 30 gate types = 32


def load_qasm_any(qasm_path: str):
    """Load a .qasm file regardless of whether it's OpenQASM 2.0 or 3.0."""
    with open(qasm_path) as f:
        header = f.readline()
    return qasm3.load(qasm_path) if "OPENQASM 3" in header else qasm2.load(qasm_path)

def clean_circuit(circ):
    """
    Clean a quantum circuit before feature extraction.

    - Makes a copy of the circuit.
    - Removes final measurements.
    - Transpiles only if unsupported gates are found.
    - Verifies that all remaining gates belong to GATE_DICT.
    """

    # Work on a copy
    circ = circ.copy()
    
    # Remove final measurements
    circ.remove_final_measurements()

    # Find unsupported gates
    unsupported = {
        inst.operation.name
        for inst in circ.data
        if inst.operation.name not in CANONICAL_GATE_SET
        and inst.operation.name not in IGNORED_INSTRUCTIONS
    }

    # Transpile only if necessary
    if unsupported:
        print(f"Unsupported gates found: {sorted(unsupported)}")
        print("Transpiling to canonical gate set...")

        circ = transpile(
            circ,
            basis_gates=list(CANONICAL_GATE_SET),
            optimization_level=0,
        )

    # Verify again after transpilation
    unsupported_after = {
        inst.operation.name
        for inst in circ.data
        if inst.operation.name not in CANONICAL_GATE_SET
        and inst.operation.name not in IGNORED_INSTRUCTIONS
    }

    if unsupported_after:
        raise ValueError(
            "Circuit still contains unsupported gates after transpilation: "
            f"{sorted(unsupported_after)}"
        )
    return circ


def get_global_features(circ):
    # 2 fixed slots (depth, width) + one count slot per canonical gate (30) = 32
    data = torch.zeros((1, 2 + len(GATE_DICT)))
    print(f"Global features: {len(data[0])}")
    data[0][0] = circ.depth()
    data[0][1] = circ.width()
    for key in GATE_DICT:
        if key in circ.count_ops():
            data[0][2 + GATE_DICT[key]] = circ.count_ops()[key]
    return data


def to_networkx(dag):
    """Returns a copy of the DAGCircuit in networkx format, using the public
    nodes()/edges() API (the internal _multi_graph attribute used in older
    Qiskit versions no longer exists)."""
    G = nx.MultiDiGraph()
    for node in dag.nodes():
        G.add_node(node)
    for source, dest, wire in dag.edges():
        G.add_edge(source, dest, wire=wire)
    return G



def networkx_torch_convert(dag, global_features, length):
    myedge = [(item[0], item[1]) for item in dag.edges]
    G = nx.DiGraph()
    G.add_nodes_from(dag._node)
    G.add_edges_from(myedge)
    x = torch.zeros((len(G.nodes()), length))
    for idx, node in enumerate(G.nodes()):
        x[idx] = dag.nodes[node]["x"]
    G = from_networkx(G)
    G.x = x
    G.global_features = global_features
    return G

def data_generator(node):
    """Same as before, minus noise_info -- just (type_name, qubit_indices)."""
    if isinstance(node, DAGInNode):
        return "in", [int(node.wire._index)]
    elif isinstance(node, DAGOutNode):
        return "out", [int(node.wire._index)]
    elif isinstance(node, DAGOpNode):
        qubit_list = [q._index for q in node.qargs]
        return node.name, qubit_list
    else:
        raise NotImplementedError("Unknown node type")
 
 
def circ_to_dag_with_data(circ, global_features, n_qubit=25):
    """
    Structural-only version -- no hardware noise, no device_name needed.
    Node vector: [node_type onehot (32)] + [qubit position onehot (n_qubit)] + [node_index (1)]
    """
    circ = circ.copy()
    circ = RemoveBarriers()(circ)
    circ = RemoveFinalMeasurements()(circ)
 
    dag = circuit_to_dag(circ)
    dag = to_networkx(dag)
    dag_list = list(dag.nodes())
 
    # prune fully-idle qubits (in -> out with nothing between)
    for node in dag_list:
        if isinstance(node, DAGOpNode) and node.name == "measure":
            continue
        node_type, qubit_idxs = data_generator(node)
        if node_type == "in":
            for succnode in list(dag.succ[node]):
                if isinstance(succnode, DAGOpNode) and succnode.name == "measure":
                    dag.remove_node(node)
                    dag.remove_node(succnode)
                    continue
                succnode_type, _ = data_generator(succnode)
                if succnode_type == "out":
                    dag.remove_node(node)
                    dag.remove_node(succnode)
 
    dag_list = list(dag.nodes())
    used_qubit_idx_list = {}
    used_qubit_idx = 0
    vec_length = NUM_NODE_TYPE + n_qubit + 1
 
    for node_idx, node in enumerate(dag_list):
        node_type, qubit_idxs = data_generator(node)
 
        for qubit_idx in qubit_idxs:
            if qubit_idx not in used_qubit_idx_list:
                used_qubit_idx_list[qubit_idx] = used_qubit_idx
                used_qubit_idx += 1
 
        data = torch.zeros(vec_length)
 
        if node_type == "in":
            data[0] = 1
            data[NUM_NODE_TYPE + used_qubit_idx_list[qubit_idxs[0]]] = 1
        elif node_type == "out":
            data[1] = 1
            data[NUM_NODE_TYPE + used_qubit_idx_list[qubit_idxs[0]]] = 1
        else:
            data[2 + GATE_DICT[node_type]] = 1
            # mark qubit position for ALL gate arities, not just 2-qubit gates
            for q in qubit_idxs:
                data[NUM_NODE_TYPE + used_qubit_idx_list[q]] = 1
 
        data[-1] = node_idx
        if node in dag.nodes():
            dag.nodes[node]["x"] = data
 
    mapping = dict(zip(dag, string.ascii_lowercase))
    dag = nx.relabel_nodes(dag, mapping)
    return networkx_torch_convert(dag, global_features, length=vec_length)

