
from utils import get_canonical_gates


MAX_QUBITS = 25  # matches project's QUBIT_RANGE = (1, 25); not just circuits_filtered's 2-10

# For clean_circuit()'s membership checks (fast "is this gate allowed?")
CANONICAL_GATE_SET = set(get_canonical_gates())

# For get_global_features()'s fixed tensor positions (gate name -> index)
GATE_DICT = {gate: i for i, gate in enumerate(get_canonical_gates())}

# Gates that are not considered for feature extraction
IGNORED_INSTRUCTIONS = {"measure", "barrier", "reset","save_statevector"}

NUM_NODE_TYPE = 2 + len(GATE_DICT)  # 2 boundary types (in/out) + 30 gate types = 32


from qiskit import qasm3,qasm2, transpile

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