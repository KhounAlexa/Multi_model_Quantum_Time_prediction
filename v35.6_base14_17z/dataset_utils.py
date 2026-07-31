from data_generation import CANONICAL_GATES

# 50 features: 7 basic + 11 topology + 32 per-gate counts (no mask features)
# n_four_qubit / n_five_qubit removed in v34.1 — always 0 (largest registry gates are 3-qubit)
# nd_blocks added in v34.2 — fusion-aware proxy (non-diagonal fusable block count)
FEATURE_COLS = (
    # basic (7)
    ["num_qubits", "depth", "total_gates",
     "n_single_qubit", "n_two_qubit", "n_three_qubit", "nd_blocks"]
    # topology (11)
    + ["parallelism_ratio", "two_qubit_density", "n_unique_pairs",
       "entanglement_width", "entanglement_ratio",
       "qubit_degree_max", "qubit_degree_avg", "qubit_degree_std",
       "graph_density", "diameter", "avg_pair_interactions"]
    # per-gate counts (32)
    + [f"n_{g}" for g in CANONICAL_GATES]
)
