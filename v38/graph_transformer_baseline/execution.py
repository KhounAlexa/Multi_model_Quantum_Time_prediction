import logging

from qiskit import QuantumCircuit
import random
import pandas as pd
from qiskit import qasm3
import pickle
import torch
from circuit_to_dag import circ_to_dag_with_data
# from train import training

from pathlib import Path
from train import training, training_paper_aligned_batch64
from evaluate import run_full_evaluation, run_full_evaluation_paper_aligned_batch64
from train import training_paper
from evaluate import run_full_evaluation_paper
from train import training_aligned, training_paper_aligned, training_paper_aligned_batch32
from evaluate import run_full_evaluation_aligned, run_full_evaluation_paper_aligned, run_full_evaluation_paper_aligned_batch32
from validate_circuit import clean_circuit
from feature_extraction import create_feature_dict, create_feature_dict_paper, refine_training_data, standardization_training_data,extract_features
log = logging.getLogger("main")
    

def generate_training_sample_execution_time(data):
    training_data, scores_list = [], []
    total = len(data)
    for i, items in enumerate(data.itertuples(), start=1):
        circ = items[1]
        time_taken = items[2]
        qc = qasm3.loads(circ)
        qc = clean_circuit(qc)
        global_features = create_feature_dict(qc)
        circ_graph_feature = circ_to_dag_with_data(qc, list(global_features.values()), n_qubit=25)
        training_data.append(circ_graph_feature)
        scores_list.append(time_taken)
        if i % 500 == 0 or i == total:
            print(f"[data-prep] [{i}/{total}] circuits converted", flush=True)

    return (training_data, scores_list)


def generate_training_sample_execution_time_paper(data):
    """Same as generate_training_sample_execution_time, but uses
    create_feature_dict_paper (37 features: 30 gates + num_qubits + depth +
    5 SupermarQ, no topology) -- the paper's original global-feature set."""
    training_data, scores_list = [], []
    total = len(data)
    for i, items in enumerate(data.itertuples(), start=1):
        circ = items[1]
        time_taken = items[2]
        qc = qasm3.loads(circ)
        qc = clean_circuit(qc)
        global_features = create_feature_dict_paper(qc)
        circ_graph_feature = circ_to_dag_with_data(qc, list(global_features.values()), n_qubit=25)
        training_data.append(circ_graph_feature)
        scores_list.append(time_taken)

        if i % 500 == 0 or i == total:
            print(f"[data-prep-paper] [{i}/{total}] circuits converted", flush=True)

    return (training_data, scores_list)


def run_paper_features_pipeline():
    # """Full pipeline for the paper's 37-feature variant: data-prep -> train ->
    # evaluate. Saves to *_paper.npy files and the "paper_features" checkpoint
    # dir, so it never touches the 50-feature run's cached data/checkpoint/results.
    # Invoked via `python execution.py --paper-features`."""
    # source_path = Path("v38/graph_transformer_baseline/dataset")
    # full_corpus_csv = Path("v38/data/simulated/circuits_simulated_file/statevector.csv")

    # data = pd.read_csv(full_corpus_csv)
    # sample, time_taken = generate_training_sample_execution_time_paper(data)
    # print(f"[data-prep-paper] done: {len(sample)} circuits converted", flush=True)
    # print("sample (first 2, raw graph -- global_features is still a plain list here):", sample[:2], flush=True)

    # sample_1, non_zero_indices = refine_training_data(sample)
    # print(f"[refine-paper] done: {len(sample_1)} circuits, {len(non_zero_indices)} non-zero features", flush=True)
    # print("sample_1 (first 2, after zero-column drop -- global_features now (1,N) tensor):", sample_1[:2], flush=True)

    # sample_2, standardization_stats = standardization_training_data(sample_1)
    # for i in range(len(sample_2)):
    #     sample_2[i].y = torch.log(torch.tensor([time_taken[i]], dtype=torch.float32))
    # print(f"[standardize-paper] done: {len(sample_2)} circuits ready", flush=True)
    # print("sample_2 (first 2, after standardization + log(time) target):", sample_2[:2], flush=True)

    # file = open(source_path / 'training_data_standardization_paper.npy', "wb")
    # pickle.dump(sample_2, file)
    # file.close()

    # stats_file = open(source_path / 'standardization_stats_paper.npy', "wb")
    # pickle.dump({
    #     "non_zero_indices": non_zero_indices,
    #     **standardization_stats,
    # }, stats_file)
    # stats_file.close()

    # training_paper()
    run_full_evaluation_paper()


def run_aligned_pipeline():
    """50-feature variant, zone+MLP-aligned split -- reuses the already-cached
    training_data_standardization.npy (no data-prep needed, only the split
    changes), trains with training_aligned(), then evaluates on all 4 test sets.
    Invoked via `python execution.py --aligned`."""
    training_aligned()
    run_full_evaluation_aligned()


def run_paper_features_aligned_pipeline():
    """37-feature (paper's) variant, zone+MLP-aligned split -- reuses the
    already-cached training_data_standardization_paper.npy, trains with
    training_paper_aligned(), then evaluates on all 4 test sets.
    Invoked via `python execution.py --paper-features-aligned`."""
    training_paper_aligned()
    run_full_evaluation_paper_aligned()


def run_paper_features_aligned_batch32_pipeline():
    training_paper_aligned_batch32()
    run_full_evaluation_paper_aligned_batch32()

def run_paper_features_aligned_batch64_pipeline():
    training_paper_aligned_batch64()
    run_full_evaluation_paper_aligned_batch64()


def run_paper_features_aligned_batch64_seed_pipeline(seed):
    """Same as run_paper_features_aligned_batch64_pipeline(), but for a given
    weight-init seed -- matches zone+MLP's multi-seed setup (model_comparison.py):
    aligned split stays fixed (always the same seed-42-derived
    aligned_split_indices.pkl), only torch/np/random weight-init seed varies.
    Checkpoint/results saved under their own seed-suffixed paths (see
    training_paper_aligned_batch64() and run_full_evaluation_paper_aligned_batch64())."""
    training_paper_aligned_batch64(seed=seed)
    run_full_evaluation_paper_aligned_batch64(seed=seed)


def aggregate_gt_seed_results(seeds, out_name="gt_seed_aggregate"):
    """GT counterpart to zone+MLP's aggregate_seed_results() (model_comparison.py)
    -- computes mean/std across seeds for each (test, metric) combination, for
    the paper_features_aligned_batch64 variant. seeds is a list like
    [42, 43, 44, 45, 46]. Unlike zone+MLP, GT has no feature_set grouping (one
    model per run, not 4 variants). Results live in
    results_37_feature_aligned_batch64{_seed}/ (see
    run_full_evaluation_paper_aligned_batch64())."""
    base = Path(__file__).parent
    files_to_aggregate = {
        "external": "external_test_results_paper_summary.csv",
        "qaoa_p1-12": "qaoa_test_results_paper_summary.csv",
        "qaoa_MQT": "qaoa_MQT_test_results_paper_summary.csv",
        "baseline_MQT": "circuit_MQT_test_results_paper_summary.csv",
    }
    rows = []
    for test_name, filename in files_to_aggregate.items():
        dfs = []
        for seed in seeds:
            dir_suffix = "" if seed == 42 else f"_seed{seed}"
            path = base / f"results_37_feature_aligned_batch64{dir_suffix}" / filename
            if path.exists():
                dfs.append(pd.read_csv(path))
            else:
                print(f"WARNING: no {test_name} file found for seed {seed} (tried {path})")
        combined = pd.concat(dfs, keys=range(len(dfs)))
        for metric in ["within_15pct", "mse", "nmse", "r2"]:
            if metric not in combined.columns:
                continue
            values = combined[metric].dropna()
            rows.append({
                "test": test_name, "metric": metric,
                "mean": round(values.mean(), 4),
                "std": round(values.std(), 4),
                "n_seeds": len(values),
            })
    out_df = pd.DataFrame(rows)
    out_path = base / f"{out_name}.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved GT seed aggregate to {out_path}")
    return out_df


if __name__ == "__main__":
    import sys
    if "--aligned" in sys.argv:
        run_aligned_pipeline()
        raise SystemExit
    if "--paper-features-aligned-batch32" in sys.argv:
        run_paper_features_aligned_batch32_pipeline()
        raise SystemExit
    if "--paper-features-aligned-batch64-seeds" in sys.argv:
        # seed 42 included here too (retrained) -- its existing checkpoint predates
        # the patience=50 override (was trained with the old default, patience=100),
        # so it's retrained here for a fair like-for-like comparison across all 5 seeds.
        for seed in [42, 43, 44, 45, 46]:
            run_paper_features_aligned_batch64_seed_pipeline(seed)
        aggregate_gt_seed_results([42, 43, 44, 45, 46])
        raise SystemExit
    if "--paper-features-aligned-batch64" in sys.argv:
        run_paper_features_aligned_batch64_pipeline()
        raise SystemExit
    if "--paper-features-aligned" in sys.argv:
        run_paper_features_aligned_pipeline()
        raise SystemExit
    # if "--paper-features" in sys.argv:
    #     run_paper_features_pipeline()
    #     raise SystemExit

    run_paper_features_pipeline()

    # # source_path: where outputs get saved (matches circs.py's DATASET_PATH)
    # source_path = Path("v38/graph_transformer_baseline/dataset")
    # # source_path = Path("v38/experiments/dataset")

    # full_corpus_csv = Path("v38/data/simulated/circuits_simulated_file/statevector.csv")
    # # full_corpus_csv = Path("v38/experiments/statevector.csv")
    
    # data = pd.read_csv(full_corpus_csv)
    # sample, time_taken = generate_training_sample_execution_time(data)
    # # print("data sample : " ,sample)
    # print(f"[data-prep] done: {len(sample)} circuits converted", flush=True)
    # sample_1, non_zero_indices = refine_training_data(sample)
    # # print("data sample1 : " ,sample_1)
    # print(f"[refine] done: {len(sample_1)} circuits, {len(non_zero_indices)} non-zero features", flush=True)

    # # checkpoint before standardization -- if anything fails past this point, resume
    # # from this file instead of re-running the whole feature-extraction loop.
    # checkpoint_file = open(source_path / 'refined_checkpoint.npy', "wb")
    # pickle.dump({"sample_1": sample_1, "non_zero_indices": non_zero_indices, "time_taken": time_taken}, checkpoint_file)
    # checkpoint_file.close()
    # print(f"[checkpoint] saved refined data to {source_path / 'refined_checkpoint.npy'}", flush=True)

    # sample_2, standardization_stats = standardization_training_data(sample_1)
   
    # for i in range(len(sample_2)):
    #     sample_2[i].y = torch.log(torch.tensor([time_taken[i]], dtype=torch.float32))
    # print(f"[standardize] done: {len(sample_2)} circuits ready", flush=True)
    # # print("data sample2 : " ,sample_2)
    # file = open(source_path / 'training_data_standardization.npy', "wb")
    # pickle.dump(sample_2, file)
    # file.close()

    # # non_zero_indices + standardization_stats must be reapplied unchanged when
    # # evaluating external/QAOA test circuits later -- never recomputed on test data.
    # stats_file = open(source_path / 'standardization_stats.npy', "wb")
    # pickle.dump({
    #     "non_zero_indices": non_zero_indices,
    #     **standardization_stats,
    # }, stats_file)
    # stats_file.close()

    # training()

    # external + QAOA test sets -- the real comparison numbers against v38's zone+MLP,
    # never seen during training. Reloads the just-saved best checkpoint from disk.
    run_full_evaluation()


