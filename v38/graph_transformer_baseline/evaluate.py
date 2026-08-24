import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from qiskit import qasm3
from sklearn.metrics import r2_score
from torch_geometric.data import Batch
from torchpack.utils.config import configs

from circuit_to_dag import circ_to_dag_with_data
from feature_extraction import create_feature_dict, create_feature_dict_paper
from transformer import Simple_Model
from validate_circuit import clean_circuit

BASE = Path(__file__).parent
DEFAULT_CHECKPOINT = BASE / "model" / "parameter" / "full_features" / "checkpoint" / "best_checkpoint.pth"
DEFAULT_STATS = BASE / "dataset" / "standardization_stats.npy"
DEFAULT_CONFIG = BASE / "config.yaml"

# paper's 37-feature variant -- separate checkpoint/stats, saved by train_paper()
DEFAULT_CHECKPOINT_PAPER = BASE / "model" / "parameter" / "paper_features" / "checkpoint" / "best_checkpoint.pth"
DEFAULT_STATS_PAPER = BASE / "dataset" / "standardization_stats_paper.npy"

# zone+MLP-aligned split variants -- separate checkpoints (saved by training_aligned()/
# training_paper_aligned()), but SAME standardization stats as the non-aligned runs --
# means_gf/stds_gf are computed over the full 17,753-circuit corpus before any split
# happens, so they don't depend on which circuits ended up in train/valid/test.
DEFAULT_CHECKPOINT_ALIGNED = BASE / "model" / "parameter" / "full_features_aligned" / "checkpoint" / "best_checkpoint.pth"
DEFAULT_CHECKPOINT_PAPER_ALIGNED = BASE / "model" / "parameter" / "paper_features_aligned" / "checkpoint" / "best_checkpoint.pth"

# batch_size=32 sensitivity check on the same seed-42 aligned split (see
# training_paper_aligned_batch32() in train.py) -- separate checkpoint dir so it
# never touches the batch_size=16 run above.
DEFAULT_CHECKPOINT_PAPER_ALIGNED_BATCH32 = BASE / "model" / "parameter" / "paper_features_aligned_batch32" / "checkpoint" / "best_checkpoint.pth"

# batch_size=64 sensitivity check on the same seed-42 aligned split (see
# training_paper_aligned_batch64() in train.py) -- separate checkpoint dir so it
# never touches the batch_size=32 run above.
DEFAULT_CHECKPOINT_PAPER_ALIGNED_BATCH64 = BASE / "model" / "parameter" / "paper_features_aligned_batch64" / "checkpoint" / "best_checkpoint.pth"


def load_checkpoint_and_stats(checkpoint_path=DEFAULT_CHECKPOINT, stats_path=DEFAULT_STATS, config_path=DEFAULT_CONFIG):
    with open(stats_path, "rb") as f:
        stats = pickle.load(f)

    configs.load(str(config_path), recursive=True)
    gf_dim = len(stats["non_zero_indices"])
    model = Simple_Model(configs.model, length_of_gf=gf_dim)

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"Loaded checkpoint from epoch {ckpt['epoch']} (best_mse={ckpt['best_mse']:.6f}), gf_dim={gf_dim}")
    return model, stats


def load_checkpoint_and_stats_paper(checkpoint_path=DEFAULT_CHECKPOINT_PAPER, stats_path=DEFAULT_STATS_PAPER, config_path=DEFAULT_CONFIG):
    """Same as load_checkpoint_and_stats, pointed at the paper-features
    checkpoint/stats instead."""
    return load_checkpoint_and_stats(checkpoint_path=checkpoint_path, stats_path=stats_path, config_path=config_path)


def load_checkpoint_and_stats_aligned(checkpoint_path=DEFAULT_CHECKPOINT_ALIGNED, stats_path=DEFAULT_STATS, config_path=DEFAULT_CONFIG):
    """Same as load_checkpoint_and_stats, pointed at the zone+MLP-aligned-split
    50-feature checkpoint (trained by training_aligned()). Stats file is the same
    one full_features uses -- doesn't depend on split."""
    return load_checkpoint_and_stats(checkpoint_path=checkpoint_path, stats_path=stats_path, config_path=config_path)


def load_checkpoint_and_stats_paper_aligned(checkpoint_path=DEFAULT_CHECKPOINT_PAPER_ALIGNED, stats_path=DEFAULT_STATS_PAPER, config_path=DEFAULT_CONFIG):
    """Same as load_checkpoint_and_stats, pointed at the zone+MLP-aligned-split
    37-feature checkpoint (trained by training_paper_aligned())."""
    return load_checkpoint_and_stats(checkpoint_path=checkpoint_path, stats_path=stats_path, config_path=config_path)


def load_checkpoint_and_stats_paper_aligned_batch32(checkpoint_path=DEFAULT_CHECKPOINT_PAPER_ALIGNED_BATCH32, stats_path=DEFAULT_STATS_PAPER, config_path=DEFAULT_CONFIG):
    """Same as load_checkpoint_and_stats_paper_aligned, pointed at the
    batch_size=32 checkpoint (trained by training_paper_aligned_batch32())."""
    return load_checkpoint_and_stats(checkpoint_path=checkpoint_path, stats_path=stats_path, config_path=config_path)


def load_checkpoint_and_stats_paper_aligned_batch64(checkpoint_path=None, stats_path=DEFAULT_STATS_PAPER, config_path=DEFAULT_CONFIG, seed=42):
    """Same as load_checkpoint_and_stats_paper_aligned, pointed at the
    batch_size=64 checkpoint (trained by training_paper_aligned_batch64()).
    seed selects which weight-init seed's checkpoint to load -- parameter_name
    matches training_paper_aligned_batch64()'s naming (no suffix for seed=42)."""
    if checkpoint_path is None:
        parameter_name = "paper_features_aligned_batch64" if seed == 42 else f"paper_features_aligned_batch64_seed{seed}"
        checkpoint_path = BASE / "model" / "parameter" / parameter_name / "checkpoint" / "best_checkpoint.pth"
    return load_checkpoint_and_stats(checkpoint_path=checkpoint_path, stats_path=stats_path, config_path=config_path)


def build_example(circ_str, stats):
    """Same conversion as training (clean_circuit -> create_feature_dict -> circ_to_dag_with_data),
    but applies the SAVED non_zero_indices + standardization stats from training -- never
    recomputed here. Recomputing on test circuits (e.g. QAOA's different gate vocabulary)
    would select a different column set / different scale than the model was trained on."""
    qc = qasm3.loads(circ_str)
    qc = clean_circuit(qc)

    feat_dict = create_feature_dict(qc)
    gf_full = torch.tensor(list(feat_dict.values()), dtype=torch.float32)
    gf = gf_full[stats["non_zero_indices"]].unsqueeze(0)
    gf = (gf - stats["means_gf"]) / (1e-8 + stats["stds_gf"])

    d = circ_to_dag_with_data(qc, gf, n_qubit=25)
    d.x = (d.x - stats["means_x"]) / (1e-8 + stats["stds_x"])
    return d


def build_example_paper(circ_str, stats):
    """Same as build_example, but uses create_feature_dict_paper (37 features:
    30 gates + num_qubits + depth + 5 SupermarQ, no topology) -- must match
    whatever feature dict train_paper() used, so the eval-time non_zero_indices
    and standardization stats line up with the model's actual input."""
    qc = qasm3.loads(circ_str)
    qc = clean_circuit(qc)

    feat_dict = create_feature_dict_paper(qc)
    gf_full = torch.tensor(list(feat_dict.values()), dtype=torch.float32)
    gf = gf_full[stats["non_zero_indices"]].unsqueeze(0)
    gf = (gf - stats["means_gf"]) / (1e-8 + stats["stds_gf"])

    d = circ_to_dag_with_data(qc, gf, n_qubit=25)
    d.x = (d.x - stats["means_x"]) / (1e-8 + stats["stds_x"])
    return d


def evaluate_csv(csv_path, model, stats, out_csv=None, build_fn=build_example):
    data = pd.read_csv(csv_path)
    total = len(data)
    results = []

    for i, row in enumerate(data.itertuples(), start=1):
        circ_str = row.quantum_circuit
        true_time = row.time_taken

        d = build_fn(circ_str, stats)
        batch = Batch.from_data_list([d])
        with torch.no_grad():
            pred_log = model(batch)
        pred_time = float(torch.exp(pred_log).item())

        rel_err = abs(pred_time - true_time) / true_time
        results.append({
            "true_time": true_time,
            "pred_time": pred_time,
            "rel_err": rel_err,
            "within_15pct": rel_err <= 0.15,
        })
        if i % 100 == 0 or i == total:
            print(f"[{i}/{total}] evaluated")

    df = pd.DataFrame(results)
    n_correct = int(df["within_15pct"].sum())
    n_test = len(df)
    within_15pct = 100.0 * n_correct / n_test

    y_true = df["true_time"].values
    y_pred = df["pred_time"].values
    mse = float(np.mean((y_true - y_pred) ** 2))
    variance = float(np.var(y_true))
    nmse = mse / variance if variance > 0 else float("nan")
    r2 = float(r2_score(y_true, y_pred))

    summary = {
        "n_correct": n_correct, "n_test": n_test, "within_15pct": within_15pct,
        "mse": mse, "nmse": nmse, "r2": r2,
    }
    print("Summary:", summary)

    if out_csv:
        out_csv = Path(out_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_csv, index=False)
        summary_path = out_csv.with_name(out_csv.stem + "_summary.csv")
        pd.DataFrame([summary]).to_csv(summary_path, index=False)
        print(f"Saved per-circuit results to {out_csv}")
        print(f"Saved summary to {summary_path}")

    return summary


def run_full_evaluation():
    """The real comparison numbers -- external + QAOA test sets, never seen during
    training. Called from execution.py right after training(), and also runnable
    standalone (python evaluate.py) once a checkpoint already exists on disk."""
    model, stats = load_checkpoint_and_stats()
    results_dir = BASE / "results_50features"

    # print("=== External test ===")
    # external_summary = evaluate_csv(
    #     BASE.parent / "data" / "simulated" / "circuits_for_test_simulated_file" / "statevector.csv",
    #     model, stats, out_csv=results_dir / "external_test_results.csv",
    # )
    # print("=== QAOA test (p1-12) ===")
    # qaoa_summary = evaluate_csv(
    #     BASE.parent / "data" / "simulated" / "circuit_for_test_qaoa_p1-12_n2-25_simulated_file" / "statevector.csv",
    #     model, stats, out_csv=results_dir / "qaoa_test_results.csv",
    # )
    # print("=== QAOA MQT (n2-25, full features) ===")
    # qaoa_MQT_summary = evaluate_csv(
    #     BASE.parent / "data" / "simulated" / "circuit_for_test_qaoa_MQT_n2-25_simulated_file" / "statevector.csv",
    #     model, stats, out_csv=results_dir / "qaoa_MQT_test_results_paper.csv",
    #     build_fn=build_example,
    # )
    # return qaoa_MQT_summary

    print("=== Circuits Baseline MQT (n2-25, paper features) ===")
    circuits_MQT_summary_baseline = evaluate_csv(
        BASE.parent / "data" / "simulated" / "circuits_for_MQT_baseline_simulated_file" / "statevector.csv",
        model, stats, out_csv=results_dir / "circuit_MQT_test_results_paper.csv",
        build_fn=build_example,
    )
    return circuits_MQT_summary_baseline
    # return external_summary, qaoa_summary


def run_full_evaluation_paper():
    """Same as run_full_evaluation(), but for the paper's 37-feature variant --
    separate checkpoint/stats, separate output files, build_example_paper for
    feature extraction. Called from execution.py's run_paper_features_pipeline()
    right after training_paper()."""
    model, stats = load_checkpoint_and_stats_paper()
    results_dir = BASE / "results_37_feature"

    # print("=== External test (paper features) ===")
    # external_summary = evaluate_csv(
    #     BASE.parent / "data" / "simulated" / "circuits_for_test_simulated_file" / "statevector.csv",
    #     model, stats, out_csv=results_dir / "external_test_results_paper.csv",
    #     build_fn=build_example_paper,
    # )
    # print("=== QAOA test (p1-12, paper features) ===")
    # qaoa_summary = evaluate_csv(
    #     BASE.parent / "data" / "simulated" / "circuit_for_test_qaoa_p1-12_n2-25_simulated_file" / "statevector.csv",
    #     model, stats, out_csv=results_dir / "qaoa_test_results_paper.csv",
    #     build_fn=build_example_paper,
    # )
    # print("=== QAOA MQT (n2-25, paper features) ===")
    # qaoa_MQT_summary = evaluate_csv(
    #     BASE.parent / "data" / "simulated" / "circuit_for_test_qaoa_MQT_n2-25_simulated_file" / "statevector.csv",
    #     model, stats, out_csv=results_dir / "qaoa_MQT_test_results_paper.csv",
    #     build_fn=build_example_paper,
    # )
    # return qaoa_MQT_summary

    print("=== Circuits Baseline MQT (n2-25, paper features) ===")
    circuits_MQT_summary_baseline = evaluate_csv(
        BASE.parent / "data" / "simulated" / "circuits_for_MQT_baseline_simulated_file" / "statevector.csv",
        model, stats, out_csv=results_dir / "circuit_MQT_test_results_paper.csv",
        build_fn=build_example_paper,
    )
    return circuits_MQT_summary_baseline
    # return external_summary, qaoa_summary,qaoa_MQT_summary

    


def run_full_evaluation_aligned():
    """50-feature, zone+MLP-aligned-split checkpoint, all 4 test sets in one go:
    external, QAOA p1-12, QAOA MQT (29 circuits), baseline MQT (205 circuits,
    general MQT Bench algorithms). Saves to results_50features_aligned/."""
    model, stats = load_checkpoint_and_stats_aligned()
    results_dir = BASE / "results_50features_aligned"

    print("=== External test (50 features, aligned split) ===")
    external_summary = evaluate_csv(
        BASE.parent / "data" / "simulated" / "circuits_for_test_simulated_file" / "statevector.csv",
        model, stats, out_csv=results_dir / "external_test_results.csv",
        build_fn=build_example,
    )
    print("=== QAOA test p1-12 (50 features, aligned split) ===")
    qaoa_summary = evaluate_csv(
        BASE.parent / "data" / "simulated" / "circuit_for_test_qaoa_p1-12_n2-25_simulated_file" / "statevector.csv",
        model, stats, out_csv=results_dir / "qaoa_test_results.csv",
        build_fn=build_example,
    )
    print("=== QAOA MQT, 29 circuits (50 features, aligned split) ===")
    qaoa_MQT_summary = evaluate_csv(
        BASE.parent / "data" / "simulated" / "circuit_for_test_qaoa_MQT_n2-25_simulated_file" / "statevector.csv",
        model, stats, out_csv=results_dir / "qaoa_MQT_test_results.csv",
        build_fn=build_example,
    )
    print("=== Baseline MQT, 205 circuits (50 features, aligned split) ===")
    circuits_MQT_summary_baseline = evaluate_csv(
        BASE.parent / "data" / "simulated" / "circuits_for_MQT_baseline_simulated_file" / "statevector.csv",
        model, stats, out_csv=results_dir / "circuit_MQT_test_results.csv",
        build_fn=build_example,
    )
    return external_summary, qaoa_summary, qaoa_MQT_summary, circuits_MQT_summary_baseline


def run_full_evaluation_paper_aligned():
    """37-feature (paper's), zone+MLP-aligned-split checkpoint, all 4 test sets.
    Saves to results_37_feature_aligned/."""
    model, stats = load_checkpoint_and_stats_paper_aligned()
    results_dir = BASE / "results_37_feature_aligned"

    print("=== External test (37 features, aligned split) ===")
    external_summary = evaluate_csv(
        BASE.parent / "data" / "simulated" / "circuits_for_test_simulated_file" / "statevector.csv",
        model, stats, out_csv=results_dir / "external_test_results_paper.csv",
        build_fn=build_example_paper,
    )
    print("=== QAOA test p1-12 (37 features, aligned split) ===")
    qaoa_summary = evaluate_csv(
        BASE.parent / "data" / "simulated" / "circuit_for_test_qaoa_p1-12_n2-25_simulated_file" / "statevector.csv",
        model, stats, out_csv=results_dir / "qaoa_test_results_paper.csv",
        build_fn=build_example_paper,
    )
    print("=== QAOA MQT, 29 circuits (37 features, aligned split) ===")
    qaoa_MQT_summary = evaluate_csv(
        BASE.parent / "data" / "simulated" / "circuit_for_test_qaoa_MQT_n2-25_simulated_file" / "statevector.csv",
        model, stats, out_csv=results_dir / "qaoa_MQT_test_results_paper.csv",
        build_fn=build_example_paper,
    )
    print("=== Baseline MQT, 205 circuits (37 features, aligned split) ===")
    circuits_MQT_summary_baseline = evaluate_csv(
        BASE.parent / "data" / "simulated" / "circuits_for_MQT_baseline_simulated_file" / "statevector.csv",
        model, stats, out_csv=results_dir / "circuit_MQT_test_results_paper.csv",
        build_fn=build_example_paper,
    )
    return external_summary, qaoa_summary, qaoa_MQT_summary, circuits_MQT_summary_baseline


def run_full_evaluation_paper_aligned_batch32():
    """Same as run_full_evaluation_paper_aligned(), but evaluates the
    batch_size=32 checkpoint (trained by training_paper_aligned_batch32()).
    Saves to results_37_feature_aligned_batch32/, separate from the
    batch_size=16 run's results_37_feature_aligned/."""
    model, stats = load_checkpoint_and_stats_paper_aligned_batch32()
    results_dir = BASE / "results_37_feature_aligned_batch32"

    print("=== External test (37 features, aligned split, batch_size=32) ===")
    external_summary = evaluate_csv(
        BASE.parent / "data" / "simulated" / "circuits_for_test_simulated_file" / "statevector.csv",
        model, stats, out_csv=results_dir / "external_test_results_paper.csv",
        build_fn=build_example_paper,
    )
    print("=== QAOA test p1-12 (37 features, aligned split, batch_size=32) ===")
    qaoa_summary = evaluate_csv(
        BASE.parent / "data" / "simulated" / "circuit_for_test_qaoa_p1-12_n2-25_simulated_file" / "statevector.csv",
        model, stats, out_csv=results_dir / "qaoa_test_results_paper.csv",
        build_fn=build_example_paper,
    )
    print("=== QAOA MQT, 29 circuits (37 features, aligned split, batch_size=32) ===")
    qaoa_MQT_summary = evaluate_csv(
        BASE.parent / "data" / "simulated" / "circuit_for_test_qaoa_MQT_n2-25_simulated_file" / "statevector.csv",
        model, stats, out_csv=results_dir / "qaoa_MQT_test_results_paper.csv",
        build_fn=build_example_paper,
    )
    print("=== Baseline MQT, 205 circuits (37 features, aligned split, batch_size=32) ===")
    circuits_MQT_summary_baseline = evaluate_csv(
        BASE.parent / "data" / "simulated" / "circuits_for_MQT_baseline_simulated_file" / "statevector.csv",
        model, stats, out_csv=results_dir / "circuit_MQT_test_results_paper.csv",
        build_fn=build_example_paper,
    )
    return external_summary, qaoa_summary, qaoa_MQT_summary, circuits_MQT_summary_baseline


def run_full_evaluation_paper_aligned_batch64(seed=42):
    """Same as run_full_evaluation_paper_aligned(), but evaluates the
    batch_size=64 checkpoint (trained by training_paper_aligned_batch64()).
    Saves to results_37_feature_aligned_batch64/ (seed=42) or
    results_37_feature_aligned_batch64_seed{seed}/ (other seeds) -- separate
    from the batch_size=16 run's results_37_feature_aligned/."""
    model, stats = load_checkpoint_and_stats_paper_aligned_batch64(seed=seed)
    dir_suffix = "" if seed == 42 else f"_seed{seed}"
    results_dir = BASE / f"results_37_feature_aligned_batch64{dir_suffix}"

    print(f"=== External test (37 features, aligned split, batch_size=64, seed={seed}) ===")
    external_summary = evaluate_csv(
        BASE.parent / "data" / "simulated" / "circuits_for_test_simulated_file" / "statevector.csv",
        model, stats, out_csv=results_dir / "external_test_results_paper.csv",
        build_fn=build_example_paper,
    )
    print(f"=== QAOA test p1-12 (37 features, aligned split, batch_size=64, seed={seed}) ===")
    qaoa_summary = evaluate_csv(
        BASE.parent / "data" / "simulated" / "circuit_for_test_qaoa_p1-12_n2-25_simulated_file" / "statevector.csv",
        model, stats, out_csv=results_dir / "qaoa_test_results_paper.csv",
        build_fn=build_example_paper,
    )
    print(f"=== QAOA MQT, 29 circuits (37 features, aligned split, batch_size=64, seed={seed}) ===")
    qaoa_MQT_summary = evaluate_csv(
        BASE.parent / "data" / "simulated" / "circuit_for_test_qaoa_MQT_n2-25_simulated_file" / "statevector.csv",
        model, stats, out_csv=results_dir / "qaoa_MQT_test_results_paper.csv",
        build_fn=build_example_paper,
    )
    print(f"=== Baseline MQT, 205 circuits (37 features, aligned split, batch_size=64, seed={seed}) ===")
    circuits_MQT_summary_baseline = evaluate_csv(
        BASE.parent / "data" / "simulated" / "circuits_for_MQT_baseline_simulated_file" / "statevector.csv",
        model, stats, out_csv=results_dir / "circuit_MQT_test_results_paper.csv",
        build_fn=build_example_paper,
    )
    return external_summary, qaoa_summary, qaoa_MQT_summary, circuits_MQT_summary_baseline


if __name__ == "__main__":
    run_full_evaluation()
