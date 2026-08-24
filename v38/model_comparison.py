from pathlib import Path
import json
import pandas as pd
from train_multi_model import build_feature_dataframe_cached, train_all_with_summary,save_feature_cols_files,run_external_test   # add to imports at top


def run_full_pipeline_for_seed(seed, submodel):
    """Full zone+MLP pipeline (train all 4 feature sets + evaluate all 4 test
    sets) for a given weight-init seed, saved under its own submodel folder.
    Reuses the existing K-means clustering/features_cache from
    7model_4d_dimension/properties -- zone membership doesn't depend on seed,
    only weight init does. Split stays fixed at random_state=42 always."""
    properties_dir = Path("v38/multi_models/7model_4d_dimension/properties")
    cache_path = properties_dir / "features_cache.pkl"
    new_csv_path = properties_dir / "dataset_with_zones.csv"
    features_df = build_feature_dataframe_cached(new_csv_path, cache_path)

    train_all_with_summary(features_df, submodel=submodel, seed=seed)
    zone_boundaries = json.loads((properties_dir / "zone_boundaries.json").read_text())
    save_feature_cols_files(submodel=submodel)

    test_files = [
        ("v38/data/simulated/circuits_for_test_simulated_file/statevector.csv", "external_test_4d_dimension"),
        ("v38/data/simulated/circuit_for_test_qaoa_p1-12_n2-25_simulated_file/statevector.csv", "circuit_for_test_qaoa_p1-12_n2-25_simulated_file_4d_dimension"),
        ("v38/data/simulated/circuit_for_test_qaoa_MQT_n2-25_simulated_file/statevector.csv", "circuit_for_test_qaoa_MQT_n2-25_simulated_file_4d_dimension"),
        ("v38/data/simulated/circuits_for_MQT_baseline_simulated_file/statevector.csv", "circuit_for_test_MQT_n2-25_baseline_simulated_file_4d_dimension"),
    ]
    for test_path, out_name in test_files:
        run_external_test(test_path=test_path, out_name=out_name, zone_boundaries=zone_boundaries, submodel=submodel)

def aggregate_seed_results(submodels, out_name="seed_aggregate"):
   
    files_to_aggregate = {
        "internal": ["results_summary.csv"],
        "external": ["external_test_4d_dimension_summary.csv"],
        "qaoa_p1-12": ["circuit_for_test_qaoa_p1-12_n2-25_simulated_file_4d_dimension_summary.csv"],
        "qaoa_MQT": [
            "circuit_for_test_qaoa_MQT_n2-25_simulated_file_4d_dimension_summary.csv",
            "circuit_for_test_qaoa_MQT_n2-25_simulated_file_summary.csv",
        ],
        "baseline_MQT": ["circuit_for_test_MQT_n2-25_baseline_simulated_file_4d_dimension_summary.csv"],
    }
    rows = []
    for test_name, filenames in files_to_aggregate.items():
        dfs = []
        for sm in submodels:
            for filename in filenames:
                path = Path("v38/multi_models") / sm / filename
                if path.exists():
                    dfs.append(pd.read_csv(path))
                    break
            else:
                print(f"WARNING: no {test_name} file found for {sm} (tried {filenames})")
        combined = pd.concat(dfs, keys=range(len(dfs)))
        for feature_set, group in combined.groupby("feature_set"):
            for metric in ["within_15pct", "mse", "nmse", "r2"]:
                if metric not in group.columns:
                    continue
                values = group[metric].dropna()
                rows.append({
                    "test": test_name, "feature_set": feature_set, "metric": metric,
                    "mean": round(values.mean(), 4),
                    "std": round(values.std(), 4),
                    "n_seeds": len(values),
                })
    out_df = pd.DataFrame(rows)
    out_path = Path("v38/multi_models") / f"{out_name}.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved seed aggregate to {out_path}")
    return out_df


if __name__ == "__main__":

    for seed in [42,43,44, 45, 46]:  # 43 done separately (training succeeded, only eval step had wrong test paths -- fixed and re-run standalone)
        run_full_pipeline_for_seed(seed, submodel=f"7model_4d_dimension_seed{seed}")
    aggregate_seed_results([
        "7model_4d_dimension_seed42",          # seed 42 (the original)
        "7model_4d_dimension_seed43",
        "7model_4d_dimension_seed44",
        "7model_4d_dimension_seed45",
        "7model_4d_dimension_seed46",
    ])
    