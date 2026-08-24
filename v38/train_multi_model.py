import pickle
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from qiskit import qasm3
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from k_means_cluster_dataset import  calculate_k_means_by_feature
from mlp import MLPPredictor
from feature_extraction import create_feature_dict
from validate_circuit import clean_circuit
from sklearn.metrics import r2_score   # add to imports at top
from k_means_cluster_dataset import FEATURE_SETS_FOR_CLUSTERING
EPOCHS    = 500
LR        = 1e-3
DEVICE    = torch.device("cuda" if torch.cuda.is_available() else "cpu")



from utils import get_canonical_gates

GATE_COLS      = get_canonical_gates()  # 30
ALWAYS_COLS    = GATE_COLS + ["num_qubits", "depth"]                                # 32, always included

BASIC_COLS     = ["total_gates", "n_single_qubit", "n_two_qubit", "n_three_qubit",
                  "n_four_qubit", "n_five_qubit", "nd_blocks"]                       # 7
TOPO_COLS      = ["two_qubit_density", "n_unique_pairs", "entanglement_width",
                  "qubit_degree_max", "qubit_degree_avg", "qubit_degree_std",
                  "diameter", "avg_pair_interactions"]                              # 8
SUPERMARQ_COLS = ["program_communication", "critical_depth", "entanglement_ratio",
                  "parallelism", "liveness"]                                        # 5

FEATURE_SETS = {
    "topo_supermar":   ALWAYS_COLS + TOPO_COLS + SUPERMARQ_COLS,           # 32 + 8 + 5 = 45                   # 32 + 7  = 39
    "basic_topo": ALWAYS_COLS + BASIC_COLS + TOPO_COLS,                    # 39 + 8  = 47
    "full":       ALWAYS_COLS + BASIC_COLS + TOPO_COLS + SUPERMARQ_COLS,   # 47 + 5  = 52
    "supermarq":  ALWAYS_COLS + SUPERMARQ_COLS,                            # 32 + 5  = 37
}
DROPPED_IN_TRAINING = {"n_four_qubit", "n_five_qubit"}  # from the actual training run's printed log

def save_feature_cols_files(submodel):
    out_dir = Path(__file__).parent
    models_dir = out_dir / "multi_models" / submodel
    for feature_set, cols in FEATURE_SETS.items():
        actual_cols = [c for c in cols if c not in DROPPED_IN_TRAINING]
        path = models_dir / feature_set / "feature_cols.json"
        path.write_text(json.dumps(actual_cols))
        print(f"{feature_set}: saved {len(actual_cols)} feature_cols to {path}")


def build_feature_dataframe_cached(csv_path, cache_path=None):
    """Same as build_feature_dataframe, but saves/reloads from a pickle so the
    expensive per-circuit feature extraction only ever runs once."""
    cache_path = Path(cache_path) if cache_path else Path(str(csv_path) + ".features_cache.pkl")
    if cache_path.exists():
        print(f"Loading cached features from {cache_path}")
        return pd.read_pickle(cache_path)

    features_df = build_feature_dataframe(csv_path)
    features_df.to_pickle(cache_path)
    print(f"Cached features to {cache_path}")
    return features_df


def build_feature_dataframe(csv_path):
    data = pd.read_csv(csv_path)
    total = len(data)

    feature_rows = []
    for idx, items in enumerate(data.itertuples(), start=1):
        qc = qasm3.loads(items.quantum_circuit)
        qc = clean_circuit(qc)
        feature_rows.append(create_feature_dict(qc))
        if idx % 200 == 0 or idx == total:
            print(f"[features] [{idx}/{total}]")

    features_df = pd.DataFrame(feature_rows)
    print(f"Feature dataframe : {features_df}")
    print(f"Feature dataframe shape: {features_df.shape}")
    # drop any feature column that's zero for every circuit — same idea as refine_training_data
    nonzero_cols = [c for c in features_df.columns if (features_df[c] != 0).any()]
    dropped = set(features_df.columns) - set(nonzero_cols)
    if dropped:
        print(f"Dropping always-zero columns: {sorted(dropped)}")
    features_df = features_df[nonzero_cols]
    features_df["time_taken"] = data["time_taken"].values
    print(f"Remaining features dataframe shape: {features_df.shape}")
    if "zone" in data.columns:
        features_df["zone"] = data["zone"].values
    return features_df

def build_feature_dataframe_for_test(csv_path):
    """Same as build_feature_dataframe, but keeps ALL 52 raw columns —
    no independent zero-dropping, since test circuits (e.g. QAOA) can have a
    genuinely different gate vocabulary than training, which would cause a
    different set of columns to survive if dropped independently."""
    data = pd.read_csv(csv_path)
    total = len(data)
    feature_rows = []
    for idx, items in enumerate(data.itertuples(), start=1):
        qc = qasm3.loads(items.quantum_circuit)
        qc = clean_circuit(qc)
        feature_rows.append(create_feature_dict(qc))
        if idx % 200 == 0 or idx == total:
            print(f"[features] [{idx}/{total}]")
    
    features_df = pd.DataFrame(feature_rows)
    if "time_taken" in data.columns:
        features_df["time_taken"] = data["time_taken"].values
    if "zone" in data.columns:
        features_df["zone"] = data["zone"].values
    return features_df


def within_pct(y_true, y_pred, threshold=0.15):
    mask = y_true != 0
    rel_err = np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])
    return float(np.mean(rel_err <= threshold) * 100)


def get_zone_config(zone, count, span):
    """Dynamically compute hyperparameters from zone data characteristics."""
    if count < 200:
        batch_size = 16
    elif count < 500:
        batch_size = 32
    elif count < 1000:
        batch_size = 48
    else:
        batch_size = 64

    if count < 300:
        dropout = 0.1
    elif count < 700:
        dropout = 0.15
    else:
        dropout = 0.2

    if count < 300:
        patience = 100
    elif count < 700:
        patience = 75
    else:
        patience = 50

    if span > 12.0:
        hidden_dims = [256, 128, 64]
    elif span > 8.0:
        hidden_dims = [192, 96, 48]
    else:
        hidden_dims = [128, 64, 32]

    criterion = nn.MSELoss()
    loss_name = "MSE"

    if count < 300:    lr = 5e-4
    elif count < 700:  lr = 8e-4
    elif count < 1200: lr = 1.2e-3
    else:              lr = 1.5e-3

    if span > 40.0:    weight_decay = 2e-3
    elif span > 12.0:  weight_decay = 2e-4
    else:              weight_decay = 2e-5

    return {
        "batch_size": batch_size, "dropout": dropout, "patience": patience,
        "hidden_dims": hidden_dims, "criterion": criterion, "loss_name": loss_name,
        "lr": lr, "weight_decay": weight_decay,
    }

def train_zone(zone, df_zone, feature_cols, models_dir, seed=42):
    torch.manual_seed(seed)
    # np.random.seed(42)

    count = len(df_zone)
    y_raw = df_zone["time_taken"].values.astype(np.float32)
    span  = float(y_raw.max() / y_raw.min()) if y_raw.min() > 0 else 1.0

    cfg = get_zone_config(zone, count, span)

    print(f"{'='*55}")
    print(f"Zone {zone} — {count} circuits  span={span:.1f}x  (device: {DEVICE})")
    print(f"{'='*55}")

    X = df_zone[feature_cols].values.astype(np.float32)
    y = np.log(y_raw)

    print(f"[Zone {zone}] time_taken: min={y_raw.min():.4f}  max={y_raw.max():.4f}")
    print(f"[Zone {zone}] Config -> batch={cfg['batch_size']}  dropout={cfg['dropout']}  "
          f"hidden={cfg['hidden_dims']}  lr={cfg['lr']:.1e}  wd={cfg['weight_decay']:.1e}")

    # 60% train / 20% val / 20% test — three separate groups, nothing reused for two jobs
    X_train, X_temp, y_train, y_temp, y_raw_train, y_raw_temp = train_test_split(
        X, y, y_raw, test_size=0.4, random_state=42)
    
    X_val, X_test, y_val, y_test, y_raw_val, y_raw_test = train_test_split(
        X_temp, y_temp, y_raw_temp, test_size=0.5, random_state=42)
    print(f"[Zone {zone}] Train={len(X_train)}  Val={len(X_val)}  Test={len(X_test)}")

    scaler   = StandardScaler()
    X_train  = scaler.fit_transform(X_train)
    X_val    = scaler.transform(X_val)
    X_test   = scaler.transform(X_test)

    scaler_path = models_dir / f"scaler_{zone.lower()}.pkl"
    with scaler_path.open("wb") as f:
        pickle.dump(scaler, f)

    def to_t(a): return torch.tensor(a, dtype=torch.float32).to(DEVICE)

    train_dl = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(to_t(X_train), to_t(y_train)),
        batch_size=cfg["batch_size"], shuffle=True, drop_last=True)
    X_val_t, y_val_t = to_t(X_val), to_t(y_val)
    X_test_t = to_t(X_test)

    model     = MLPPredictor(input_dim=len(feature_cols), hidden_dims=cfg["hidden_dims"],
                             dropout=cfg["dropout"]).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-7)
    criterion = cfg["criterion"]

    best_val_loss, best_state, patience_ctr = float("inf"), None, 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        for xb, yb in train_dl:
            optimizer.zero_grad()
            criterion(model(xb), yb).backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_val_t), y_val_t).item()   # <- val, not test

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_ctr = 0
        else:
            patience_ctr += 1

        if epoch % 20 == 0:
            print(f"[Zone {zone}] Epoch {epoch:3d}/{EPOCHS}  val_loss={val_loss:.6f}  best={best_val_loss:.6f}")

        if patience_ctr >= cfg["patience"]:
            print(f"[Zone {zone}] Early stop at epoch {epoch}")
            break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        y_pred = np.clip(np.exp(model(X_test_t).cpu().numpy()), 0, None)   # <- test, touched only here

    mape = within_pct(y_raw_test, y_pred)
    n_correct = int(np.sum(np.abs((y_raw_test - y_pred) / y_raw_test) <= 0.15))
    n_test = len(y_raw_test)
    status = "PASS" if mape >= 85.0 else "FAIL"
    print(f"[Zone {zone}] Within 15%: {n_correct}/{n_test} ({mape:.2f}%)  {status}")

    model_path = models_dir / f"zone_{zone.lower()}.pt"
    torch.save({"zone": zone, "state_dict": best_state,
                "input_dim": len(feature_cols), "hidden_dims": cfg["hidden_dims"]}, str(model_path))
    print(f"[Zone {zone}] Model saved: {model_path}")
    return mape, n_correct, n_test, y_raw_test, y_pred

def append_column_to_csv(csv_file,output_file):

    # Read the existing CSV file into a DataFrame
    df = pd.read_csv(csv_file)
    features_df = build_feature_dataframe(csv_file)
    # keep "depth" -- original csv only has "num_depth" under a different name, so dropping
    # "depth" here silently excluded it from training entirely. num_qubits/time_taken are safe
    # to drop since the original csv already has those exact same column names.
    features_df = features_df.drop(columns=["num_qubits","time_taken"])
    print("\nBefore adding:\n")
    print(df.iloc[0])

    # tack everything build_feature_dataframe returns on after the existing columns, no filtering
    df = pd.concat([df.reset_index(drop=True), features_df.reset_index(drop=True)], axis=1)

    print("\nAfter adding:\n")
    print(df.iloc[0])

    # Save the updated DataFrame back to the CSV file
    df.to_csv(output_file, index=False)
    print(f"Appended features to {output_file} and saved successfully.")



def main(features_df, feature_set="full", submodel="1model_full_dimension", seed=42):
    out_dir = Path(__file__).parent
    models_dir = out_dir / "multi_models" / submodel / feature_set
    # models_dir = out_dir / "multi_models" / feature_set
    models_dir.mkdir(parents=True, exist_ok=True)

    all_cols = [c for c in features_df.columns if c not in ("time_taken", "zone")]
    feature_cols = [c for c in FEATURE_SETS[feature_set] if c in all_cols]
    print(f"Feature set '{feature_set}': using {len(feature_cols)} features")
    print(f"Zone distribution: {features_df['zone'].value_counts().to_dict()}")

    rows = []
    all_y_true, all_y_pred = [], []
    for zone in sorted(features_df["zone"].unique()):
        zone_df = features_df[features_df["zone"] == zone].reset_index(drop=True)
        y_raw = zone_df["time_taken"].values
        span = float(y_raw.max() / y_raw.min())

        mape, n_correct, n_test, y_raw_test, y_pred = train_zone(zone, zone_df, feature_cols, models_dir, seed=seed)

        rows.append({
            "feature_set": feature_set,
            "zone": zone,
            "n_circuits": len(zone_df),
            "span": round(span, 1),
            "n_features": len(feature_cols),
            "n_correct": n_correct,
            "n_test": n_test,
            "within_15pct": round(mape, 2),
            "status": "PASS" if mape >= 85.0 else "FAIL",
        })
        all_y_true.append(y_raw_test)
        all_y_pred.append(y_pred)

    results_df = pd.DataFrame(rows)
    results_path = out_dir / "multi_models" / submodel / f"results_{feature_set}.csv"
    results_df.to_csv(results_path, index=False)
    print(f"Saved results to {results_path}")

    print("*" * 90)

    # feature-set-level summary: pool ALL zones' test predictions together for MSE/NMSE/R2
    all_y_true = np.concatenate(all_y_true)
    all_y_pred = np.concatenate(all_y_pred)
    overall_mape = within_pct(all_y_true, all_y_pred)
    overall_mse = float(np.mean((all_y_true - all_y_pred) ** 2))
    overall_variance = float(np.var(all_y_true))
    overall_nmse = overall_mse / overall_variance if overall_variance > 0 else float("nan")
    return {
        "feature_set": feature_set,
        "n_correct": int(np.sum(np.abs((all_y_true - all_y_pred) / all_y_true) <= 0.15)),
        "n_test": len(all_y_true),
        "within_15pct": round(overall_mape, 2),
        "mse": round(overall_mse, 6),
        "nmse": round(overall_nmse, 6),
        "r2": round(float(r2_score(all_y_true, all_y_pred)), 4),
    }


def train_all_with_summary(features_df, submodel, seed=42):
    summary_rows = [main(features_df, feature_set=fs, submodel=submodel, seed=seed) for fs in FEATURE_SETS]
    summary_df = pd.DataFrame(summary_rows)
    summary_path = Path(__file__).parent / "multi_models" / submodel / "results_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"Saved feature-set summary to {summary_path}")




def recompute_results(features_df, feature_set, submodel="7model_full_dimension"):
    """Reproduce each zone's original test split (same random_state=42) and re-evaluate
    the ALREADY-TRAINED model/scaler — no retraining. Used to backfill n_correct/n_test/
    mse/nmse/r2 columns into results_{feature_set}.csv without rerunning training."""
    out_dir = Path(__file__).parent
    models_dir = out_dir / "multi_models" / submodel / feature_set
    feature_cols = json.loads((models_dir / "feature_cols.json").read_text())

    rows = []
    all_y_true, all_y_pred = [], []
    for zone in sorted(features_df["zone"].unique()):
        zone_df = features_df[features_df["zone"] == zone].reset_index(drop=True)
        y_raw = zone_df["time_taken"].values.astype(np.float32)
        span = float(y_raw.max() / y_raw.min())

        X = zone_df[feature_cols].values.astype(np.float32)
        y = np.log(y_raw)

        X_train, X_temp, y_train, y_temp, y_raw_train, y_raw_temp = train_test_split(
            X, y, y_raw, test_size=0.4, random_state=42)
        X_val, X_test, y_val, y_test, y_raw_val, y_raw_test = train_test_split(
            X_temp, y_temp, y_raw_temp, test_size=0.5, random_state=42)

        scaler_path = models_dir / f"scaler_{zone.lower()}.pkl"
        model_path = models_dir / f"zone_{zone.lower()}.pt"
        with scaler_path.open("rb") as f:
            scaler = pickle.load(f)
        X_test_scaled = scaler.transform(X_test)

        ckpt = torch.load(model_path, weights_only=False)
        model = MLPPredictor(input_dim=ckpt["input_dim"], hidden_dims=ckpt["hidden_dims"])
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        with torch.no_grad():
            y_pred = np.clip(np.exp(model(torch.tensor(X_test_scaled, dtype=torch.float32)).numpy()), 0, None)

        mape = within_pct(y_raw_test, y_pred)
        n_correct = int(np.sum(np.abs((y_raw_test - y_pred) / y_raw_test) <= 0.15))
        n_test = len(y_raw_test)

        rows.append({
            "feature_set": feature_set, "zone": zone, "n_circuits": len(zone_df),
            "span": round(span, 1), "n_features": len(feature_cols),
            "n_correct": n_correct, "n_test": n_test,
            "within_15pct": round(mape, 2),
            "status": "PASS" if mape >= 85.0 else "FAIL",
        })
        print(f"[{feature_set}] {zone}: {n_correct}/{n_test} ({mape:.2f}%)")
        all_y_true.append(y_raw_test)
        all_y_pred.append(y_pred)

    results_df = pd.DataFrame(rows)
    results_path = out_dir / "multi_models" / submodel / f"results_{feature_set}.csv"
    results_df.to_csv(results_path, index=False)
    print(f"Recomputed results saved to {results_path}")

    # feature-set-level summary: pool ALL zones' test predictions together for MSE/NMSE/R2
    all_y_true = np.concatenate(all_y_true)
    all_y_pred = np.concatenate(all_y_pred)
    overall_mape = within_pct(all_y_true, all_y_pred)
    overall_mse = float(np.mean((all_y_true - all_y_pred) ** 2))
    overall_variance = float(np.var(all_y_true))
    overall_nmse = overall_mse / overall_variance if overall_variance > 0 else float("nan")
    return {
        "feature_set": feature_set,
        "n_correct": int(np.sum(np.abs((all_y_true - all_y_pred) / all_y_true) <= 0.15)),
        "n_test": len(all_y_true),
        "within_15pct": round(overall_mape, 2),
        "mse": round(overall_mse, 6),
        "nmse": round(overall_nmse, 6),
        "r2": round(float(r2_score(all_y_true, all_y_pred)), 4),
    }


def recompute_all_with_summary(features_df, submodel="7model_full_dimension"):
    summary_rows = [recompute_results(features_df, fs, submodel=submodel) for fs in FEATURE_SETS]
    summary_df = pd.DataFrame(summary_rows)
    summary_path = Path(__file__).parent / "multi_models" / submodel / "results_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"Saved feature-set summary to {summary_path}")



def route_to_zone(feature_dict, zone_boundaries):

    feature_cols = zone_boundaries["feature_cols"]
    x = np.array([[feature_dict[c] for c in feature_cols]])
    mean = np.array(zone_boundaries["scaler_mean"])[1:]
    scale = np.array(zone_boundaries["scaler_scale"])[1:]
    x_scaled = (x - mean) / scale
    centers = np.array(zone_boundaries["kmeans_centers"])[:, 1:]
    dists = np.linalg.norm(centers - x_scaled, axis=1)
    zone_idx = int(np.argmin(dists))
    return zone_boundaries["zone_names"][zone_idx]

def evaluate_feature_set(features_df, feature_set, models_dir):
    feature_cols = json.loads((models_dir / feature_set / "feature_cols.json").read_text())
    results = []
    for _, row in features_df.iterrows():
        zone = row["zone"]
        scaler_path = models_dir / feature_set / f"scaler_{zone.lower()}.pkl"
        model_path = models_dir / feature_set / f"zone_{zone.lower()}.pt"
        if not scaler_path.exists() or not model_path.exists():
            continue

        with scaler_path.open("rb") as f:
            scaler = pickle.load(f)
        ckpt = torch.load(model_path, weights_only=False)

        x = row[feature_cols].values.astype(np.float32).reshape(1, -1)
        x_scaled = scaler.transform(x)

        model = MLPPredictor(input_dim=ckpt["input_dim"], hidden_dims=ckpt["hidden_dims"])
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        with torch.no_grad():
            pred_log = model(torch.tensor(x_scaled, dtype=torch.float32))
            pred_time = float(np.exp(pred_log.item()))

        true_time = row["time_taken"]
        rel_err = abs(pred_time - true_time) / true_time
        results.append({
            "zone": zone, "num_qubits": row["num_qubits"], "depth": row["depth"],
            "true_time": true_time, "pred_time": pred_time,
            "rel_err": rel_err, "within_15pct": rel_err <= 0.15,
        })
    return pd.DataFrame(results)

def run_external_test(test_path, out_name,zone_boundaries,submodel):
    out_dir = Path(__file__).parent
    models_dir = out_dir / "multi_models" / submodel
    #Perform External test
   
    csv_path = test_path
    print(f"Building features for external test set: {csv_path}")
    features_df = build_feature_dataframe_for_test(csv_path)

    features_df["zone"] = features_df.apply(
        lambda r: route_to_zone(r, zone_boundaries), axis=1
    )
    print(f"Loaded {len(features_df)} external circuits")
    print(f"Zone routing distribution: {features_df['zone'].value_counts().to_dict()}")

    all_per_zone_rows = []
    all_per_circuit_rows = []
    summary_rows = []
    for feature_set in FEATURE_SETS:
        print(f"\nEvaluating feature_set='{feature_set}'...")
        res = evaluate_feature_set(features_df, feature_set, models_dir)

        n_correct = int(res["within_15pct"].sum())
        n_total = len(res)
        print(f"  {feature_set}: {n_correct}/{n_total} correct ({n_correct/n_total*100:.1f}%)")

        # per-circuit breakdown -- every row of `res`, tagged with feature_set, so
        # outlier circuits (e.g. catastrophic extrapolation on out-of-range depth)
        # can be traced back without re-deriving them by hand.
        per_circuit_df = res.copy()
        per_circuit_df.insert(0, "feature_set", feature_set)
        all_per_circuit_rows.append(per_circuit_df)
        per_circuit_path = models_dir / (out_name + "_per_circuit.csv")
        pd.concat(all_per_circuit_rows, ignore_index=True).to_csv(per_circuit_path, index=False)
        print(f"Saved per-circuit results to {per_circuit_path}")

        # per-zone breakdown
        per_zone = res.groupby("zone")["within_15pct"].agg(["sum", "count"])
        for zone, row in per_zone.iterrows():
            correct, total = int(row["sum"]), int(row["count"])
            print(f"    {zone}: {correct}/{total} correct ({correct/total*100:.1f}%)")
            all_per_zone_rows.append({
                "feature_set": feature_set, "zone": zone,
                "n_correct": correct, "n_total": total,
                "within_15pct": round(correct/total*100, 2),
            })
        per_zone_df = pd.DataFrame(all_per_zone_rows)
        per_zone_path = models_dir / (out_name + "_per_zone.csv")
        # TEMPORARILY DISABLED to avoid overwriting existing results while backfilling
        # per-circuit CSVs -- re-enable after the backfill run is confirmed correct.
        per_zone_df.to_csv(per_zone_path, index=False)
        print(f"\n[SKIPPED SAVE] would have saved per-zone breakdown to {per_zone_path}")

        # feature-set-level summary: pool ALL circuits together for MSE/NMSE/R2
        mse = float(np.mean((res["true_time"] - res["pred_time"]) ** 2))
        variance = float(np.var(res["true_time"]))
        nmse = mse / variance if variance > 0 else float("nan")
        r2 = float(r2_score(res["true_time"], res["pred_time"]))
        summary_rows.append({
            "feature_set": feature_set,
            "n_correct": n_correct,
            "n_test": n_total,
            "within_15pct": round(n_correct / n_total * 100, 2),
            "mse": round(mse, 6),
            "nmse": round(nmse, 6),
            "r2": round(r2, 4),
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_path = models_dir / (out_name + "_summary.csv")
    # TEMPORARILY DISABLED to avoid overwriting existing results while backfilling
    # per-circuit CSVs -- re-enable after the backfill run is confirmed correct.
    summary_df.to_csv(summary_path, index=False)
    print(f"\n[SKIPPED SAVE] would have saved feature-set summary to {summary_path}")

if __name__ == "__main__":
    

    #================= READY TO TRAIN 7 MODEL WITH 4d FEATURES CLUSTERING  ==================#

    csv_path = "v38/circuits_simulated_file/statevector.csv"
    source_path = Path("v38/data/simulated/circuits_simulated_file")    
    out_dir = Path("v38/multi_models/7model_4d_dimension/properties")
    print(f"*"*100)
    # append_column_to_csv(csv_file=csv_path,output_file=f"{out_dir}/statevector_full.csv")
    print(f"*"*100)
    calculate_k_means_by_feature(k=7, source_path=source_path, out_dir=out_dir,feature_set=FEATURE_SETS_FOR_CLUSTERING["4d"])

    cache_path = out_dir / "features_cache.pkl"
    new_csv_path = out_dir / "dataset_with_zones.csv"
    print(f"Building feature dataframe from {new_csv_path}...")
    features_df = build_feature_dataframe_cached(new_csv_path, cache_path)
    train_all_with_summary(features_df,submodel="7model_4d_dimension")   # trains all 4 feature sets + saves results_summary.csv
    zone_boundaries = json.loads((out_dir / "zone_boundaries.json").read_text())


    #Save feature columns Run ONLY 1 TIMES 
    save_feature_cols_files(submodel="7model_time_5dimension")

    run_external_test(
        test_path="v38/circuits_for_test_simulated_file/statevector.csv",
        out_name="external_test_4d_dimension",
        zone_boundaries=zone_boundaries,
        submodel="7model_4d_dimension",   
    )

    print("*"*100)
    test_path = ("v38/circuit_for_test_qaoa_p1-4_n2-25_simulated_file/statevector.csv")
    out_name = "circuit_for_test_qaoa_p1-4_n2-25_simulated_file_4d_dimension"
    run_external_test(test_path=test_path,out_name=out_name,zone_boundaries=zone_boundaries,submodel="7model_4d_dimension")

    test_path = ("v38/circuit_for_test_qaoa_MQT_n2-25_simulated_file/statevector.csv")
    out_name = "circuit_for_test_qaoa_MQT_n2-25_simulated_file_4d_dimension"
    run_external_test(test_path=test_path,out_name=out_name,zone_boundaries=zone_boundaries,submodel="7model_4d_dimension")

    print("*"*100)
    test_path = ("v38/circuit_for_test_qaoa_p1-12_n2-25_simulated_file/statevector.csv")
    out_name = "circuit_for_test_qaoa_p1-12_n2-25_simulated_file_4d_dimension"
    run_external_test(test_path=test_path,out_name=out_name,zone_boundaries=zone_boundaries,submodel="7model_4d_dimension")
    

    print("*"*100)
    test_path = ("v38/data/simulated/circuits_for_MQT_baseline_simulated_file/statevector.csv")
    out_name = "circuit_for_test_MQT_n2-25_baseline_simulated_file_4d_dimension"
    run_external_test(test_path=test_path,out_name=out_name,zone_boundaries=zone_boundaries,submodel="7model_4d_dimension")