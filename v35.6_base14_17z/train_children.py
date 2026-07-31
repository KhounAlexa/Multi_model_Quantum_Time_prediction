"""
Train one MLP regressor per zone to predict execution_time — v34.

Dynamic hyperparameters per zone based on data characteristics:
  batch_size  ← count (16/32/48/64)
  dropout     ← count (0.1/0.15/0.2)
  patience    ← count (100/75/50)
  hidden_dims ← span  ([256,128,64] / [192,96,48] / [128,64,32])
  loss        ← zone index (T1-T9: MSE, T10+: MAE)

Input:  v34/dataset_children.csv
Output: v34/models/zone_<zone>.pt, v34/models/scaler_<zone>.pkl
"""

import argparse
import logging
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from mlp import MLPPredictor
from dataset_utils import FEATURE_COLS

EPOCHS    = 500
LR        = 1e-3
DEVICE    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
INPUT_DIM = len(FEATURE_COLS)


def _setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("train_children")
    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter("%(asctime)s  %(levelname)-8s  %(message)s", datefmt="%H:%M:%S")
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


def within_pct(y_true, y_pred, threshold=0.15):
    mask    = y_true != 0
    rel_err = np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])
    return float(np.mean(rel_err <= threshold) * 100)


def get_zone_config(zone: str, count: int, span: float) -> dict:
    """Dynamically compute hyperparameters from zone data characteristics."""
    # batch size
    if count < 200:
        batch_size = 16
    elif count < 500:
        batch_size = 32
    elif count < 1000:
        batch_size = 48
    else:
        batch_size = 64

    # dropout
    if count < 300:
        dropout = 0.1
    elif count < 700:
        dropout = 0.15
    else:
        dropout = 0.2

    # early stop patience
    if count < 300:
        patience = 100
    elif count < 700:
        patience = 75
    else:
        patience = 50

    # architecture
    if span > 12.0:
        hidden_dims = [256, 128, 64]
    elif span > 8.0:
        hidden_dims = [192, 96, 48]
    else:
        hidden_dims = [128, 64, 32]

    # loss: MSE by default; MAE for span>MAE_SPAN.
    import os as _os2
    _mae_span = float(_os2.environ.get("MAE_SPAN", "1e9"))
    if span > _mae_span:
        criterion = nn.L1Loss(); loss_name = "MAE"
    else:
        criterion = nn.MSELoss(); loss_name = "MSE"

    # LR by data amount (count): more data → less noisy gradients (and larger batch) → higher LR
    if count < 300:    lr = 5e-4
    elif count < 700:  lr = 8e-4
    elif count < 1200: lr = 1.2e-3
    else:              lr = 1.5e-3

    # weight_decay by SPAN: wide/sparse zones over-extrapolate on isolated circuits → stronger L2.
    # WD_SCALE env var multiplies all tiers (for sweeping the strength).
    import os as _os
    _wd = float(_os.environ.get("WD_SCALE", "2.0"))   # v35.0 best: scale 2.0 (wd 2e-3/2e-4/2e-5)
    if span > 40.0:    weight_decay = 1e-3 * _wd
    elif span > 12.0:  weight_decay = 1e-4 * _wd
    else:              weight_decay = 1e-5 * _wd

    return {
        "batch_size":   batch_size,
        "dropout":      dropout,
        "patience":     patience,
        "hidden_dims":  hidden_dims,
        "criterion":    criterion,
        "loss_name":    loss_name,
        "lr":           lr,
        "weight_decay": weight_decay,
    }


def train_zone(zone, df_zone, models_dir, log):
    # fixed seed for reproducible results (no init noise)
    import random as _random
    torch.manual_seed(42); np.random.seed(42); _random.seed(42)
    count = len(df_zone)
    y_raw = df_zone["execution_time"].values.astype(np.float32)
    span  = float(y_raw.max() / y_raw.min()) if y_raw.min() > 0 else 1.0

    cfg = get_zone_config(zone, count, span)

    log.info(f"{'='*55}")
    log.info(f"Zone {zone} — {count} circuits  span={span:.1f}x  (device: {DEVICE})")
    log.info(f"{'='*55}")

    X = df_zone[FEATURE_COLS].values.astype(np.float32)
    y = np.log(y_raw)

    log.info(f"[Zone {zone}] execution_time stats: min={y_raw.min():.4f}  max={y_raw.max():.4f}  "
             f"mean={y_raw.mean():.4f}  std={y_raw.std():.4f}")
    log.info(f"[Zone {zone}] log(y) stats: min={y.min():.4f}  max={y.max():.4f}  "
             f"mean={y.mean():.4f}  std={y.std():.4f}")
    log.info(f"[Zone {zone}] Config → batch={cfg['batch_size']}  dropout={cfg['dropout']}  "
             f"patience={cfg['patience']}  hidden={cfg['hidden_dims']}  loss={cfg['loss_name']}  "
             f"lr={cfg['lr']:.1e}  wd={cfg['weight_decay']:.1e}")

    X_train, X_test, y_train, y_test, y_raw_train, y_raw_test = train_test_split(
        X, y, y_raw, test_size=0.2, random_state=42)
    log.info(f"[Zone {zone}] Train={len(X_train)}  Test={len(X_test)}")

    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    scaler_path = models_dir / f"scaler_{zone.lower()}.pkl"
    with scaler_path.open("wb") as f:
        pickle.dump(scaler, f)
    log.info(f"[Zone {zone}] Scaler saved: {scaler_path}")

    def to_t(a): return torch.tensor(a, dtype=torch.float32).to(DEVICE)

    train_dl = DataLoader(TensorDataset(to_t(X_train), to_t(y_train)),
                          batch_size=cfg["batch_size"], shuffle=True, drop_last=True)
    X_test_t = to_t(X_test)
    y_test_t = to_t(y_test)

    model     = MLPPredictor(input_dim=INPUT_DIM, hidden_dims=cfg["hidden_dims"],
                             dropout=cfg["dropout"]).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-7)
    criterion = cfg["criterion"]

    best_val_loss = float("inf")
    best_state    = None
    patience_ctr  = 0
    t_start       = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        for xb, yb in train_dl:
            optimizer.zero_grad()
            criterion(model(xb), yb).backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_test_t), y_test_t).item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state    = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_ctr  = 0
        else:
            patience_ctr += 1

        if epoch % 20 == 0:
            log.info(f"[Zone {zone}] Epoch {epoch:3d}/{EPOCHS}  val_loss={val_loss:.6f}  "
                     f"best={best_val_loss:.6f}  lr={scheduler.get_last_lr()[0]:.2e}  "
                     f"patience={patience_ctr}")

        if patience_ctr >= cfg["patience"]:
            log.info(f"[Zone {zone}] Early stop at epoch {epoch}  best_val_loss={best_val_loss:.6f}")
            break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        y_pred = np.clip(np.exp(model(X_test_t).cpu().numpy()), 0, None)

    mape    = within_pct(y_raw_test, y_pred)
    elapsed = time.perf_counter() - t_start
    status  = "PASS ✓" if mape >= 85.0 else "FAIL ✗"
    log.info(f"[Zone {zone}] Within 15%: {mape:.2f}%  {status}  (time: {elapsed:.1f}s)")

    model_path = models_dir / f"zone_{zone.lower()}.pt"
    torch.save({"zone": zone, "state_dict": best_state,
                "input_dim": INPUT_DIM, "hidden_dims": cfg["hidden_dims"]}, str(model_path))
    log.info(f"[Zone {zone}] Model saved: {model_path}")
    return mape


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",   type=Path, default=Path(__file__).parent)
    parser.add_argument("--zones", nargs="*", default=None,
                        help="Train only these zones (e.g. --zones T7 T8 T9)")
    args = parser.parse_args()

    out_dir    = args.out
    models_dir = out_dir / "models"
    logs_dir   = out_dir / "logs"
    models_dir.mkdir(parents=True, exist_ok=True)

    log = _setup_logger(logs_dir / "train_children.log")
    log.info("=" * 60)
    log.info("MLP child model training started (v34 — dynamic hyperparameters)")
    log.info(f"  Device   : {DEVICE}")
    log.info(f"  Features : {INPUT_DIM}")
    log.info(f"  Epochs   : {EPOCHS}  LR: {LR}")
    log.info(f"  batch/dropout/patience/arch/loss all dynamic per zone")
    log.info("=" * 60)

    t0 = time.perf_counter()
    df = pd.read_csv(out_dir / "dataset_children.csv")
    log.info(f"Loaded {len(df)} rows")
    log.info(f"Zone distribution: {df['zone'].value_counts().to_dict()}")

    zones_filter = set(args.zones) if args.zones else None

    results = {}
    for zone in sorted(df["zone"].unique()):
        if zones_filter and zone not in zones_filter:
            log.info(f"Skipping zone {zone} (not in --zones filter)")
            continue
        results[zone] = train_zone(zone, df[df["zone"] == zone].reset_index(drop=True),
                                   models_dir, log)

    log.info("=" * 60)
    log.info(f"Training complete — total time: {time.perf_counter()-t0:.1f}s")
    log.info("Summary — Within 15% per zone (target ≥ 85%)")
    for zone, m in results.items():
        log.info(f"  Zone {zone}: {m:.2f}%  {'PASS ✓' if m >= 85.0 else 'FAIL ✗'}")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
