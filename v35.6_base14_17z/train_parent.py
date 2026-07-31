"""
Train XGBoost parent classifier to predict timing zone — v8.

Input:  v8/dataset_parent.csv, v8/zone_boundaries.json
Output: v8/models/parent_xgb.json, v8/models/parent_meta.json
"""

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb

from dataset_utils import FEATURE_COLS


def _setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("train_parent")
    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter("%(asctime)s  %(levelname)-8s  %(message)s", datefmt="%H:%M:%S")
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()

    out_dir    = args.out
    models_dir = out_dir / "models"
    logs_dir   = out_dir / "logs"
    models_dir.mkdir(parents=True, exist_ok=True)

    log = _setup_logger(logs_dir / "train_parent.log")
    log.info("=" * 60)
    log.info("XGBoost parent classifier training started (v13)")
    log.info(f"  Version dir : {out_dir}")
    log.info("=" * 60)

    t0 = time.perf_counter()
    df = pd.read_csv(out_dir / "dataset_parent.csv")
    log.info(f"Loaded {len(df)} rows")
    log.info(f"Features: {len(FEATURE_COLS)}")
    log.info(f"Zone distribution: {df['zone'].value_counts().to_dict()}")

    X  = df[FEATURE_COLS].values
    le = LabelEncoder()
    y  = le.fit_transform(df["zone"].values)
    log.info(f"Zone encoding: {dict(zip(le.classes_, le.transform(le.classes_).tolist()))}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    log.info(f"Train: {len(X_train)}  Test: {len(X_test)}")

    model = xgb.XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8,
        use_label_encoder=False, eval_metric="mlogloss",
        random_state=42, n_jobs=-1,
    )
    log.info("Training XGBoost (n_estimators=300, max_depth=6, lr=0.1) ...")
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=50)

    y_pred = model.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=le.classes_)
    cm_df  = pd.DataFrame(confusion_matrix(y_test, y_pred),
                          index=le.classes_, columns=le.classes_)

    log.info(f"Test accuracy: {acc*100:.2f}%  ({'PASS' if acc >= 0.90 else 'FAIL'} — target ≥ 90%)")
    log.info(f"Classification report:\n{report}")
    log.info(f"Confusion matrix (rows=true, cols=pred):\n{cm_df.to_string()}")

    model_path = models_dir / "parent_xgb.json"
    model.save_model(str(model_path))

    meta = {
        "zone_classes": list(le.classes_),
        "feature_cols": FEATURE_COLS,
    }
    (models_dir / "parent_meta.json").write_text(json.dumps(meta, indent=2))

    elapsed = time.perf_counter() - t0
    log.info("=" * 60)
    log.info(f"Saved: {model_path}")
    log.info(f"Saved: {models_dir / 'parent_meta.json'}")
    log.info(f"Total time: {elapsed:.1f}s")
    log.info(f"Result: accuracy={acc*100:.2f}%  {'PASS ✓' if acc >= 0.90 else 'FAIL ✗'}")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
