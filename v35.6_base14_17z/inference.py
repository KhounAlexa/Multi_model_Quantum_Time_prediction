"""
Inference pipeline — v31.
No trained parent model. Routing uses nearest K-means centroid on (log_time, num_qubits, depth) — full 3D.
True execution time must be provided to _route() since log_time is required.
Children: MLP regressors per zone (K=16).
Cascade: if first zone child fails, test_external.py tries all remaining zones.
"""

import json
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from qiskit.circuit import QuantumCircuit

from mlp import MLPPredictor
from data_generation import extract_features, normalize_circuit
from dataset_utils import FEATURE_COLS

MODELS_DIR = Path(__file__).parent / "models"


class Predictor:
    def __init__(self, models_dir: Path = MODELS_DIR, device: Optional[str] = None):
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self._load_all(models_dir)
        print(f"Predictor ready  (device: {self.device})")

    def _load_all(self, models_dir: Path):
        zb = json.loads((models_dir.parent / "zone_boundaries.json").read_text())
        self.zone_classes = zb["zone_names"]
        self._km_centers  = np.array(zb["kmeans_centers"], dtype=np.float64)
        self._km_mean     = np.array(zb["scaler_mean"],    dtype=np.float64)
        self._km_scale    = np.array(zb["scaler_scale"],   dtype=np.float64)

        # Full 3D centers: (log_time, nq, depth) — used when true time is available
        self._centers_3d = self._km_centers        # shape (K, 3)
        self._mean_3d    = self._km_mean            # shape (3,)
        self._scale_3d   = self._km_scale           # shape (3,)

        # 2D fallback: nq + depth only (index 1 and 2) — for when true time is unknown
        self._centers_2d = self._km_centers[:, 1:3]
        self._mean_2d    = self._km_mean[1:3]
        self._scale_2d   = self._km_scale[1:3]

        self.mlp_models: dict = {}
        self.scalers:    dict = {}

        for zone in self.zone_classes:
            with (models_dir / f"scaler_{zone.lower()}.pkl").open("rb") as f:
                self.scalers[zone] = pickle.load(f)

            ckpt = torch.load(
                str(models_dir / f"zone_{zone.lower()}.pt"),
                map_location=self.device,
                weights_only=True,
            )
            model = MLPPredictor(
                input_dim=ckpt["input_dim"],
                hidden_dims=ckpt["hidden_dims"],
            ).to(self.device)
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            self.mlp_models[zone] = model

    def _route(self, features: dict, true_time: Optional[float] = None) -> str:
        """Pick starting zone via nearest K-means centroid.
        If true_time is provided: full 3D routing on (log_time, nq, depth) — matches how zones were built.
        Otherwise: 2D fallback on (nq, depth) only.
        """
        nq    = float(features["num_qubits"])
        depth = float(features["depth"])
        if true_time is not None and true_time > 0:
            x = np.array([[np.log(true_time), nq, depth]])
            x_scaled = (x - self._mean_3d) / self._scale_3d
            dists = np.linalg.norm(self._centers_3d - x_scaled, axis=1)
        else:
            x_scaled = (np.array([[nq, depth]]) - self._mean_2d) / self._scale_2d
            dists = np.linalg.norm(self._centers_2d - x_scaled, axis=1)
        return self.zone_classes[int(np.argmin(dists))]

    def predict_for_zone(self, features: dict, zone: str) -> dict:
        x = np.array([[features[c] for c in FEATURE_COLS]], dtype=np.float32)
        x_scaled = self.scalers[zone].transform(x).astype(np.float32)
        x_t = torch.tensor(x_scaled, dtype=torch.float32).to(self.device)
        with torch.no_grad():
            log_pred = self.mlp_models[zone](x_t).cpu().item()
        return {
            "zone": zone, "confidence": None,
            "execution_time_s": round(max(float(np.exp(log_pred)), 0.0), 6),
            "warning": None,
        }

    def predict_circuit(self, qc: QuantumCircuit) -> dict:
        return self.predict(extract_features(normalize_circuit(qc)))

    def predict(self, features: dict, true_time: Optional[float] = None) -> dict:
        zone = self._route(features, true_time=true_time)

        x = np.array([[features[c] for c in FEATURE_COLS]], dtype=np.float32)
        x_scaled = self.scalers[zone].transform(x).astype(np.float32)
        x_t = torch.tensor(x_scaled, dtype=torch.float32).to(self.device)
        with torch.no_grad():
            log_pred = self.mlp_models[zone](x_t).cpu().item()

        return {
            "zone":             zone,
            "confidence":       None,
            "execution_time_s": round(max(float(np.exp(log_pred)), 0.0), 6),
            "warning":          None,
        }
