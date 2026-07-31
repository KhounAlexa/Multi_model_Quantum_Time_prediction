from pathlib import Path
import json
import pickle

import numpy as np
import torch

from validate_circuit import clean_circuit, load_qasm_any
from feature_extraction import create_feature_dict
from mlp import MLPPredictor
from train_multi_model import route_to_zone_2d


def predict_circuits(user_dir, submodel="7model", feature_set="full"):
    """Blind production prediction: raw .qasm circuits in, predicted
    execution time out. No simulation, no true time, no accuracy metrics —
    those only make sense in test_external.py where the answer is known."""
    user_dir = Path(user_dir)
    qasm_files = sorted(user_dir.glob("*.qasm"))
    if not qasm_files:
        print("No QASM files found.")
        return []

    zone_boundaries = json.loads(
        (Path("v38/circuits_simulated_file") / submodel / "zone_boundaries.json").read_text()
    )
    models_dir = Path("v38/multi_models") / submodel / feature_set
    feature_cols = json.loads((models_dir / "feature_cols.json").read_text())

    model_cache = {}
    results = []
    for file in qasm_files:
        qc = load_qasm_any(str(file))
        qc = clean_circuit(qc)
        feature_dict = create_feature_dict(qc)

        zone = route_to_zone_2d(feature_dict["num_qubits"], feature_dict["depth"], zone_boundaries)

        if zone not in model_cache:
            with (models_dir / f"scaler_{zone.lower()}.pkl").open("rb") as f:
                scaler = pickle.load(f)
            ckpt = torch.load(models_dir / f"zone_{zone.lower()}.pt", weights_only=False)
            model = MLPPredictor(input_dim=ckpt["input_dim"], hidden_dims=ckpt["hidden_dims"])
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            model_cache[zone] = (scaler, model)
        scaler, model = model_cache[zone]

        x = np.array([[feature_dict[c] for c in feature_cols]], dtype=np.float32)
        x_scaled = scaler.transform(x)
        with torch.no_grad():
            pred_log = model(torch.tensor(x_scaled, dtype=torch.float32))
        pred_time = float(np.clip(np.exp(pred_log.item()), 0, None))

        print(f"{file.stem} : {pred_time:.3g}s")
        results.append((file.stem, pred_time))

    return results

if __name__ == "__main__":
    predict_circuits(Path("v38/user_circuit"))
    
