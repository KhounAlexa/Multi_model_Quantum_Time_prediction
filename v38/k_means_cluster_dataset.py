
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import os
import json

MAX_SPAN = 25.0
MIN_SPLIT = 700

def calculate_k_means(k,source_path,out_dir):


  # out_dir = Path("v38/circuits_simulated_file/7model")
  # source_path = Path("v38/circuits_simulated_file")
  data = pd.read_csv(f"{source_path}/statevector.csv")
  
  time_taken = data['time_taken'].values
  num_qubits = data['num_qubits'].values
  num_depth = data['num_depth'].values
  t_min = time_taken.min()
  t_max = time_taken.max()
  span = t_max / t_min
  print("time_taken:", time_taken)
  print(f"min time_taken: {t_min:.6f}s")
  print(f"max time_taken: {t_max:.6f}s")
  print(f"span (max/min): {span:.1f}x")
  print("num_qubits:", num_qubits)
  print("num_depth: ", num_depth)

  X_raw = np.column_stack([np.log(time_taken), num_qubits, num_depth])
  print("X_raw:")
  print(X_raw)

  scaler = StandardScaler()
  X = scaler.fit_transform(X_raw)
  print("X (scaled):")
  print(X)

  km = KMeans(n_clusters=k, random_state=42, n_init=10)
  labels = km.fit_predict(X)
  print("Cluster labels:", labels)

  # --max-span: recursively split any zone wider than MAX_SPAN (sub-K-means K=2) until all
  # zones are <= MAX_SPAN. Skips zones too small to safely split (avoid thin zones).
  if MAX_SPAN and MAX_SPAN > 0:
      next_lbl = int(labels.max()) + 1
      changed = True
      while changed:
          changed = False
          for lbl in np.unique(labels):
              m = labels == lbl
              zt = time_taken[m]
              if zt.min() > 0 and zt.max()/zt.min() > MAX_SPAN and m.sum() >= 2*MIN_SPLIT:
                  idx = np.where(m)[0]
                  sub = KMeans(n_clusters=2, random_state=42, n_init=10).fit_predict(X[idx])
                  labels[idx[sub == 1]] = next_lbl
                  next_lbl += 1
                  changed = True
      print(f"After max-span={MAX_SPAN}x split: {len(np.unique(labels))} zones")

  # compute each cluster's average log(time)
  uniq = np.unique(labels)
  K_final = len(uniq)
  mean_log_time = np.array([np.log(time_taken)[labels == u].mean() for u in uniq])

  # sort clusters fastest -> slowest, then remap the labels
  order = np.argsort(mean_log_time)
  remap = {int(uniq[o]): new for new, o in enumerate(order)}
  labels = np.array([remap[l] for l in labels])
  
  zone_names = [f"T{i+1}" for i in range(K_final)]
  print("Zone names:", zone_names)
  print("Remapped labels:", labels)
  # Assign each circuit to its zone
  data["zone"] = [f"T{i+1}" for i in labels]

  print("\nDataset with zones:")
  print(data[["time_taken", "num_qubits", "num_depth", "zone"]])

    # Count circuits in each zone
  zone_counts = data["zone"].value_counts().sort_index()

  print("\nZone counts:")
  print(zone_counts)

    # Save dataset with zone labels
  # Save dataset with zone labels
  out_dir.mkdir(parents=True, exist_ok=True)
  output_csv = out_dir / "dataset_with_zones.csv"
  data.to_csv(output_csv, index=False)

  print(f"\nSaved dataset with zones to: {output_csv}")
  zone_lines = []
  for i in range(K_final):
    mask = labels == i
    zt = time_taken[mask]
    span = zt.max() / zt.min() if zt.min() > 0 else 0
    line = (f"T{i+1}: {zt.min()*1000:.3f}ms – {zt.max()*1000:.3f}ms  "
          f"span={span:.1f}x  count={mask.sum()}")
    print(line)
    zone_lines.append(line)
    zone_ranges_path = out_dir / "zone_ranges.txt"
    zone_ranges_path.write_text("\n".join(zone_lines) + "\n")
    print(f"\nSaved zone ranges to: {zone_ranges_path}")
    

  #Save Zone to Boundaries 
  sorted_centers = np.array([X[labels == i].mean(axis=0) for i in range(K_final)])

  (out_dir / "zone_boundaries.json").write_text(json.dumps({
      "zone_names":     zone_names,
      "method":         f"kmeans_log_time_nq_depth_k{2}",
      "k":              K_final,
      "kmeans_centers": sorted_centers.tolist(),
      "scaler_mean":    scaler.mean_.tolist(),
      "scaler_scale":   scaler.scale_.tolist(),
  }, indent=2))

  data1 = pd.read_csv(f"{source_path}/dataset_with_zones.csv")

  print(data1.head(5))



  