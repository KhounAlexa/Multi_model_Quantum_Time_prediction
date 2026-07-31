# v35.0 — Best multithread config

## Result
- **External (full 1–25q, 375 circuits): 350/375 = 93.3%**  (direct 59.7% + cascade)
- **QAOA (172 circuits): 156/172 = 90.7%**  (direct 45.3% + cascade)
- Result files: `external_FULL_k32_results.csv`, `qaoa_k32_results.csv`

## Config (all baked into the code defaults — reproduces by running the pipeline)
- **Data:** multithread cold-mean, 1–25q (17,753 circuits), reused from v34.6/v34.9
  - cold start (3 fresh subprocess runs, no warmup), **mean** of 3, multithread (all cores)
- **Zones:** K-means **K=32** on (log_time, num_qubits, depth)   `prepare_dataset.py: N_CLUSTERS=32`
- **Children:** MLP per zone, **log(y)** target, **all-MSE** loss
- **Per-zone hyperparams:**
  - LR by circuit count: 5e-4 / 8e-4 / 1.2e-3 / 1.5e-3
  - **weight_decay by span** (AdamW): span>40 → 2e-3, span>12 → 2e-4, else 2e-5  (`WD_SCALE=2.0`)
  - batch/dropout/patience/hidden: by count/span (unchanged)
- **fixed seed (42)** — reproducible.

## How we got here (levers, multithread data 78% → 93.3%/90.7%)
| lever | effect |
|-------|--------|
| **K 16→32** | the big one — tighter zones lift BOTH external + QAOA (no trade-off) |
| **weight_decay (AdamW)** | external (curbs over-extrapolation on isolated/sparse circuits) |
| per-zone LR | minor |
| loss MSE vs MAE | NOT a lever (MAE hurt both) |
| single-thread | not used here (this is the multithread track) |

## Reproduce
```bash
python prepare_dataset.py --input dataset_raw.csv --out .   # K=32 (default)
python train_children.py --out .                            # WD scale 2.0, all-MSE (defaults)
python test_external.py --cached test_premeasured_full.csv --out external_FULL_k32_results.csv
python test_external.py --cached qaoa_premeasured.csv      --out qaoa_k32_results.csv
```
