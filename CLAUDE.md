# Quantum Circuit Execution Time Predictor — Project Context

## Architecture
Two-level model:
- **Parent**: XGBoost classifier → **routes only** (classifies circuit to a zone T1–TK + optional TQ, does NOT predict time)
- **Child**: One XGBoost regressor per zone (v19+) or MLP (v12–v18) → **predicts exact execution time** within that zone

## Production Workflow
1. User uploads a circuit
2. Simulate 3 times via Aer → take median → **true execution time** (stored)
3. Extract features → parent routes to zone (e.g. T5)
4. T5 child model predicts time → compare with true time
5. If >15% error → try T1 child, T2 child... all zones in order (**cascade**)
6. First child within 15% → PASS; if none → FAIL

The cascade is valid in production because the true time is always obtained in step 2 before prediction. The test evaluation (test_external.py) replicates this exact workflow — it is NOT a cheat.

## Feature Set
- **v13+ (51 features)**: 8 basic + 11 topology + 32 per-gate counts — `dataset_utils.py: FEATURE_COLS`
  - 8 basic: num_qubits, depth, total_gates, n_cx, n_single_qubit, circuit_density, gate_depth_ratio, cx_ratio
  - 11 topology: entanglement_ratio, avg_gate_connectivity, ...
  - 32 per-gate counts: count of each canonical Aer gate
- **v12 and earlier (83 features)**: above + 32 mask features (`mask_<gate>` = 1 if gate present)

## Circuit Types
- **v11 and earlier** (5 types): `dense`, `sparse`, `random`, `layered`, `cx_heavy` — equal share
- **v12–v14** (4 types): `dense`, `sparse`, `random`, `layered` — 2000/1600 each
- **v15** (5 types): adds `geometric` — geometric distribution picks 2–N gate types per circuit (p_stop=0.3). **Helped external (+16%) but hurt QAOA (-9%)** — geometric uses random sparse gate sets, not specifically cx+rz+h+rx like QAOA.
- **v16–v17** (4 types): removed geometric — QAOA improved back up but external dropped vs v15.
- **v18** (5 types): `dense`, `sparse`, `random`, `layered` × 1500 each + `geometric` × 6000 (50/50 split). **Best both: 79.5% external, 47.4% QAOA.**
- **v19** (2 types): `geometric` × 6000 + `qaoa_like` × 6000. Dedicated TQ zone trained exclusively on qaoa_like. XGBoost children. **External dropped to 64.5%** (no dense/sparse/random/layered) but QAOA stayed at 46.1%.
- **v20** (5 types): `dense`, `sparse`, `random`, `layered` × 2400 each + `qaoa_like` × 2400. Dedicated TQ zone. XGBoost children. **External collapsed to 51.5%** — without geometric, K-means produces wide zones (T2=29.9×). **QAOA improved to 50.0%** — TQ zone helps via cascade.
- **v21–v24** (experiments): v18 dataset reused; testing XGBoost children vs MLP, K=8 vs K=12 vs dynamic split. Key finding: XGBoost tops out at 62% regardless of zone tuning; MLP is the bottleneck fix.
  - v21: v18 dataset + XGBoost K=8 — **53.0% external, 30.3% QAOA** (T1=31.3×, T2=34.4× wide zones killed children)
  - v22: Unified generator (12k) + XGBoost K=8 — **43.5% external, 22.4% QAOA** (train/test distribution mismatch)
  - v23: v18 dataset + XGBoost K=12 — **62.0% external, 53.9% QAOA** (tighter zones: T1=10.6×; new QAOA record)
  - v24: v18 dataset + XGBoost K=8 + dynamic split ≤10× — **56.0% external, 53.9% QAOA** (12 final zones, XGBoost still limited)
- **Key insight**: geometric circuits fill (log_time, nq, depth) space more uniformly → tighter K-means clusters. Dense/sparse/random/layered alone produce unlearnable zones.
- **XGBoost vs MLP insight**: Same v18 dataset → 79.5% with MLP, only 53–62% with XGBoost. MLP generalizes better over wide time ranges. XGBoost only works well when zones are naturally tight (v19: geometric-only data).

### Circuit Type Explanations

#### Dense
Every layer, **all qubits are used**. Each qubit gets a gate every single layer — nothing sits idle. The circuit is "packed full."
- 25 qubits, depth 100 → every layer has 25 qubits doing something
- Tends to be **slower** to simulate (more work per layer)
- Gate types: anything from the full gate library

#### Sparse
Each layer only activates **10–35% of qubits**, the rest do nothing (idle).
- 25 qubits, depth 100 → each layer only touches 3–9 qubits
- Tends to be **faster** (fewer gates per layer)
- Same gate types as dense, just much less of them

#### Random
Each layer activates a **random fraction (20–100%)** of qubits — somewhere between sparse and dense, unpredictably.
- Sometimes almost dense, sometimes almost sparse — most varied in behavior
- Covers the middle ground between the two extremes

#### Layered
**Alternating structure**: even layers = single-qubit rotations only, odd layers = 2-qubit entanglement only. Structured like real quantum algorithms.
- Layer 0: rx/ry/rz on every qubit
- Layer 1: cx/cz on random pairs
- Layer 2: rotations again…
- Mimics how real circuits are often built (prepare → entangle → prepare → entangle)

#### Geometric
Picks a **random subset of gate types** for the whole circuit (geometric distribution, usually 2–5 types out of the full library). Then builds layers like `random` (20–100% qubits active).
- Each circuit uses a different random gate vocabulary (e.g. {h, cx} only, or {rx, rz, ccx} only)
- **Key property**: because each circuit uses different gates, training data covers many gate combinations → fills (time, qubits, depth) space uniformly → K-means zones stay tight
- Removing geometric caused T2 zone to blow up to 29.9× span in v20

#### qaoa_like
Always uses **exactly {cx, rz, rx, h}** — the 4 gates that real QAOA algorithms use. Nothing else.
- Fixed gate vocabulary matching real QAOA circuits
- Dedicated **TQ zone** trained exclusively on these circuits (v19+)
- Real QAOA test set (76 circuits) uses exactly these gates
- Parent rarely routes real QAOA circuits to TQ directly — TQ helps via cascade instead

## Current Versions
| Version | Circuits | Qubits | Depth | Zones | Status |
|---------|----------|--------|-------|-------|--------|
| v8 | ~8000 | 1–25 | 2–600 | T1–T8 (dynamic) | 36/500 (7.2%) external |
| v9 | ~8000 | 1–25 | 2–1000 | T1–T8 | Trained, tested |
| v10 | 10000 raw + topup | 1–25 | 2–600 | T1–T8 | Trained, tested — **T1 fails (10.8% acc)** |
| v11 | 10000 raw + topup | 1–25 | 2–600 | T1–T6 (dynamic) | 147/500 (29.4%) |
| v12 (old) | 8000 raw | 1–20 | 2–500 | T1–T6 (K-means log_time only) | 14/200 (7.0%) — children overfit |
| v13 | 8000 raw | 1–25 | 2–600 | T1–T6 (dynamic time-boundary) | **110/200 (55.0%)** — multi-zone cascade |
| v14 | 8000 raw | 1–25 | 2–600 | T1–T6 (K-means log_time+nq+depth) | **127/200 (63.5%)** external, **28/76 (36.8%)** QAOA |
| v15 | 8000 raw | 1–25 | 2–600 | T1–T6 (K-means log_time+nq+depth) | **159/200 (79.5%)** external, **21/76 (27.6%)** QAOA — adds geometric type |
| v16 | 12000 raw | 1–25 | 2–600 | Structural (qubit-based+shallow) | **89/200 (44.5%)** external, **23/76 (30.3%)** QAOA — structural zones failed (47× span) |
| v17 | 12000 raw | 1–25 | 2–600 | T1–T8 (K-means K=8) | **145/200 (72.5%)** external, **25/76 (32.9%)** QAOA — 4 types, 12000 circuits |
| v18 | 12000 raw | 1–25 | 2–600 | T1–T8 (K-means K=8) | **159/200 (79.5%)** external, **36/76 (47.4%)** QAOA — **best combined** |
| v19 | 12000 raw | 1–25 | 2–600 | T1–T8 + TQ (K-means K=8, qaoa_like→TQ) | **129/200 (64.5%)** external, **35/76 (46.1%)** QAOA — XGBoost children, geometric+qaoa only |
| v20 | 12000 raw | 1–25 | 2–600 | T1–T8 + TQ (K-means K=8, qaoa_like→TQ) | **103/200 (51.5%)** external, **38/76 (50.0%)** QAOA — no geometric → wide zones (T2=29.9×) |
| v21 | (v18 dataset) | 1–25 | 2–600 | T1–T8 (K-means K=8) | **106/200 (53.0%)** external, **23/76 (30.3%)** QAOA — XGBoost child experiment; wide zones (T1=31.3×) |
| v22 | 12000 unified | 1–25 | 2–600 | T1–T8 (K-means K=8) | **87/200 (43.5%)** external, **17/76 (22.4%)** QAOA — unified generator + XGBoost; train/test mismatch |
| v23 | (v18 dataset) | 1–25 | 2–600 | T1–T12 (K-means K=12) | **124/200 (62.0%)** external, **41/76 (53.9%)** QAOA — XGBoost K=12; new QAOA record |
| v24 | (v18 dataset) | 1–25 | 2–600 | T1–T12 (K=8 + dynamic split ≤10×) | **112/200 (56.0%)** external, **41/76 (53.9%)** QAOA — dynamic split; XGBoost ceiling hit |
| v25 | (v18 dataset) | 1–25 | 2–600 | T1–T12 (K-means K=12) | **164/200 (82.0%)** external, **37/76 (48.7%)** QAOA — MLP + K=12 |
| v26 | v18 + 2833 qaoa_like | 1–25 | 2–600 | T1–T12 + TQ (K-means K=12) | **169/200 (84.5%)** external, **40/76 (52.6%)** QAOA — MLP + K=12 + TQ zone |
| v27 | 12000 unified | 1–25 | 2–600 | T1–T12 (K-means K=12) | **178/200 (89.0%)** external, **38/76 (50.0%)** QAOA — unified data + MLP + no parent |
| v28 | (v25 models reused) | 1–25 | 2–600 | T1–T12 (K-means K=12) | **143/200 (71.5%)** external, **42/76 (55.3%)** QAOA — no trained parent; 2D centroid routing; **best QAOA** |
| v29 | 18000 unified | 1–25 | 2–600 | T1–T16 (K-means K=16) | **182/200 (91.0%)** external, **39/76 (51.3%)** QAOA — unified 18k + MLP + K=16 + no parent |
| **v30** | 18000 unified | 1–25 | 2–600 | T1–T16 (K-means K=16) | **193/200 (96.5%)** external, **37/76 (48.7%)** QAOA — + cx_layered strategy (15%); **new external record** |

## Why v10 Failed

All test circuits land in T1. Root cause: **T1 zone too wide (16.9×)**. Child MLP cannot learn a 16.9× time range.

```
v10: T1=16.9×  T2=1.9×  T3=1.6×  T4=1.5×  T5=1.5×  T6=1.5×  T7=1.6×  T8=2.7×
```

T2–T7: 1.5–1.9× span → 86–100% accuracy. Tight zones work.

## v11 Fix — Dynamic Zone Splitting

Two rules applied to compute zone boundaries from the data:
1. **Split** any zone wider than `--max-span` (default 3.0×) — fixes T1
2. **Merge** tail zones (slowest end) with fewer than `--min-count` natural circuits — avoids sparse zones at the slow end

Do NOT cap qubit/depth range when topping up sparse zones — a 9-qubit depth-2 circuit can land in T1 just as well as a 3-qubit circuit. Zone membership is determined by execution TIME only, not by structure.

### v11 Zone Result
```
T1: 0.372ms – 1.114ms   3.0×   97 natural  → top-up to 2000
T2: 1.114ms – 3.362ms   3.0×   490 natural → top-up to 2000
T3: 3.362ms – 10.086ms  3.0×   1468 natural→ top-up to 2000
T4: 10.086ms – 30.268ms 3.0×   2983 natural (already full)
T5: 30.268ms – 90.828ms 3.0×   3335 natural (already full)
T6: 90.828ms – inf      3.1×   1627 natural (T7 merged in) → top-up to 2000
```
Total: 6 zones, ~4318 extra circuits needed via top-up.

**v11 T1 top-up hit rate ~6%** (random generation rarely produces fast circuits).
**v12 T1 top-up hit rate ~7%** — hit rate dropped as T1 became the last remaining zone (only ~7% of random+qaoa circuits land in T1 when generated freely).

### v12 Zone Result (from v12/dataset_raw.csv, max-span=3.0, min-count=300)
```
T1: 0.340ms – 1.055ms   3.0×   117 natural  → top-up to 2000
T2: 1.055ms – 3.176ms   3.0×   413 natural  → top-up to 2000
T3: 3.176ms – 9.516ms   3.0×   1218 natural → top-up to 2000
T4: 9.516ms – 28.594ms  3.0×   1476 natural → top-up to 2000
T5: 28.594ms – inf      —      776 natural  → top-up to 2000
```
Total: 5 zones, ~6000 extra circuits via top-up.

### v12 Zone Result — K-means on (log_time, num_qubits, depth), K=6
```
T1: 0.343ms –  4.421ms  span=12.9×  nq=1-14   depth=1-150   count=920   (small-shallow)
T2: 0.564ms – 11.321ms  span=20.1×  nq=9-20   depth=2-118   count=1052  (large-shallow)
T3: 2.332ms – 13.146ms  span= 5.6×  nq=1-10   depth=60-307  count=1613  (small-medium)
T4: 4.393ms – 38.643ms  span= 8.8×  nq=1-11   depth=184-499 count=1337  (small-deep)
T5: 9.677ms – 37.013ms  span= 3.8×  nq=10-20  depth=73-259  count=1473  (large-medium)
T6: 21.708ms – 74.409ms span= 3.4×  nq=10-20  depth=224-425 count=1605  (large-deep)
```

### v12 Parent Classifier
- **98.12% accuracy** with 3D K-means zones (up from 95.31% with time-only zones)
- Improvement because zones are now structurally coherent — parent sees nq+depth directly

### Why Time-Only K-means Failed (v12 old)
- Pure time zones mixed circuits with very different structures in same zone
- Parent had to predict time band from features (circular — time IS what we predict)
- 53% of test circuits re-routed by boundary correction = parent wrong half the time
- Child MLPs: 94-99% train accuracy → 20-41% test accuracy (severe overfitting)

### v12 Zone Correction Method
Zone correction uses **nearest K-means centroid** in (log_time, num_qubits, depth) space:
- `zone_for_circuit(t, nq, depth)` in `inference.py` — normalize with stored scaler, find nearest centroid
- Stored in `zone_boundaries.json`: `kmeans_centers`, `scaler_mean`, `scaler_scale`
- `parent_meta.json` no longer stores `zone_breakpoints` (removed — not needed)

## Key Scripts (each version is fully self-contained — all 11 .py files live inside the version folder)
| Script | Purpose | Key CLI args |
|--------|---------|-------------|
| `generate_dataset.py` | Generate raw + test circuits | `--total 8000` |
| `prepare_dataset.py` | Zone-label with 3D K-means | `--input v12/dataset_raw.csv --out v12` |
| `train_parent.py` | Train XGBoost zone classifier | (no args needed) |
| `train_children.py` | Train XGBoost regressor per zone (v19+) or MLP (v12–v18) | (no args needed) |
| `test_external.py` | Evaluate on test circuits | `--dir v12/test` |

## v12 Pipeline Commands (run in order)
```bash
# Step 1 — generates 8000 train + 200 test circuits
python v12/generate_dataset.py

# Step 2 — zone-label with K-means on (log_time, num_qubits, depth)
python v12/prepare_dataset.py --input v12/dataset_raw.csv --out v12

# Step 3
python v12/train_parent.py

# Step 4
python v12/train_children.py

# Step 5
python v12/test_external.py --dir v12/test
```

## New Version Pipeline (for v13+)
```bash
cp -r vXX vYY                  # copy all .py files from previous version
# update circuit types in generate_dataset.py as needed
python vYY/generate_dataset.py
python vYY/prepare_dataset.py --input vYY/dataset_raw.csv --out vYY
python vYY/train_parent.py
python vYY/train_children.py
python vYY/test_external.py --dir vYY/test              # generated 200 test circuits
python vYY/test_external.py --dir vYY/test/qaoa --out vYY/qaoa_test_results.csv  # 76 QAOA circuits
```

## New Version Pipeline (v34+) — pre-measured tests
```bash
cp -r vXX vYY
python vYY/generate_dataset.py
python vYY/prepare_dataset.py --input vYY/dataset_raw.csv --out vYY
python vYY/train_parent.py
python vYY/train_children.py
python vYY/premeasure.py --dir vYY/test      --out vYY/test_premeasured.csv   # pre-measure test circuits
python vYY/premeasure.py --dir vYY/test/qaoa --out vYY/qaoa_premeasured.csv   # pre-measure QAOA
python vYY/test_external.py --cached vYY/test_premeasured.csv
python vYY/test_external.py --cached vYY/qaoa_premeasured.csv --out vYY/qaoa_test_results.csv
```

**Note:** QAOA test circuits (76) live in `vYY/test/qaoa/` — copied from `v11/test/qaoa_combined/`. They are NOT regenerated, just copied when creating a new version.

**Note:** If reusing a previous version's dataset (skip generation), just copy dataset_raw.csv, circuits/, and test/ from the old version folder.

## 3D K-means Zone Algorithm (`prepare_dataset.py`)
```python
# Features: log(execution_time), num_qubits, depth — StandardScaled before clustering
X_raw  = np.column_stack([np.log(times), nqubits, depths])
scaler = StandardScaler()
X      = scaler.fit_transform(X_raw)
km     = KMeans(n_clusters=k, random_state=42, n_init=10)
labels = km.fit_predict(X)
# Sort clusters by mean log(time) → T1=fastest, TK=slowest
# Store sorted_centers_norm + scaler params in zone_boundaries.json for inference
```

## Zone Correction in Inference
```python
# inference.py — zone_for_circuit(t, nq, depth)
x = np.array([[np.log(t), nq, depth]])
x_scaled = (x - self._km_mean) / self._km_scale
dists = np.linalg.norm(self._km_centers - x_scaled, axis=1)
return self.zone_classes[int(np.argmin(dists))]
```

## File Structure Per Version
```
v12/
  *.py                     ← all 11 scripts (self-contained, use Path(__file__).parent)
  dataset_raw.csv          ← 8000 raw train circuits with execution times
  dataset_children.csv     ← zone-labeled (used for child training)
  dataset_parent.csv       ← same data
  zone_boundaries.json     ← {zone_names, k, kmeans_centers, scaler_mean, scaler_scale, method}
  circuits/                ← train .qasm files
  test/                    ← 200 test .qasm files
  test_raw.csv             ← 200 test circuits with execution times
  models/
    parent_xgb.json
    parent_meta.json       ← zone_classes, feature_cols
    zone_t1.json ... zone_t9.json   ← XGBoost child regressors (v19+) or .pt MLP (v12–v18)
    scaler_t1.pkl ... scaler_t9.pkl
  logs/
    generate.log
    prepare_dataset.log
    train_parent.log
    train_children.log
```

## Notes
- v13+: QUBIT_RANGE = (1, 25), DEPTH_RANGE = (2, 600), 12000 train + 200 test circuits (v17+)
- **v34+: QUBIT_RANGE = (1, 20)** — 25q circuits timeout too often; reduced to 20q max
- **v34+: timing uses `measure_all() + shots=1 + time_taken` in subprocess (180s timeout)** — fixes Aer 0.17.2 bug where `time_taken` returns ~40µs for circuits without measurements
- **v34+: `premeasure.py`** — pre-simulate test/QAOA circuits to CSV; use `test_external.py --cached` to skip re-simulation on every test run
- TIMING_RUNS = 3, take median
- **v19+**: Child models are XGBoost regressors (not MLP). `early_stopping_rounds=50` must be in the `XGBRegressor()` constructor, NOT in `.fit()` — XGBoost 3.x requirement.
- Log(y) regression target for all child models
- 32 canonical Aer gates hardcoded in `data_generation.py`
- normalize_circuit() called BEFORE timing in test_external.py (normalize-before-measure fix)
- No top-up — all circuits used as-is, zones assigned by K-means
- **TQ zone** (v19+): dedicated zone trained only on `qaoa_like` circuits. K-means runs only on non-qaoa circuits. `prepare_dataset.py` splits by `ctype == "qaoa_like"`.
- **Dedicated TQ zone insight**: real QAOA test circuits often don't get routed to TQ by the parent (feature distribution mismatch). TQ still helps via cascade.

---

## Version Recap — Full History

### v8
- 8000 circuits: dense/sparse/random/layered/cx_heavy | Dynamic time-boundary zones T1–T8
- **36/500 (7.2%)** external | First working pipeline, zones too coarse

### v9
- Same as v8, depth extended to 1000 | Trained and tested, no major improvement

### v10
- 10000 + top-up circuits | T1 zone was 16.9× wide → child MLP couldn't learn it
- All test circuits landed in T1 → near-zero accuracy
- **Lesson: zone span matters more than anything**

### v11
- Fixed with dynamic zone splitting (split if span > 3×, merge sparse tails) | T1–T6
- **147/500 (29.4%)** external | Top-up hit rate only ~6% (hard to generate fast circuits)

### v12 (old)
- K-means on log(time) only → structurally incoherent zones
- Children: 94–99% train accuracy → 20–41% test accuracy (severe overfit)
- **14/200 (7.0%)** — worst result
- **Lesson: K-means needs structural features (nq, depth), not just time**

### v13
- K-means on (log_time, num_qubits, depth) — 3D clustering | T1–T6 | 8000 circuits
- **110/200 (55.0%)** external | Introduced multi-zone cascade

### v14
- Same as v13, K=6 3D K-means | 8000 circuits, dense/sparse/random/layered
- **127/200 (63.5%)** external | **28/76 (36.8%)** QAOA | First QAOA test

### v15
- Added `geometric` type (random sparse gate sets, geometric distribution) | 8000 circuits
- **159/200 (79.5%)** external ↑ — geometric fills time-space uniformly, tighter zones
- **21/76 (27.6%)** QAOA ↓ — geometric rarely uses cx+rz+rx+h like QAOA

### v16
- 12000 circuits | Structural zones (qubit-based + shallow) → up to 47× wide → failed
- **89/200 (44.5%)** external | **23/76 (30.3%)** QAOA

### v17
- 12000 circuits | K=8 3D K-means | 4 types: dense/sparse/random/layered (no geometric)
- **145/200 (72.5%)** external | **25/76 (32.9%)** QAOA | More data helped but external down vs v15

### v18 ⭐ Best combined
- 12000 circuits: dense/sparse/random/layered×1500 + geometric×6000 (50/50)
- K=8 3D K-means | MLP children
- **159/200 (79.5%)** external | **36/76 (47.4%)** QAOA
- Best of both worlds — geometric kept zones tight, more data helped QAOA

### v19
- 12000 circuits: geometric×6000 + qaoa_like×6000 | First dedicated **TQ zone** (qaoa_like only)
- XGBoost children (5 min vs 5+ hours for MLP) | Parent: 98.12% accuracy
- **129/200 (64.5%)** external ↓ — lost dense/sparse/random/layered patterns
- **35/76 (46.1%)** QAOA — TQ zone didn't help directly (real QAOA not routed to TQ by parent)

### v20
- 12000 circuits: dense/sparse/random/layered×2400 each + qaoa_like×2400 | TQ zone + XGBoost
- **103/200 (51.5%)** external ↓ — without geometric, zones too wide (T2=29.9×!) → 0 direct passes in 5 zones
- **38/76 (50.0%)** QAOA ↑ — best QAOA ever (at time); TQ zone helps via cascade (0/76 direct, all via cascade)

### v21
- v18 dataset reused | XGBoost children | K=8 (same zones as v19)
- Zone spans: T1=31.3×, T2=34.4× — too wide for XGBoost to learn
- **106/200 (53.0%)** external | **23/76 (30.3%)** QAOA
- **Lesson: XGBoost can't handle wide zones; MLP was the reason v18 worked**

### v22
- 12000 unified circuits (single generator, 4 strategies: sparse/medium/dense/layered) | XGBoost K=8
- Zone spans: T1=16.2×, T2=30.0× — still wide; internal XGBoost accuracy 89–98% (PASS) but wrong distribution
- **87/200 (43.5%)** external | **17/76 (22.4%)** QAOA — trained on unified, tested on v18-style → mismatch
- **Lesson: unified generator creates different circuit distribution than standard types; model doesn't generalize across**

### v23
- v18 dataset reused | XGBoost children | **K=12** (more clusters → tighter zones)
- Zone spans: T1=10.6×, T2=16.0×, T3–T12=4.1–8.3×
- **124/200 (62.0%)** external | **41/76 (53.9%)** QAOA ← **new QAOA record**
- K=12 reduced T1 span from 31.3× to 10.6× → XGBoost ceiling ~62% even with tighter zones

### v24
- v18 dataset reused | XGBoost children | K=8 initial + **dynamic split** (split any zone >10×) → 12 final zones
- All final zones ≤9.5×; but XGBoost child accuracy still FAIL on T1 (75.79%) and T2 (71.79%)
- **112/200 (56.0%)** external | **41/76 (53.9%)** QAOA
- **Lesson: even with perfect zone spans, XGBoost tree structure can't learn the complex feature→time mapping**

### v25
- v18 dataset reused | **MLP children** + **K=12** zones (combining v18's MLP with v23's zone count)
- Internal per-zone accuracy (14345s training, 4 hours):
  ```
  T1  10.6×  nq=1-13   depth=0-132    50.88% FAIL
  T2  16.0×  nq=10-25  depth=2-62     43.22% FAIL
  T3   7.0×  nq=1-11   depth=2-222    66.79% FAIL
  T4   7.9×  nq=15-25  depth=7-137    61.88% FAIL
  T5   8.3×  nq=1-9    depth=126-401  46.89% FAIL
  T6   5.7×  nq=5-17   depth=22-235   63.03% FAIL
  T7   7.3×  nq=1-9    depth=340-600  68.91% FAIL
  T8   4.4×  nq=15-25  depth=49-263   84.62% FAIL
  T9   5.1×  nq=5-17   depth=154-408  82.79% FAIL
  T10  5.0×  nq=6-17   depth=371-600  91.26% PASS
  T11  4.1×  nq=15-25  depth=201-433  91.10% PASS
  T12  4.9×  nq=15-25  depth=380-600  94.18% PASS
  ```
- **Key finding**: PASSes only on zones with depth ≥ 200. Deep circuits are inherently predictable (depth dominates execution time). Shallow/mixed zones FAIL regardless of span.
- **K=12 zone structure issue**: K-means on (log_time, nq, depth) creates zones that mix structural diversity within time bands, making T5/T6/T7 harder to predict than v18's equivalent zones. v18 T5=81.25%, v25 T5=46.89% despite similar spans.
- **164/200 (82.0%)** external | **37/76 (48.7%)** QAOA
- Cascade breakdown: 32 direct (16%) + 132 recovered (66%) — cascade does most of the work
- Despite 9/12 zones FAIL internally, cascade rescued almost all mispredicted circuits
- **Lesson: K=12 + MLP beats K=8 + MLP** (82.0% vs 79.5%). More zones = more cascade options = higher recovery rate

### v26
- v18 dataset (12000) + 2833 qaoa_like circuits | K=12 + dedicated **TQ zone** | MLP children
- Parent: 86.01% accuracy (lower than v25's ~98% — TQ zone overlaps heavily in feature space)
- Internal per-zone: T10=91.8% PASS, T11=86.0% PASS, T12=87.8% PASS, TQ=73.4% FAIL; T1–T9 FAIL
- **169/200 (84.5%)** external ↑ | **40/76 (52.6%)** QAOA ↑ — beats v25 on both metrics
- Adding qaoa_like training data improves QAOA (+3.9%) AND external (+2.5%)
- **Lesson: qaoa_like in training + TQ zone helps even when parent can't route QAOA circuits to TQ directly**

### v27
- 12000 unified circuits (sparse 40% / medium 30% / dense 10% / layered 20%) | K=12 | MLP | **no trained parent** (2D centroid nq+depth)
- Internal per-zone accuracy: 27–46% ALL FAIL — unified data creates high variance within zones
- **178/200 (89.0%)** external ← **new external record** | **38/76 (50.0%)** QAOA
- Cascade breakdown: 110 direct (55%) + 68 recovered (34%) — much higher direct pass rate than v25 (16%)
- **Key paradox**: terrible internal accuracy but best external accuracy. Why?
  - Unified generator covers (nq, depth) space more uniformly → K-means zones better aligned with size/depth structure
  - 2D centroid routing assigns test circuits by structure → correctly placed despite bad time prediction internally
  - External test circuits (structured types) fall in more predictable regions than diverse unified training circuits
- **Lesson: unified data + MLP + no parent surprisingly outperforms v18 data + trained parent on external test**
- QAOA still limited (50.0%) — unified generator doesn't specifically cover cx+rz+rx+h patterns

### v28
- v25 models reused (no new training) | 2D centroid routing (nq+depth) — no trained parent
- **143/200 (71.5%)** external | **42/76 (55.3%)** QAOA ← **best QAOA record**
- Lower external than v25 (71.5% vs 82.0%) — 2D routing with v25's 3D-optimized zones misroutes more circuits
- **Lesson: 2D routing works better with zones built on unified data (v27) than 3D-optimized zones (v28)**

### v29
- 18000 unified circuits (sparse 40% / medium 30% / dense 10% / layered 20%) | **K=16** | MLP | **no trained parent** (2D centroid nq+depth)
- All 16 zones tight (max span 10.4×, most ≤6×) | 13/16 zones PASS internally (T1=63.5%, T2=75.0%, T4=81.7% FAIL)
- **182/200 (91.0%)** external | **39/76 (51.3%)** QAOA
- Also tested on 200 unified circuits: 186/200 (93.0%)
- More data (18k vs 12k) + more zones (K=16 vs K=12) → tighter zones → better child accuracy → higher cascade recovery
- **Lesson: scaling unified data + increasing K consistently improves external accuracy**

### v30
- 18000 unified circuits (sparse 35% / medium 25% / dense 10% / layered 15% / **cx_layered 15%**) | **K=16** | MLP | no trained parent (2D centroid nq+depth)
- cx_layered: alternating rotation + CX-only on ALL qubits — fills shallow+high-entanglement gap across all qubit counts
- 3/16 zones PASS internally (T13=87.5%, T15=87.0%, T16=93.7%)
- **193/200 (96.5%)** external ← **new external record** | **37/76 (48.7%)** QAOA
- Also tested on 200 unified circuits: 191/200 (95.5%)
- cx_layered filled the training gap where shallow circuits had n_cx=0 (70–79% of shallow circuits before) → child MLPs now see the full CX range at every depth
- QAOA slight drop (51.3%→48.7%) — Category A failures (n≥15, true time >162ms) remain out of training range; cx_layered zone shift slightly misrouted some borderline circuits
- **Lesson: cx_layered strategy significantly improves external accuracy (+5.5%) by covering the shallow+high-CX corner of training space**

---

## Results Summary Table

| Version | External | QAOA | Key Change |
|---------|----------|------|-----------|
| v11 | 29.4% | — | Dynamic zones fixed T1 |
| v13 | 55.0% | — | 3D K-means + cascade |
| v14 | 63.5% | 36.8% | K=6 3D K-means |
| v15 | 79.5% | 27.6% | + geometric (hurt QAOA) |
| v16 | 44.5% | 30.3% | Structural zones (failed) |
| v17 | 72.5% | 32.9% | K=8, 12k circuits |
| **v18** | **79.5%** | **47.4%** | **50/50 geometric + MLP — best combined** |
| v19 | 64.5% | 46.1% | TQ zone + XGBoost children |
| v20 | 51.5% | 50.0% | Standard types + TQ (wide zones hurt) |
| v21 | 53.0% | 30.3% | v18 data + XGBoost K=8 (wide zones) |
| v22 | 43.5% | 22.4% | Unified generator + XGBoost (distribution mismatch) |
| v23 | 62.0% | **53.9%** | v18 data + XGBoost K=12 (new QAOA record) |
| v24 | 56.0% | **53.9%** | v18 data + XGBoost dynamic split ≤10× |
| v25 | 82.0% | 48.7% | v18 data + MLP + K=12 |
| v26 | 84.5% | 52.6% | v18 + qaoa_like + MLP + K=12 + TQ zone |
| v27 | 89.0% | 50.0% | Unified 12k + MLP + no parent |
| v28 | 71.5% | **55.3%** | v25 models, no trained parent — 2D centroid routing; **best QAOA** |
| v29 | 91.0% | 51.3% | Unified 18k + MLP + K=16 + no parent |
| **v30** | **96.5%** | 48.7% | + cx_layered strategy — **new external record** |
| v34 | 71.7% | 68.4% | time_taken (multithread) timing + ≤20q + dynamic hyperparams |
| v34.1 | 95.6% | 74.7% | + warmup + **single-thread Aer** — the breakthrough |
| **v34.2** | **96.5%** | 74.7% (83.3% scoped ≤20q) | + **nd_blocks fusion feature** — best external on single-thread timing |

**Note**: v30 (96.5%) and v34.x external are NOT comparable — v30 used perf_counter on 200 v18-style circuits; v34.x uses single-thread time_taken on 315 ≤20q circuits. Within the time_taken regime, **v34.2 is the best external (96.5%)**; QAOA best is v34.1/v34.2 (74.7% raw, 83.3% scoped to the trained ≤20q range).

**v30 = best external on old timing. v34.2 = best external (96.5%) on single-thread time_taken; single-thread (v34.1) was the dominant lever, fusion feature (v34.2) is clean polish.**

### v34
- Same unified generator as v30: sparse 35% / medium 25% / dense 10% / layered 15% / cx_layered 15%
- **Key change 1 — timing fix**: `measure_all() + shots=1 + time_taken` in subprocess (180s timeout). v30 used `perf_counter` (Python overhead). `time_taken` is pure C++ Aer time. Bug: Aer 0.17.2 `time_taken` returns ~40µs constant for circuits WITHOUT measurements — fix is adding `measure_all()` before timing.
- **Key change 2 — QUBIT_RANGE = (1, 20)**: 25q circuits frequently timeout (>180s). Removed 3,618 circuits with 21–25q.
- **Key change 3 — dynamic hyperparameters**: batch_size/dropout/patience from zone count; hidden_dims from zone span; T1–T9 MSE loss, T10–T16 MAE loss.
- **Dataset**: 14,253 train circuits in v34/dataset_raw.csv (all ≤20q, QASM3, no empty/negative/dupes)
- **Result**: **71.7% external (226/315), 68.4% QAOA (52/76)**. 70 of 89 external fails were slow (>90ms) circuits — under-predicted ~2.4×. Diagnosis: `time_taken` is multithreaded → labels drift 10–20× with background CPU load, and the gate-fusion speedup (2.5–45× depending on structure) made the slow region unlearnable (R²=0.25 from gate counts; 246× span at fixed nq/depth).

### v34.1_add_warmup ⭐ best on single-thread timing
- v34's exact circuits, **re-timed** (`generate_dataset.py --resim`) with two timing changes:
  - **Warmup run**: 1 untimed run before the 3 timed runs — absorbs Aer cold-start (memory alloc, cache) so the median isn't inflated by run 1.
  - **Single-thread Aer**: `AerSimulator(max_parallel_threads=1, max_parallel_experiments=1)`. Aer's statevector sim is OpenMP-multithreaded — on a 12-core box it grabs all cores when idle, leftovers when busy, so multithread labels drift 10–20× with load. Single-thread → **2% drift, reproducible regardless of background load**, and concurrent with other jobs.
- **49 features** (dropped always-zero `n_four_qubit`/`n_five_qubit`).
- **The big win**: single-thread removes the fusion/multithreading speedup, collapsing slow-region variance (nq 18–20, depth 300–400: span **246×→66×**, gate-count linReg **R²=0.25→0.91**). Slow zones became learnable: **T14 30%→76%, T15 17%→83%, T16 27%→83%** internal.
- **Result**: **95.6% external (301/315), 74.7% QAOA (56/75) — new QAOA record.** Direct (no-cascade) pass also jumped: external 44.8%→74.3%. MAE: external 29ms.
- **CRITICAL**: external + QAOA test sets must be **re-premeasured with the same single-thread method** (`premeasure.py`, which calls the same `measure_execution_time`). Training on single-thread labels but testing against multithread truth would be a method mismatch and invalidate the result.

### v34.2_add_fusion_aware ⭐ best external on single-thread timing
- v34.1 + one new feature: **`nd_blocks`** (fusion-aware proxy) → **50 features**.
  - Definition: walk the gate sequence, greedily merge consecutive gates while their combined qubit-support stays ≤5 (Aer `max_fused_qubits=5`); **diagonal gates** (`z,s,sdg,t,tdg,rz,p,id,cz,cp,crz,rzz`) extend a run for free. Count the resulting non-diagonal blocks. Fewer blocks = better fusion = faster sim.
  - Computed from circuit **structure only** — NO re-simulation. Reused v34.1's single-thread labels; augmented all 3 CSVs in place (`augment_nd_blocks.py` / parallel `augment_train_fast.py`), verified 0 `total_gates` mismatches. `nd_blocks` is normalize-invariant on canonical-generator output, so the fast path skips `transpile`.
  - Same circuits, same single-thread+warmup timing, same K=16 zones as v34.1 (clustering uses log_time/nq/depth, not nd_blocks).
- **Why**: v34.1's residual QAOA misses were mid-size circuits over-predicted 2.6–3×. QAOA = {cx, rz, rx, h}; diagonal `rz` → long fusable chains → QAOA fuses better and runs faster than unified circuits of equal size. The model couldn't see fusion, so it overshot. `nd_blocks` exposes it. Pre-train validation: slow-region (nq≥15, depth≥100) linReg R² 0.874→0.971; QAOA mean nd_blocks 29 vs test-set 85.
- **Result**: **96.5% external (304/315)**, QAOA 74.7% raw (56/75) / **83.3% scoped ≤20q (55/66)**. External direct-pass 74.3%→76.8%. The targeted mid-size QAOA over-predictions were fixed (n17_p1 192%→14%, n18_p2 208%→3%, n19_p2 194%→11%); headline QAOA flat because remaining fails are >20q (out of range) or sub-10ms (noise floor) — neither fixable by a feature.
- **Verdict**: modest, interpretable gain, NOT a second breakthrough. Single-thread (v34.1) was the dominant lever; this is clean polish that also reduces cascade reliance.

### v34.3_support_25qubit (IN PROGRESS — 10-core re-sim) — extend to 25 qubits
- **Goal**: extend the trained range from ≤20q to ≤25q (covers the 7 out-of-range QAOA circuits + general 21–25q).
- **Why multi-core**: single-thread (1 core) is far too slow for 25q — a deep 25q circuit ≈ 30–45 min for warmup+3 runs (statevector doubles per qubit: 22q≈4.4s, 24q≈20s, 25q≈44s per run at moderate depth). 1-core full 25q generation was ETA ~12 days. So switched to **fixed 10 cores, pinned** (`taskset -c 0-9`, `max_parallel_threads=10`) — ~10× faster.
- **Reproducibility caveat**: fixed-N-core is clean ONLY if those N cores stay dedicated. `taskset -c 0-9` pins OUR process to cores 0–9, but does NOT keep other jobs off them — so the machine must stay free of other heavy work on 0–9 during the run, or labels pick up contention noise. (Single-thread needs no such guarantee; that's why it was the safe default. 10-core is a deliberate speed-vs-dedication trade for the 25q extension.)
- **Workflow = DECOUPLED generate then simulate** (not generate-one-sim-one):
  1. `generate_circuits_only.py` — builds all missing `.qasm` files (finish 22q + 23/24/25q at 700 each), NO timing → `circuits/` now has **17,753** files (14,253 @ 1–20q + 3,500 @ 21–25q, 700/qubit, fully balanced 1–25q).
  2. `generate_dataset.py --resim` under `taskset -c 0-9` (sim worker at `max_parallel_threads=10`, `QUBIT_RANGE=(1,25)`, timeout bumped 180→900s) — re-times ALL 17,753 circuits fresh at 10-core → `dataset_raw_10core.csv`. 0 skips. Resume-safe on the `_10core` filename.
- **File naming convention (CRITICAL — never mix timing methods in one CSV)**:
  - `dataset_raw_1core.csv` (15,456) + `dataset_raw_14253_1core.csv` (14,253) = preserved **single-thread** reference, untouched
  - `dataset_raw_10core.csv` = new **10-core** labels, 100% freshly re-simulated (no 1-core values reused)
- **PENDING (awaiting user confirmation, do NOT auto-run)**: after the training resim finishes, the **test sets must be re-premeasured at 10-core too** — train and test MUST share the timing method. Plan: preserve `test_premeasured_1core.csv`/`qaoa_premeasured_1core.csv`, then re-run `premeasure.py` under `taskset -c 0-9` → `test_premeasured_10core.csv`/`qaoa_premeasured_10core.csv`. Must run AFTER the training resim (not concurrent — both use cores 0–9 → would contend).
- **Status**: 10-core training resim running (~17k/17,753, ETA hours). prepare→train→test not yet done. Models still on v34.2 (single-thread). 25q results TBD.

### Key Lessons
1. Zone span must be tight — anything >10× makes XGBoost children fail
2. Geometric circuits fill (log_time, nq, depth) space uniformly → tighter K-means clusters
3. Dense/sparse/random/layered alone produce unlearnable wide zones (T2=29.9× in v20)
4. TQ zone helps QAOA via cascade even when the parent never routes real QAOA circuits to TQ
5. **XGBoost children vs MLP**: same v18 data → 79.5% MLP vs 53–62% XGBoost; MLP generalizes better over complex feature→time mappings
6. **K=12 > dynamic splitting**: K=12 direct clustering produces better zone structure than recursive K=2 bisection
7. Layered circuits cover QAOA patterns naturally ({rx, rz, h, cx} structure) — qaoa_like type not needed when layered is present
8. **Depth predicts time better than qubit count**: MLP zones with depth ≥ 200 consistently PASS (91–94%); shallow zones FAIL regardless of span or qubit count (v25 finding)
9. **Unified data + MLP paradox (v27)**: internal accuracy 27–46% (all FAIL) yet 89.0% external — unified generator covers (nq, depth) space uniformly, so K-means zones align with structural size/depth patterns; 2D centroid routing places external circuits correctly even when time predictions within zone are noisy
10. **qaoa_like + TQ zone improves both metrics (v26)**: adding 2833 qaoa_like circuits lifted external +2.5% AND QAOA +3.9% vs v25 — TQ zone provides a useful cascade option even though parent rarely routes real QAOA directly to TQ
11. **2D centroid routing is data-dependent**: works well when zones are built on uniformly-distributed data (v27: 89.0%); works poorly when zones are built on 3D-optimized v18 data then projected to 2D (v28: 71.5%)
12. **cx_layered fills shallow+high-CX gap (v30)**: unified generator had 60–79% n_cx=0 in shallow circuits; cx_layered (CX-only entanglement on ALL qubits, full depth range) lifted external +5.5% (91.0%→96.5%) by covering this gap across all qubit counts and depths
13. **time_taken vs perf_counter**: use `result.results[0].time_taken` (pure C++ simulator time) instead of `time.perf_counter()` (includes Python overhead) for cleaner training signal — applied from v31 onward
14. **Single-thread Aer is the biggest lever found so far (v34.1)**: `time_taken` is still multithreaded (OpenMP), so labels drift 10–20× with background CPU load AND carry gate-fusion speedup (2.5–45× depending on structure) that no count-based feature can see. Pinning `max_parallel_threads=1` makes labels reproducible (2% drift) and removes the fusion noise, collapsing slow-region variance 246×→66× and gate-count R² 0.25→0.91. Result: external 71.7%→95.6%, QAOA 68.4%→74.7%. **The slow-region failures were a measurement-quality problem, not a model/feature/zone problem.** Tradeoff: single-thread sims are slower per circuit, but can run concurrently with other jobs without label corruption.
15. **Train and test must share the exact timing method**: if training labels are single-thread but test truth is multithread, accuracy is meaningless. `premeasure.py` reuses the same `measure_execution_time`, so re-premeasure test+QAOA whenever the timing method changes.
16. **Warmup run**: 1 untimed Aer run before the 3 timed runs absorbs cold-start cost (memory alloc, cache) — keeps the median from being inflated by a slow first run, especially at sub-ms (T1) scale.
17. **Fusion-aware feature `nd_blocks` (v34.2)**: gate fusion (Aer merges runs of gates whose combined support ≤5 qubits into one unitary; diagonal gates fuse for free) is the one structural thing count/topology features can't see. A circuit that fuses well does far fewer statevector sweeps → much faster, even single-threaded. `nd_blocks` (count of non-diagonal fusable blocks) exposes it: slow-region linReg R² 0.87→0.97. Only helps on CLEAN single-thread labels — on v34's multithread data the same proxy added ~nothing (+0.02) because fusion was tangled with load noise. Effect: external 95.6%→96.5%, fixed the mid-size QAOA over-predictions (QAOA's rz chains fuse well → it was over-predicted before). Note: feature is normalize-invariant on canonical-generator circuits, so augmenting existing data needs no re-simulation and no transpile.
