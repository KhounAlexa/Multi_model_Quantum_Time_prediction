#!/bin/bash
# v34.6 COLD-MEAN + MULTITHREAD + 1-25q full pipeline.
# Cold = 3 fresh subprocess runs/circuit, no warmup; mean of 3; MULTITHREAD (all cores);
# 1-25q (17,753 circuits). Machine dedicated => no cross-job contention. See data_generation.py.
cd /home/ubuntu/quantum/multi_models/v34.6_coldmean_mt_25q
set -e

echo "######## [1/6] COLD-MT RESIM (training circuits, 1-25q) $(date) ########"
python generate_dataset.py --resim --out .

echo "######## [2/6] PREMEASURE TEST (cold-mt, mean) $(date) ########"
python premeasure.py --dir test --out test_premeasured.csv

echo "######## [3/6] PREMEASURE QAOA (cold-mt, mean — 172 circuits) $(date) ########"
python premeasure.py --dir test/qaoa --out qaoa_premeasured.csv

echo "######## [4/6] PREPARE (K=16 zones on cold-mt labels) $(date) ########"
python prepare_dataset.py --input dataset_raw.csv --out .

echo "######## [5/6] TRAIN PARENT + CHILDREN $(date) ########"
python train_parent.py
python train_children.py --out .

echo "######## [6/6] TEST (external + QAOA) $(date) ########"
echo "===== EXTERNAL ====="
python test_external.py --cached test_premeasured.csv
echo "===== QAOA ====="
python test_external.py --cached qaoa_premeasured.csv --out qaoa_test_results.csv

echo "######## v34.6 COLD-MEAN MULTITHREAD PIPELINE DONE $(date) ########"
