#!/usr/bin/env bash
set -euo pipefail

cd /root/workspace/pythonProject/experiments_new_cfd_net_v5_fielddistill_20260806

PY=/usr/local/miniconda3/envs/py312/bin/python
TENSOR=features/cail2022_v52_stage2_top100_hard_cfdnet_v52_neural_lite_tensors_delta.npz
COMMON="--tensors $TENSOR --device cuda --folds 5 --seed 42 --epochs 200 --eval-every 5 --early-stop-patience 20 --early-stop-min-delta 0.00001 --relation-weight 1.0 --field-weight 0.35 --polarity-weight 0.25 --necessity-weight 0.25 --ranking-weight 0.4"

echo "START cail2022 top100-hard relation category ablation $(date -Is)"

echo "STEP full_minus_conflict $(date -Is)"
$PY scripts/train_cfdnet_v52_neural_lite_relation_category_mask_ablation.py $COMMON \
  --exclude-relations conflict \
  --output runs/cail2022_v52_stage2_top100_hard_cfdnet_full_minus_conflict.json \
  --report-md reports/cail2022_v52_stage2_top100_hard_cfdnet_full_minus_conflict.md \
  --checkpoint-dir checkpoints/cail2022_v52_stage2_top100_hard/full_minus_conflict

echo "STEP full_minus_unrelated $(date -Is)"
$PY scripts/train_cfdnet_v52_neural_lite_relation_category_mask_ablation.py $COMMON \
  --exclude-relations unrelated \
  --output runs/cail2022_v52_stage2_top100_hard_cfdnet_full_minus_unrelated.json \
  --report-md reports/cail2022_v52_stage2_top100_hard_cfdnet_full_minus_unrelated.md \
  --checkpoint-dir checkpoints/cail2022_v52_stage2_top100_hard/full_minus_unrelated

echo "DONE cail2022 top100-hard relation category ablation $(date -Is)"
