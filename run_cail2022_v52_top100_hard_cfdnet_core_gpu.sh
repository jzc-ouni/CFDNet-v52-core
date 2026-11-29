#!/usr/bin/env bash
set -euo pipefail

cd /root/workspace/pythonProject/experiments_new_cfd_net_v5_fielddistill_20260806

PY=/usr/local/miniconda3/envs/py312/bin/python
SELECTION=annotations/cail2022_v52_stage2_top100_hard_selection.jsonl
RELATIONS=annotations/cail2022_v52_stage2_top100_hard_factor_pair_labels_final_v52_protocolB.jsonl
LIGHT=features/cail2022_v52_stage2_top100_hard_cfdnet_light_features_protocolB.jsonl
TENSOR=features/cail2022_v52_stage2_top100_hard_cfdnet_v52_neural_lite_tensors_delta.npz
CACHE=caches/cail2022_v52_top100_hard/delta_factor_embeddings.npz

echo "START cail2022 top100-hard core GPU $(date -Is)"

echo "STEP build DELTA tensors $(date -Is)"
$PY scripts/build_cfdnet_v52_neural_lite_tensors.py \
  --selection "$SELECTION" \
  --relation-labels "$RELATIONS" \
  --output "$TENSOR" \
  --report reports/cail2022_v52_stage2_top100_hard_cfdnet_v52_neural_lite_tensors_delta_report.json \
  --embedding-cache "$CACHE" \
  --model /root/workspace/models/DELTA_CH \
  --device cuda \
  --batch-size 96 \
  --max-length 128

COMMON="--tensors $TENSOR --device cuda --folds 5 --seed 42 --epochs 200 --eval-every 5 --early-stop-patience 20 --early-stop-min-delta 0.00001"

echo "STEP no_relation $(date -Is)"
$PY scripts/train_cfdnet_v52_neural_lite.py $COMMON \
  --relation-weight 0 --field-weight 0 --polarity-weight 0 --necessity-weight 0 --ranking-weight 0.4 \
  --output runs/cail2022_v52_stage2_top100_hard_cfdnet_no_relation.json \
  --report-md reports/cail2022_v52_stage2_top100_hard_cfdnet_no_relation.md \
  --checkpoint-dir checkpoints/cail2022_v52_stage2_top100_hard/no_relation

echo "STEP full_relation $(date -Is)"
$PY scripts/train_cfdnet_v52_neural_lite.py $COMMON \
  --relation-weight 1.0 --field-weight 0.35 --polarity-weight 0.25 --necessity-weight 0.25 --ranking-weight 0.4 \
  --output runs/cail2022_v52_stage2_top100_hard_cfdnet_full_relation.json \
  --report-md reports/cail2022_v52_stage2_top100_hard_cfdnet_full_relation.md \
  --checkpoint-dir checkpoints/cail2022_v52_stage2_top100_hard/full_relation

echo "STEP support_partial_only $(date -Is)"
$PY scripts/train_cfdnet_v52_neural_lite_support_partial_only_ablation.py $COMMON \
  --relation-weight 1.0 --field-weight 0.35 --polarity-weight 0.25 --necessity-weight 0.25 --ranking-weight 0.4 \
  --output runs/cail2022_v52_stage2_top100_hard_cfdnet_support_partial_only.json \
  --report-md reports/cail2022_v52_stage2_top100_hard_cfdnet_support_partial_only.md \
  --checkpoint-dir checkpoints/cail2022_v52_stage2_top100_hard/support_partial_only

echo "STEP residual_full $(date -Is)"
$PY scripts/train_cfdnet_v52_residual_full.py \
  --tensors "$TENSOR" --base-features "$LIGHT" --base-feature-name relation_rule_score \
  --device cuda --folds 5 --seed 42 --epochs 200 --eval-every 5 --early-stop-patience 20 --early-stop-min-delta 0.00001 \
  --relation-weight 1.0 --field-weight 0.35 --polarity-weight 0.25 --necessity-weight 0.25 --ranking-weight 0.4 \
  --output runs/cail2022_v52_stage2_top100_hard_cfdnet_residual_full.json \
  --report-md reports/cail2022_v52_stage2_top100_hard_cfdnet_residual_full.md \
  --checkpoint-dir checkpoints/cail2022_v52_stage2_top100_hard/residual_full

echo "DONE cail2022 top100-hard core GPU $(date -Is)"
