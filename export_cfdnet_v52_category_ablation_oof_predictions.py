#!/usr/bin/env python3
"""Export out-of-fold scores for a Neural-Lite relation-category ablation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/root/workspace/pythonProject/experiments_new_cfd_net_v5_fielddistill_20260806")
sys.path.insert(0, str(ROOT / "scripts"))

from train_cfdnet_v52_neural_lite import CFDNetV52NeuralLite, NeuralLiteData, split_qids  # noqa: E402


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tensors", required=True, type=Path)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--checkpoint-dir", required=True, type=Path)
    ap.add_argument("--exclude-relations", required=True, choices=["support", "partial", "conflict", "unrelated"])
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    data = NeuralLiteData(args.tensors, device)
    run = read_json(args.run)
    hidden_dim = int(run.get("config", {}).get("hidden_dim", 192))
    all_qids = data.case_qids
    score = np.full(data.num_cases, np.nan, dtype=np.float64)
    for fold, dev_qids in enumerate(split_qids(sorted(set(all_qids)), args.folds, args.seed)):
        model = CFDNetV52NeuralLite(
            input_dim=data.input_dim,
            hidden_dim=hidden_dim,
            num_types=8,
            num_fields=10,
            num_polarities=4,
            max_qf=data.max_qf,
        ).to(device)
        checkpoint = args.checkpoint_dir / f"cfdnet_v52_neural_lite_minus_{args.exclude_relations}_fold{fold}.pt"
        state = torch.load(checkpoint, map_location=device)
        model.load_state_dict(state)
        model.eval()
        with torch.no_grad():
            values, _ = model(data)
        dev_set = set(dev_qids)
        dev_indices = [i for i, qid in enumerate(all_qids) if qid in dev_set]
        arr = values.detach().cpu().numpy().astype(np.float64)
        score[dev_indices] = arr[dev_indices]
    if np.isnan(score).any():
        raise RuntimeError(f"Missing OOF scores: {int(np.isnan(score).sum())}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for index, value in enumerate(score):
            handle.write(json.dumps({
                "qid": str(data.case_qids[index]),
                "candidate_id": str(data.case_candidate_ids[index]),
                "label": float(data.case_labels[index].detach().cpu()),
                "score": float(value),
                "excluded_relation": args.exclude_relations,
            }, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({"output": str(args.output), "rows": int(data.num_cases), "qids": len(set(all_qids))}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
