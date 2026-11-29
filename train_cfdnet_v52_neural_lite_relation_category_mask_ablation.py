#!/usr/bin/env python3
"""Train a Neural-Lite relation-category masking ablation."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import torch

import train_cfdnet_v52_neural_lite as base


def main() -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--exclude-relations", required=True, choices=["support", "partial", "conflict", "unrelated"])
    parsed, remaining = parser.parse_known_args()
    relation_id = {"support": 0, "partial": 1, "conflict": 2, "unrelated": 3}[parsed.exclude_relations]
    original_loss = base.pair_supervision_loss

    def masked_pair_supervision_loss(out, data, pair_mask, weights):
        supervised_mask = pair_mask & (data.rel_y != relation_id)
        return original_loss(out, data, supervised_mask, weights)

    base.pair_supervision_loss = masked_pair_supervision_loss
    original_argv = sys.argv[:]
    sys.argv = [sys.argv[0], *remaining]
    try:
        result = base.main()
    finally:
        sys.argv = original_argv
        base.pair_supervision_loss = original_loss

    checkpoint_dir = ""
    for index, value in enumerate(remaining):
        if value == "--checkpoint-dir" and index + 1 < len(remaining):
            checkpoint_dir = remaining[index + 1]
            break
    if checkpoint_dir:
        directory = Path(checkpoint_dir)
        suffix = parsed.exclude_relations
        for checkpoint in directory.glob("cfdnet_v52_neural_lite_fold*.pt"):
            fold = checkpoint.stem.rsplit("fold", 1)[-1]
            target = directory / f"cfdnet_v52_neural_lite_minus_{suffix}_fold{fold}.pt"
            shutil.move(str(checkpoint), str(target))
    return result


if __name__ == "__main__":
    raise SystemExit(main())
