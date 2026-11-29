#!/usr/bin/env python3
"""Train CFD-Net v5.2 Neural-Lite with support/partial-only relation supervision.

This ablation keeps the Neural-Lite architecture and case-level ranking loss
unchanged, but auxiliary pair supervision is applied only to relation labels
support and partial. Conflict and unrelated pair labels are ignored in the
auxiliary loss.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from train_cfdnet_v52_neural_lite import (
    CFDNetV52NeuralLite,
    NeuralLiteData,
    evaluate,
    ranking_loss,
    split_qids,
    summarize,
)


def support_partial_loss(out: dict[str, torch.Tensor], data: NeuralLiteData, pair_mask: torch.Tensor, weights: dict[str, float]):
    pos_mask = pair_mask & (data.rel_y <= 1)
    if pos_mask.sum() == 0:
        zero = out["rel_logits"].sum() * 0.0
        return zero, {"supervised_support_partial_pairs": 0}
    rel_loss = F.cross_entropy(out["rel_logits"][pos_mask], data.rel_y[pos_mask])
    field_loss = F.cross_entropy(out["field_logits"][pos_mask], data.field_y[pos_mask])
    q_pol_loss = F.cross_entropy(out["q_pol_logits"][pos_mask], data.q_pol_y[pos_mask])
    c_pol_loss = F.cross_entropy(out["c_pol_logits"][pos_mask], data.c_pol_y[pos_mask])
    nec_loss = F.cross_entropy(out["necessity_logits"][pos_mask], data.necessity_y[pos_mask])
    loss = (
        weights["relation"] * rel_loss
        + weights["field"] * field_loss
        + weights["polarity"] * 0.5 * (q_pol_loss + c_pol_loss)
        + weights["necessity"] * nec_loss
    )
    return loss, {
        "supervised_support_partial_pairs": int(pos_mask.sum().detach().cpu()),
        "rel_ce": float(rel_loss.detach().cpu()),
        "field_ce": float(field_loss.detach().cpu()),
        "q_pol_ce": float(q_pol_loss.detach().cpu()),
        "c_pol_ce": float(c_pol_loss.detach().cpu()),
        "necessity_ce": float(nec_loss.detach().cpu()),
    }


def run_fold(data: NeuralLiteData, fold: int, dev_qids: set[str], args: argparse.Namespace, device: torch.device) -> dict:
    train_qids = set(data.case_qids) - dev_qids
    train_case_mask, train_pair_mask = data.subset_mask(train_qids)
    dev_indices = [i for i, qid in enumerate(data.case_qids) if qid in dev_qids]
    train_indices = [i for i, qid in enumerate(data.case_qids) if qid in train_qids]
    model = CFDNetV52NeuralLite(data.input_dim, args.hidden_dim, 8, 10, 4, data.max_qf).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    weights = {"relation": args.relation_weight, "field": args.field_weight, "polarity": args.polarity_weight, "necessity": args.necessity_weight}
    best = None
    best_state = None
    history = []
    no_improve = 0
    stopped = False
    for epoch in range(1, args.epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        scores, out = model(data)
        p_loss, parts = support_partial_loss(out, data, train_pair_mask, weights)
        r_loss = ranking_loss(scores, data.case_labels, train_case_mask, data.case_qids)
        loss = p_loss + args.ranking_weight * r_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()
        if epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs:
            model.eval()
            with torch.no_grad():
                eval_scores, _ = model(data)
            score_np = eval_scores.detach().cpu().numpy()
            label_np = data.case_labels.detach().cpu().numpy()
            dev_metrics = evaluate(score_np, label_np, data.case_qids, dev_indices)
            train_metrics = evaluate(score_np, label_np, data.case_qids, train_indices)
            rec = {
                "epoch": epoch,
                "loss": float(loss.detach().cpu()),
                "pair_loss": float(p_loss.detach().cpu()),
                "ranking_loss": float(r_loss.detach().cpu()),
                "train_ndcg@10": train_metrics["ndcg@10"],
                "dev_ndcg@10": dev_metrics["ndcg@10"],
                **parts,
            }
            history.append(rec)
            improved = best is None or dev_metrics["ndcg@10"] > best["dev_metrics"]["ndcg@10"] + args.early_stop_min_delta
            if improved:
                best = {"epoch": epoch, "train_metrics": train_metrics, "dev_metrics": dev_metrics, "loss": rec}
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
            print(json.dumps({"fold": fold, **rec}, ensure_ascii=False), flush=True)
            if args.early_stop_patience and no_improve >= args.early_stop_patience:
                stopped = True
                break
    if best_state is not None and args.checkpoint_dir:
        out_dir = Path(args.checkpoint_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, out_dir / f"cfdnet_v52_neural_lite_support_partial_only_fold{fold}.pt")
    assert best is not None
    return {
        "fold": fold,
        "train_qids": len(train_qids),
        "dev_qids": len(dev_qids),
        "train_rows": len(train_indices),
        "dev_rows": len(dev_indices),
        "best": best,
        "history": history,
        "stopped_early": stopped,
        "epochs_ran": history[-1]["epoch"] if history else 0,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tensors", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--report-md", required=True, type=Path)
    ap.add_argument("--checkpoint-dir", default="")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--hidden-dim", type=int, default=192)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--grad-clip", type=float, default=2.0)
    ap.add_argument("--relation-weight", type=float, default=1.0)
    ap.add_argument("--field-weight", type=float, default=0.35)
    ap.add_argument("--polarity-weight", type=float, default=0.25)
    ap.add_argument("--necessity-weight", type=float, default=0.25)
    ap.add_argument("--ranking-weight", type=float, default=0.4)
    ap.add_argument("--early-stop-patience", type=int, default=20)
    ap.add_argument("--early-stop-min-delta", type=float, default=1e-5)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    data = NeuralLiteData(args.tensors, device)
    all_qids = sorted(set(data.case_qids))
    folds = split_qids(all_qids, args.folds, args.seed)
    fold_reports = [run_fold(data, i, set(dev), args, device) for i, dev in enumerate(folds)]
    metric_values = defaultdict(list)
    for fr in fold_reports:
        for metric, value in fr["best"]["dev_metrics"].items():
            if metric != "qid_count":
                metric_values[metric].append(float(value))
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    summary = {
        "stage": "v5.2_neural_lite_relation_ablation_support_partial_only",
        "tensors": str(args.tensors),
        "device": str(device),
        "num_pairs": data.num_pairs,
        "num_cases": data.num_cases,
        "qid_count": len(all_qids),
        "label_counts": dict(Counter(str(int(x)) for x in data.case_labels.detach().cpu().numpy())),
        "folds": fold_reports,
        "summary": {m: summarize(vals) for m, vals in metric_values.items()},
        "config": config,
        "supervision_note": "Same Neural-Lite architecture as full relation model; support/partial labels supervise auxiliary pair heads, conflict/unrelated labels are ignored.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    lines = [
        "# CFD-Net v5.2 Neural-Lite relation ablation: support/partial only",
        "",
        f"- device: {device}",
        f"- cases: {data.num_cases}",
        f"- pairs: {data.num_pairs}",
        "",
        "| metric | mean | std |",
        "|---|---:|---:|",
    ]
    for metric, stat in summary["summary"].items():
        lines.append(f"| {metric} | {stat['mean']:.6f} | {stat['std']:.6f} |")
    args.report_md.parent.mkdir(parents=True, exist_ok=True)
    args.report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "report": str(args.report_md), "summary": summary["summary"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
