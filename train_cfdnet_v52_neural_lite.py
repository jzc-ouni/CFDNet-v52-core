#!/usr/bin/env python3
"""Train CFD-Net v5.2 Neural-Lite.

Stage-1 model:
  DELTA factor embeddings (frozen/precomputed)
  + FactorPairMLP with relation/field/polarity/necessity supervision
  + differentiable coverage/missingness/conflict aggregation
  + ScoreMLP with query-local ranking loss

This is the first neural version after the CPU-only aggregation sanity check.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def ndcg_at_k(labels: list[float], scores: list[float], k: int) -> float:
    if not labels:
        return 0.0
    order = sorted(range(len(labels)), key=lambda i: (-scores[i], i))[:k]
    dcg = sum((2 ** labels[i] - 1) / math.log2(rank + 2) for rank, i in enumerate(order))
    ideal = sorted(labels, reverse=True)[:k]
    idcg = sum((2 ** label - 1) / math.log2(rank + 2) for rank, label in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def average_precision(labels: list[float], scores: list[float], threshold: float = 2.0) -> float:
    if not any(x >= threshold for x in labels):
        return 0.0
    order = sorted(range(len(labels)), key=lambda i: (-scores[i], i))
    hit = 0
    precisions: list[float] = []
    for rank, idx in enumerate(order, 1):
        if labels[idx] >= threshold:
            hit += 1
            precisions.append(hit / rank)
    return sum(precisions) / sum(1 for x in labels if x >= threshold)


def mrr(labels: list[float], scores: list[float], threshold: float = 2.0) -> float:
    order = sorted(range(len(labels)), key=lambda i: (-scores[i], i))
    for rank, idx in enumerate(order, 1):
        if labels[idx] >= threshold:
            return 1.0 / rank
    return 0.0


def split_qids(qids: list[str], folds: int, seed: int) -> list[list[str]]:
    ordered = sorted(qids, key=lambda q: hashlib.sha256(f"{seed}:{q}".encode()).hexdigest())
    result = [[] for _ in range(folds)]
    for i, qid in enumerate(ordered):
        result[i % folds].append(qid)
    return result


def summarize(values: list[float]) -> dict[str, float]:
    return {"mean": mean(values) if values else 0.0, "std": pstdev(values) if len(values) > 1 else 0.0}


class NeuralLiteData:
    def __init__(self, path: Path, device: torch.device):
        raw = np.load(path, allow_pickle=True)
        self.q_emb = torch.from_numpy(raw["q_emb"].astype("float32")).to(device)
        self.c_emb = torch.from_numpy(raw["c_emb"].astype("float32")).to(device)
        self.case_id = torch.from_numpy(raw["case_id"].astype("int64")).to(device)
        self.q_factor_index = torch.from_numpy(raw["q_factor_index"].astype("int64")).to(device)
        self.q_importance = torch.from_numpy(raw["q_importance"].astype("float32")).to(device)
        self.q_type = torch.from_numpy(raw["q_type"].astype("int64")).to(device)
        self.c_type = torch.from_numpy(raw["c_type"].astype("int64")).to(device)
        self.q_field = torch.from_numpy(raw["q_field"].astype("int64")).to(device)
        self.c_field = torch.from_numpy(raw["c_field"].astype("int64")).to(device)
        self.rel_y = torch.from_numpy(raw["rel_y"].astype("int64")).to(device)
        self.field_y = torch.from_numpy(raw["field_y"].astype("int64")).to(device)
        self.q_pol_y = torch.from_numpy(raw["q_pol_y"].astype("int64")).to(device)
        self.c_pol_y = torch.from_numpy(raw["c_pol_y"].astype("int64")).to(device)
        self.necessity_y = torch.from_numpy(raw["necessity_y"].astype("int64")).to(device)
        self.case_labels = torch.from_numpy(raw["case_labels"].astype("float32")).to(device)
        self.case_q_importance = torch.from_numpy(raw["case_q_importance"].astype("float32")).to(device)
        self.case_q_seen = torch.from_numpy(raw["case_q_seen"].astype(bool)).to(device)
        self.case_qids = [str(x) for x in raw["case_qids"].tolist()]
        self.case_candidate_ids = [str(x) for x in raw["case_candidate_ids"].tolist()]
        self.relations = [str(x) for x in raw["relations"].tolist()]
        self.num_cases = int(self.case_labels.shape[0])
        self.num_pairs = int(self.rel_y.shape[0])
        self.max_qf = int(self.case_q_seen.shape[1])
        self.input_dim = int(self.q_emb.shape[1])

    def subset_mask(self, train_qids: set[str]) -> tuple[torch.Tensor, torch.Tensor]:
        case_mask_np = np.array([qid in train_qids for qid in self.case_qids], dtype=bool)
        case_mask = torch.from_numpy(case_mask_np).to(self.case_labels.device)
        pair_mask = case_mask[self.case_id]
        return case_mask, pair_mask


class CFDNetV52NeuralLite(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_types: int,
        num_fields: int,
        num_polarities: int,
        max_qf: int,
    ):
        super().__init__()
        self.max_qf = max_qf
        self.q_proj = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.c_proj = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        emb_dim = 16
        self.type_emb = nn.Embedding(num_types, emb_dim)
        self.field_emb = nn.Embedding(num_fields, emb_dim)
        pair_in = hidden_dim * 4 + 1 + emb_dim * 4 + 1
        self.pair_mlp = nn.Sequential(
            nn.Linear(pair_in, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
        )
        self.rel_head = nn.Linear(hidden_dim, 4)
        self.field_head = nn.Linear(hidden_dim, 4)
        self.q_pol_head = nn.Linear(hidden_dim, num_polarities)
        self.c_pol_head = nn.Linear(hidden_dim, num_polarities)
        self.necessity_head = nn.Linear(hidden_dim, 3)
        self.score_mlp = nn.Sequential(
            nn.Linear(17, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(hidden_dim, 1),
        )

    def pair_forward(self, data: NeuralLiteData) -> dict[str, torch.Tensor]:
        q = F.normalize(self.q_proj(data.q_emb), dim=-1)
        c = F.normalize(self.c_proj(data.c_emb), dim=-1)
        cosine = (q * c).sum(dim=-1, keepdim=True)
        q_imp = torch.clamp(data.q_importance[:, None] / 3.0, 0.0, 1.0)
        x = torch.cat(
            [
                q,
                c,
                torch.abs(q - c),
                q * c,
                cosine,
                self.type_emb(data.q_type),
                self.type_emb(data.c_type),
                self.field_emb(data.q_field),
                self.field_emb(data.c_field),
                q_imp,
            ],
            dim=-1,
        )
        h = self.pair_mlp(x)
        return {
            "pair_hidden": h,
            "rel_logits": self.rel_head(h),
            "field_logits": self.field_head(h),
            "q_pol_logits": self.q_pol_head(h),
            "c_pol_logits": self.c_pol_head(h),
            "necessity_logits": self.necessity_head(h),
        }

    def aggregate_scores(self, data: NeuralLiteData, out: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        rel_prob = F.softmax(out["rel_logits"], dim=-1)
        field_prob = F.softmax(out["field_logits"], dim=-1)
        c_pol_prob = F.softmax(out["c_pol_logits"], dim=-1)
        support = rel_prob[:, 0]
        partial = rel_prob[:, 1]
        conflict = rel_prob[:, 2]
        unrelated = rel_prob[:, 3]
        coverage_pair = support + 0.5 * partial
        field_mismatch = field_prob[:, 2]
        c_negative = c_pol_prob[:, 1]

        flat_size = data.num_cases * data.max_qf
        flat_index = data.case_id * data.max_qf + data.q_factor_index

        def scatter_amax(values: torch.Tensor) -> torch.Tensor:
            target = torch.zeros(flat_size, device=values.device, dtype=values.dtype)
            target.scatter_reduce_(0, flat_index, values, reduce="amax", include_self=True)
            return target.view(data.num_cases, data.max_qf)

        cov_q = scatter_amax(coverage_pair)
        support_q = scatter_amax(support)
        conflict_q = scatter_amax(conflict)
        field_q = scatter_amax(field_mismatch)
        neg_q = scatter_amax(c_negative)

        seen = data.case_q_seen.float()
        imp = torch.where(data.case_q_seen, torch.clamp(data.case_q_importance, min=1.0), torch.zeros_like(data.case_q_importance))
        denom = torch.clamp(imp.sum(dim=-1), min=1e-6)
        critical = (data.case_q_importance >= 3).float() * seen
        critical_denom = torch.clamp(critical.sum(dim=-1), min=1e-6)

        weighted_coverage = (cov_q * imp).sum(dim=-1) / denom
        weighted_support = (support_q * imp).sum(dim=-1) / denom
        weighted_conflict = (conflict_q * imp).sum(dim=-1) / denom
        weighted_field = (field_q * imp).sum(dim=-1) / denom
        weighted_neg = (neg_q * imp).sum(dim=-1) / denom
        missing = 1.0 - cov_q
        weighted_missing = (missing * imp).sum(dim=-1) / denom
        critical_missing = (missing * critical).sum(dim=-1) / critical_denom
        critical_conflict = (conflict_q * critical).sum(dim=-1) / critical_denom

        pair_sum = torch.zeros(data.num_cases, device=support.device)
        pair_cnt = torch.zeros(data.num_cases, device=support.device)
        for values, name in []:
            pass
        pair_cnt.scatter_add_(0, data.case_id, torch.ones_like(support))
        eps = 1e-6
        def case_mean(values: torch.Tensor) -> torch.Tensor:
            total = torch.zeros(data.num_cases, device=values.device)
            total.scatter_add_(0, data.case_id, values)
            return total / torch.clamp(pair_cnt, min=eps)

        support_rate = case_mean(support)
        partial_rate = case_mean(partial)
        conflict_rate = case_mean(conflict)
        unrelated_rate = case_mean(unrelated)
        field_rate = case_mean(field_mismatch)
        neg_rate = case_mean(c_negative)
        rel_weighted = support_rate + 0.5 * partial_rate - conflict_rate

        agg = torch.stack(
            [
                weighted_coverage,
                weighted_support,
                weighted_missing,
                weighted_conflict,
                weighted_field,
                weighted_neg,
                critical_missing,
                critical_conflict,
                support_rate,
                partial_rate,
                conflict_rate,
                unrelated_rate,
                field_rate,
                neg_rate,
                rel_weighted,
                torch.log1p(pair_cnt),
                (seen.sum(dim=-1) / max(1, data.max_qf)),
            ],
            dim=-1,
        )
        scores = self.score_mlp(agg).squeeze(-1)
        return scores, {
            "agg": agg,
            "weighted_coverage": weighted_coverage,
            "weighted_missing": weighted_missing,
            "weighted_conflict": weighted_conflict,
            "critical_missing": critical_missing,
        }

    def forward(self, data: NeuralLiteData) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        out = self.pair_forward(data)
        scores, agg = self.aggregate_scores(data, out)
        out.update(agg)
        return scores, out


def pair_supervision_loss(out: dict[str, torch.Tensor], data: NeuralLiteData, pair_mask: torch.Tensor, weights: dict[str, float]) -> tuple[torch.Tensor, dict[str, float]]:
    if pair_mask.sum() == 0:
        zero = out["rel_logits"].sum() * 0.0
        return zero, {}
    rel_loss = F.cross_entropy(out["rel_logits"][pair_mask], data.rel_y[pair_mask])
    field_loss = F.cross_entropy(out["field_logits"][pair_mask], data.field_y[pair_mask])
    q_pol_loss = F.cross_entropy(out["q_pol_logits"][pair_mask], data.q_pol_y[pair_mask])
    c_pol_loss = F.cross_entropy(out["c_pol_logits"][pair_mask], data.c_pol_y[pair_mask])
    nec_loss = F.cross_entropy(out["necessity_logits"][pair_mask], data.necessity_y[pair_mask])
    loss = (
        weights["relation"] * rel_loss
        + weights["field"] * field_loss
        + weights["polarity"] * 0.5 * (q_pol_loss + c_pol_loss)
        + weights["necessity"] * nec_loss
    )
    parts = {
        "rel_ce": float(rel_loss.detach().cpu()),
        "field_ce": float(field_loss.detach().cpu()),
        "q_pol_ce": float(q_pol_loss.detach().cpu()),
        "c_pol_ce": float(c_pol_loss.detach().cpu()),
        "necessity_ce": float(nec_loss.detach().cpu()),
    }
    return loss, parts


def ranking_loss(scores: torch.Tensor, labels: torch.Tensor, case_mask: torch.Tensor, qids: list[str]) -> torch.Tensor:
    losses: list[torch.Tensor] = []
    q_to_indices: dict[str, list[int]] = defaultdict(list)
    active = case_mask.detach().cpu().numpy().astype(bool)
    for i, qid in enumerate(qids):
        if active[i]:
            q_to_indices[qid].append(i)
    for idxs in q_to_indices.values():
        if len(idxs) < 2:
            continue
        idx = torch.tensor(idxs, device=scores.device, dtype=torch.long)
        s = scores.index_select(0, idx)
        y = labels.index_select(0, idx)
        preferred = y[:, None] > y[None, :]
        if not preferred.any():
            continue
        margin = s[:, None] - s[None, :]
        gap = torch.clamp(y[:, None] - y[None, :], min=0.0)
        losses.append((F.softplus(-margin)[preferred] * gap[preferred]).mean())
    return torch.stack(losses).mean() if losses else scores.sum() * 0.0


def evaluate(scores: np.ndarray, labels: np.ndarray, qids: list[str], indices: list[int]) -> dict[str, float]:
    groups: dict[str, list[int]] = defaultdict(list)
    for i in indices:
        groups[qids[i]].append(i)
    ndcg10: list[float] = []
    ndcg20: list[float] = []
    ap: list[float] = []
    rr: list[float] = []
    for idxs in groups.values():
        local_labels = [float(labels[i]) for i in idxs]
        local_scores = [float(scores[i]) for i in idxs]
        ndcg10.append(ndcg_at_k(local_labels, local_scores, 10))
        ndcg20.append(ndcg_at_k(local_labels, local_scores, 20))
        ap.append(average_precision(local_labels, local_scores))
        rr.append(mrr(local_labels, local_scores))
    return {
        "ndcg@10": mean(ndcg10) if ndcg10 else 0.0,
        "ndcg@20": mean(ndcg20) if ndcg20 else 0.0,
        "map": mean(ap) if ap else 0.0,
        "mrr": mean(rr) if rr else 0.0,
        "qid_count": float(len(groups)),
    }


def run_fold(data: NeuralLiteData, fold: int, dev_qids: set[str], args: argparse.Namespace, device: torch.device) -> dict[str, Any]:
    train_qids = set(data.case_qids) - dev_qids
    train_case_mask, train_pair_mask = data.subset_mask(train_qids)
    dev_indices = [i for i, qid in enumerate(data.case_qids) if qid in dev_qids]
    train_indices = [i for i, qid in enumerate(data.case_qids) if qid in train_qids]
    model = CFDNetV52NeuralLite(
        input_dim=data.input_dim,
        hidden_dim=args.hidden_dim,
        num_types=8,
        num_fields=10,
        num_polarities=4,
        max_qf=data.max_qf,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    weights = {"relation": args.relation_weight, "field": args.field_weight, "polarity": args.polarity_weight, "necessity": args.necessity_weight}
    history: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    best_state: dict[str, torch.Tensor] | None = None
    no_improve_evals = 0
    stopped_early = False

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        scores, out = model(data)
        p_loss, parts = pair_supervision_loss(out, data, train_pair_mask, weights)
        r_loss = ranking_loss(scores, data.case_labels, train_case_mask, data.case_qids)
        loss = p_loss + args.ranking_weight * r_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        if epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs:
            model.eval()
            with torch.no_grad():
                eval_scores, eval_out = model(data)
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
                best = {
                    "epoch": epoch,
                    "train_metrics": train_metrics,
                    "dev_metrics": dev_metrics,
                    "loss": rec,
                }
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve_evals = 0
            else:
                no_improve_evals += 1
            print(json.dumps({"fold": fold, **rec}, ensure_ascii=False), flush=True)
            if args.early_stop_patience and no_improve_evals >= args.early_stop_patience:
                stopped_early = True
                print(
                    json.dumps(
                        {
                            "fold": fold,
                            "event": "early_stop",
                            "epoch": epoch,
                            "best_epoch": best["epoch"] if best else None,
                            "best_dev_ndcg@10": best["dev_metrics"]["ndcg@10"] if best else None,
                            "patience": args.early_stop_patience,
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
                break

    if best_state is not None and args.checkpoint_dir:
        out_dir = Path(args.checkpoint_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, out_dir / f"cfdnet_v52_neural_lite_fold{fold}.pt")
    assert best is not None
    return {
        "fold": fold,
        "train_qids": len(train_qids),
        "dev_qids": len(dev_qids),
        "train_rows": len(train_indices),
        "dev_rows": len(dev_indices),
        "best": best,
        "history": history,
        "stopped_early": stopped_early,
        "epochs_ran": history[-1]["epoch"] if history else 0,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tensors", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--report-md", required=True, type=Path)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--hidden-dim", type=int, default=192)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--grad-clip", type=float, default=2.0)
    ap.add_argument("--relation-weight", type=float, default=1.0)
    ap.add_argument("--field-weight", type=float, default=0.35)
    ap.add_argument("--polarity-weight", type=float, default=0.25)
    ap.add_argument("--necessity-weight", type=float, default=0.25)
    ap.add_argument("--ranking-weight", type=float, default=0.40)
    ap.add_argument("--early-stop-patience", type=int, default=0, help="Stop a fold after this many evals without dev NDCG@10 improvement; 0 disables.")
    ap.add_argument("--early-stop-min-delta", type=float, default=0.0)
    ap.add_argument("--limit-folds", type=int, default=0)
    ap.add_argument("--checkpoint-dir", default="")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    data = NeuralLiteData(args.tensors, device)
    all_qids = sorted(set(data.case_qids))
    folds = split_qids(all_qids, args.folds, args.seed)
    if args.limit_folds:
        folds = folds[: args.limit_folds]
    fold_reports = [run_fold(data, i, set(dev_qids), args, device) for i, dev_qids in enumerate(folds)]

    metric_values: dict[str, list[float]] = defaultdict(list)
    for fr in fold_reports:
        for metric, value in fr["best"]["dev_metrics"].items():
            if metric != "qid_count":
                metric_values[metric].append(float(value))
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    summary = {
        "stage": "v5.2_protocolB_neural_lite",
        "tensors": str(args.tensors),
        "device": str(device),
        "num_pairs": data.num_pairs,
        "num_cases": data.num_cases,
        "qid_count": len(all_qids),
        "label_counts": dict(Counter(str(int(x)) for x in data.case_labels.detach().cpu().numpy())),
        "folds": fold_reports,
        "summary": {metric: summarize(values) for metric, values in metric_values.items()},
        "config": config,
        "model_note": "DELTA embeddings are frozen; PairMLP/Aggregator/ScoreMLP are trained.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    lines = [
        "# CFD-Net v5.2 Neural-Lite K-fold Results",
        "",
        "Stage-1 neural model with frozen DELTA factor embeddings, PairMLP relation supervision, learned coverage aggregation, and query-level ranking loss.",
        "",
        f"- device: {device}",
        f"- pairs: {data.num_pairs}",
        f"- cases: {data.num_cases}",
        f"- qids: {len(all_qids)}",
        "",
        "| metric | mean | std |",
        "|---|---:|---:|",
    ]
    for metric, vals in summary["summary"].items():
        lines.append(f"| {metric} | {vals['mean']:.4f} | {vals['std']:.4f} |")
    lines.extend(["", "## Fold best epochs", ""])
    for fr in fold_reports:
        lines.append(
            f"- fold {fr['fold']}: epoch {fr['best']['epoch']}, "
            f"NDCG@10={fr['best']['dev_metrics']['ndcg@10']:.4f}, "
            f"MAP={fr['best']['dev_metrics']['map']:.4f}"
        )
    args.report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary["summary"], ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
