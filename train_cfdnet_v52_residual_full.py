#!/usr/bin/env python3
"""Train CFD-Net v5.2 Residual-Full.

Full model definition:
  frozen/precomputed DELTA factor embeddings
  + legal-structure factor encoding
  + FactorPair interaction matrix
  + relation / field / polarity / necessity auxiliary supervision
  + learned coverage/conflict/field gates
  + query-factor attention and critical missingness aggregation
  + residual correction over a strong evidence base score
  + case-level ranking loss

This script intentionally does not modify factor-pair selection or labels. It
uses the same no-leak Protocol-B tensors as the Neural-Lite stage.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from train_cfdnet_v52_neural_lite import (
    NeuralLiteData,
    evaluate,
    ranking_loss,
    split_qids,
    summarize,
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            text = line.strip()
            if not text:
                continue
            try:
                rows.append(json.loads(text))
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"Bad JSON at {path}:{line_no}: {exc}") from exc
    return rows


class ResidualNeuralData(NeuralLiteData):
    """Neural tensor data plus a query-normalized strong base score.

    The base score is deliberately treated as a case-level prior/evidence score,
    not as a factor-pair input feature. Official relevance labels are still used
    only as supervision targets.
    """

    def __init__(self, path: Path, device: torch.device, base_features: Path, base_feature_name: str):
        super().__init__(path, device)
        feature_map: dict[tuple[str, str], float] = {}
        for row in read_jsonl(base_features):
            feats = row.get("features") or {}
            key = (str(row.get("qid")), str(row.get("candidate_id")))
            feature_map[key] = float(feats.get(base_feature_name, 0.0))
        raw = np.asarray(
            [feature_map.get((str(q), str(c)), 0.0) for q, c in zip(self.case_qids, self.case_candidate_ids, strict=True)],
            dtype=np.float32,
        )
        norm = raw.copy()
        q_to_indices: dict[str, list[int]] = defaultdict(list)
        for i, qid in enumerate(self.case_qids):
            q_to_indices[str(qid)].append(i)
        for idxs in q_to_indices.values():
            vals = raw[idxs]
            lo = float(vals.min())
            hi = float(vals.max())
            if hi <= lo:
                norm[idxs] = 0.0
            else:
                norm[idxs] = (vals - lo) / (hi - lo)
        self.case_base_raw = torch.from_numpy(raw).to(device)
        self.case_base_score = torch.from_numpy(norm).to(device)
        self.base_feature_name = base_feature_name
        self.base_features = str(base_features)


def _case_scatter_mean(values: torch.Tensor, case_id: torch.Tensor, num_cases: int, weights: torch.Tensor | None = None) -> torch.Tensor:
    if values.dim() == 1:
        values2 = values[:, None]
        squeeze = True
    else:
        values2 = values
        squeeze = False
    if weights is None:
        weights2 = torch.ones((values2.shape[0], 1), device=values2.device, dtype=values2.dtype)
    else:
        weights2 = weights[:, None].to(values2.dtype)
    total = torch.zeros((num_cases, values2.shape[1]), device=values2.device, dtype=values2.dtype)
    denom = torch.zeros((num_cases, 1), device=values2.device, dtype=values2.dtype)
    total.scatter_add_(0, case_id[:, None].expand(-1, values2.shape[1]), values2 * weights2)
    denom.scatter_add_(0, case_id[:, None], weights2)
    out = total / torch.clamp(denom, min=1e-6)
    return out.squeeze(-1) if squeeze else out


def _flat_scatter_amax(values: torch.Tensor, flat_index: torch.Tensor, flat_size: int, num_cases: int, max_qf: int) -> torch.Tensor:
    target = torch.zeros(flat_size, device=values.device, dtype=values.dtype)
    target.scatter_reduce_(0, flat_index, values, reduce="amax", include_self=True)
    return target.view(num_cases, max_qf)


def _flat_scatter_mean_hidden(
    hidden: torch.Tensor,
    weights: torch.Tensor,
    flat_index: torch.Tensor,
    flat_size: int,
    num_cases: int,
    max_qf: int,
) -> torch.Tensor:
    hdim = hidden.shape[-1]
    total = torch.zeros((flat_size, hdim), device=hidden.device, dtype=hidden.dtype)
    denom = torch.zeros((flat_size, 1), device=hidden.device, dtype=hidden.dtype)
    w = weights[:, None].to(hidden.dtype)
    total.scatter_add_(0, flat_index[:, None].expand(-1, hdim), hidden * w)
    denom.scatter_add_(0, flat_index[:, None], w)
    return (total / torch.clamp(denom, min=1e-6)).view(num_cases, max_qf, hdim)


class CFDNetV52ResidualFull(nn.Module):
    """Residual-Full architecture over sparse factor-pair interaction rows.

    A strong structured evidence score remains the backbone. The neural modules
    learn a bounded legal correction from conflicts, fields, polarity and
    critical missingness.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_types: int,
        num_fields: int,
        num_polarities: int,
        max_qf: int,
        dropout: float = 0.12,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.max_qf = max_qf

        emb_dim = 24
        self.type_emb = nn.Embedding(num_types, emb_dim)
        self.field_emb = nn.Embedding(num_fields, emb_dim)
        self.importance_mlp = nn.Sequential(nn.Linear(1, emb_dim), nn.GELU(), nn.Linear(emb_dim, emb_dim))

        self.q_proj = nn.Sequential(nn.Linear(input_dim + emb_dim * 3, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.c_proj = nn.Sequential(nn.Linear(input_dim + emb_dim * 2, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())

        pair_in = hidden_dim * 4 + 1 + emb_dim * 4 + 5
        self.pair_mlp = nn.Sequential(
            nn.Linear(pair_in, hidden_dim * 3),
            nn.LayerNorm(hidden_dim * 3),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 3, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
        )

        self.rel_head = nn.Linear(hidden_dim, 4)
        self.field_head = nn.Linear(hidden_dim, 4)
        self.q_pol_head = nn.Linear(hidden_dim, num_polarities)
        self.c_pol_head = nn.Linear(hidden_dim, num_polarities)
        self.necessity_head = nn.Linear(hidden_dim, 3)

        self.coverage_gate = nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(), nn.Linear(hidden_dim // 2, 1))
        self.conflict_gate = nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(), nn.Linear(hidden_dim // 2, 1))
        self.field_valid_gate = nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(), nn.Linear(hidden_dim // 2, 1))

        # Per query-factor attention learns necessity in context, rather than
        # relying only on static LLM importance.
        self.qfactor_attn = nn.Sequential(
            nn.Linear(11, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

        stats_dim = 28
        self.residual_scale_logit = nn.Parameter(torch.tensor(-3.0))
        self.score_mlp = nn.Sequential(
            nn.Linear(stats_dim + hidden_dim * 2 + 1, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def pair_forward(self, data: ResidualNeuralData) -> dict[str, torch.Tensor]:
        q_imp = torch.clamp(data.q_importance[:, None] / 3.0, 0.0, 1.0)
        q_struct = torch.cat([self.type_emb(data.q_type), self.field_emb(data.q_field), self.importance_mlp(q_imp)], dim=-1)
        c_struct = torch.cat([self.type_emb(data.c_type), self.field_emb(data.c_field)], dim=-1)
        q = F.normalize(self.q_proj(torch.cat([data.q_emb, q_struct], dim=-1)), dim=-1)
        c = F.normalize(self.c_proj(torch.cat([data.c_emb, c_struct], dim=-1)), dim=-1)
        cosine = (q * c).sum(dim=-1, keepdim=True)
        type_same = (data.q_type == data.c_type).float()[:, None]
        field_same = (data.q_field == data.c_field).float()[:, None]
        type_gap = torch.abs(data.q_type.float() - data.c_type.float())[:, None] / 8.0
        field_gap = torch.abs(data.q_field.float() - data.c_field.float())[:, None] / 10.0

        pair_x = torch.cat(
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
                type_same,
                field_same,
                type_gap,
                field_gap,
            ],
            dim=-1,
        )
        h = self.pair_mlp(pair_x)
        return {
            "pair_hidden": h,
            "rel_logits": self.rel_head(h),
            "field_logits": self.field_head(h),
            "q_pol_logits": self.q_pol_head(h),
            "c_pol_logits": self.c_pol_head(h),
            "necessity_logits": self.necessity_head(h),
            "coverage_gate_logit": self.coverage_gate(h).squeeze(-1),
            "conflict_gate_logit": self.conflict_gate(h).squeeze(-1),
            "field_valid_gate_logit": self.field_valid_gate(h).squeeze(-1),
            "raw_cosine": cosine.squeeze(-1),
        }

    def aggregate_scores(self, data: ResidualNeuralData, out: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        h = out["pair_hidden"]
        rel_prob = F.softmax(out["rel_logits"], dim=-1)
        field_prob = F.softmax(out["field_logits"], dim=-1)
        c_pol_prob = F.softmax(out["c_pol_logits"], dim=-1)
        nec_prob = F.softmax(out["necessity_logits"], dim=-1)

        support = rel_prob[:, 0]
        partial = rel_prob[:, 1]
        conflict = rel_prob[:, 2]
        unrelated = rel_prob[:, 3]
        field_mismatch = field_prob[:, 2]
        c_negative = c_pol_prob[:, 1]
        nec_score_pair = nec_prob[:, 1] * 0.5 + nec_prob[:, 2]

        learned_cov = torch.sigmoid(out["coverage_gate_logit"])
        learned_conflict = torch.sigmoid(out["conflict_gate_logit"])
        field_valid = torch.sigmoid(out["field_valid_gate_logit"])

        semantic_match = support + 0.5 * partial
        conflict_severity_pair = torch.maximum(conflict, learned_conflict)
        legal_validity = field_valid * (1.0 - field_mismatch) * (1.0 - c_negative) * (1.0 - conflict_severity_pair)
        coverage_pair = torch.clamp(learned_cov * semantic_match * legal_validity, 0.0, 1.0)
        support_pair = torch.clamp(support * field_valid * (1.0 - field_mismatch), 0.0, 1.0)
        conflict_pair = torch.clamp(conflict_severity_pair + 0.5 * c_negative + 0.5 * field_mismatch, 0.0, 1.0)

        flat_size = data.num_cases * data.max_qf
        flat_index = data.case_id * data.max_qf + data.q_factor_index

        cov_q = _flat_scatter_amax(coverage_pair, flat_index, flat_size, data.num_cases, data.max_qf)
        support_q = _flat_scatter_amax(support_pair, flat_index, flat_size, data.num_cases, data.max_qf)
        conflict_q = _flat_scatter_amax(conflict_pair, flat_index, flat_size, data.num_cases, data.max_qf)
        field_q = _flat_scatter_amax(field_mismatch, flat_index, flat_size, data.num_cases, data.max_qf)
        neg_q = _flat_scatter_amax(c_negative, flat_index, flat_size, data.num_cases, data.max_qf)
        nec_q = _flat_scatter_amax(nec_score_pair, flat_index, flat_size, data.num_cases, data.max_qf)
        learned_cov_q = _flat_scatter_amax(learned_cov, flat_index, flat_size, data.num_cases, data.max_qf)

        seen = data.case_q_seen.float()
        imp = torch.where(data.case_q_seen, torch.clamp(data.case_q_importance, min=1.0), torch.zeros_like(data.case_q_importance))
        imp_norm = torch.clamp(imp / 3.0, 0.0, 1.0)
        missing_q = (1.0 - cov_q) * seen
        critical_mask = (data.case_q_importance >= 3).float() * seen

        qf_features = torch.stack(
            [
                cov_q,
                support_q,
                conflict_q,
                field_q,
                neg_q,
                nec_q,
                missing_q,
                imp_norm,
                learned_cov_q,
                critical_mask,
                seen,
            ],
            dim=-1,
        )
        att_logits = self.qfactor_attn(qf_features).squeeze(-1)
        att_logits = att_logits + torch.log(torch.clamp(imp_norm + 0.05, min=1e-4))
        att_logits = att_logits.masked_fill(~data.case_q_seen, -1e4)
        q_att = F.softmax(att_logits, dim=-1) * seen
        q_att = q_att / torch.clamp(q_att.sum(dim=-1, keepdim=True), min=1e-6)

        weighted_coverage = (q_att * cov_q).sum(dim=-1)
        weighted_support = (q_att * support_q).sum(dim=-1)
        weighted_conflict = (q_att * conflict_q).sum(dim=-1)
        weighted_field = (q_att * field_q).sum(dim=-1)
        weighted_neg = (q_att * neg_q).sum(dim=-1)
        weighted_missing = (q_att * missing_q).sum(dim=-1)
        weighted_necessity = (q_att * nec_q).sum(dim=-1)
        critical_denom = torch.clamp(critical_mask.sum(dim=-1), min=1e-6)
        critical_missing = (critical_mask * missing_q).sum(dim=-1) / critical_denom
        critical_conflict = (critical_mask * conflict_q).sum(dim=-1) / critical_denom
        critical_coverage = (critical_mask * cov_q).sum(dim=-1) / critical_denom

        pair_cnt = torch.zeros(data.num_cases, device=h.device)
        pair_cnt.scatter_add_(0, data.case_id, torch.ones_like(support))
        support_rate = _case_scatter_mean(support, data.case_id, data.num_cases)
        partial_rate = _case_scatter_mean(partial, data.case_id, data.num_cases)
        conflict_rate = _case_scatter_mean(conflict, data.case_id, data.num_cases)
        unrelated_rate = _case_scatter_mean(unrelated, data.case_id, data.num_cases)
        field_rate = _case_scatter_mean(field_mismatch, data.case_id, data.num_cases)
        neg_rate = _case_scatter_mean(c_negative, data.case_id, data.num_cases)
        learned_cov_rate = _case_scatter_mean(learned_cov, data.case_id, data.num_cases)
        learned_conflict_rate = _case_scatter_mean(learned_conflict, data.case_id, data.num_cases)
        semantic_rate = _case_scatter_mean(semantic_match, data.case_id, data.num_cases)
        legal_valid_rate = _case_scatter_mean(legal_validity, data.case_id, data.num_cases)

        evidence_weight = torch.clamp(coverage_pair + support + conflict_pair + 0.10, min=0.05)
        case_pair_hidden = _case_scatter_mean(h, data.case_id, data.num_cases, weights=evidence_weight)
        qf_hidden = _flat_scatter_mean_hidden(h, torch.clamp(coverage_pair + support_pair + 0.05, min=0.05), flat_index, flat_size, data.num_cases, data.max_qf)
        qfactor_context = (qf_hidden * q_att[:, :, None]).sum(dim=1)

        stats = torch.stack(
            [
                weighted_coverage,
                weighted_support,
                weighted_missing,
                weighted_conflict,
                weighted_field,
                weighted_neg,
                weighted_necessity,
                critical_missing,
                critical_conflict,
                critical_coverage,
                support_rate,
                partial_rate,
                conflict_rate,
                unrelated_rate,
                field_rate,
                neg_rate,
                learned_cov_rate,
                learned_conflict_rate,
                semantic_rate,
                legal_valid_rate,
                support_rate + 0.5 * partial_rate - conflict_rate,
                weighted_coverage - weighted_conflict,
                weighted_support - weighted_missing,
                torch.log1p(pair_cnt),
                seen.sum(dim=-1) / max(1, data.max_qf),
                q_att.max(dim=-1).values,
                (q_att * imp_norm).sum(dim=-1),
                (q_att * critical_mask).sum(dim=-1),
            ],
            dim=-1,
        )

        base_score = getattr(data, "case_base_score")
        score_input = torch.cat([stats, case_pair_hidden, qfactor_context, base_score[:, None]], dim=-1)
        raw_correction = self.score_mlp(score_input).squeeze(-1)
        residual_scale = F.softplus(self.residual_scale_logit)
        residual_correction = residual_scale * torch.tanh(raw_correction)
        scores = base_score + residual_correction
        return scores, {
            "agg": stats,
            "base_score": base_score,
            "raw_correction": raw_correction,
            "residual_correction": residual_correction,
            "residual_scale": residual_scale,
            "q_attention": q_att,
            "coverage_pair": coverage_pair,
            "conflict_pair": conflict_pair,
            "field_valid": field_valid,
            "weighted_coverage": weighted_coverage,
            "weighted_missing": weighted_missing,
            "weighted_conflict": weighted_conflict,
            "critical_missing": critical_missing,
            "critical_conflict": critical_conflict,
        }

    def forward(self, data: ResidualNeuralData) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        out = self.pair_forward(data)
        scores, agg = self.aggregate_scores(data, out)
        out.update(agg)
        return scores, out


def full_pair_supervision_loss(out: dict[str, torch.Tensor], data: ResidualNeuralData, pair_mask: torch.Tensor, args: argparse.Namespace) -> tuple[torch.Tensor, dict[str, float]]:
    if pair_mask.sum() == 0:
        zero = out["rel_logits"].sum() * 0.0
        return zero, {}
    rel_loss = F.cross_entropy(out["rel_logits"][pair_mask], data.rel_y[pair_mask])
    field_loss = F.cross_entropy(out["field_logits"][pair_mask], data.field_y[pair_mask])
    q_pol_loss = F.cross_entropy(out["q_pol_logits"][pair_mask], data.q_pol_y[pair_mask])
    c_pol_loss = F.cross_entropy(out["c_pol_logits"][pair_mask], data.c_pol_y[pair_mask])
    nec_loss = F.cross_entropy(out["necessity_logits"][pair_mask], data.necessity_y[pair_mask])

    rel = data.rel_y[pair_mask]
    field = data.field_y[pair_mask]
    cov_target = torch.where(rel == 0, torch.ones_like(rel, dtype=torch.float32), torch.where(rel == 1, torch.full_like(rel, 0.5, dtype=torch.float32), torch.zeros_like(rel, dtype=torch.float32)))
    conflict_target = (rel == 2).float()
    field_valid_target = (field != 2).float()
    coverage_gate_loss = F.binary_cross_entropy_with_logits(out["coverage_gate_logit"][pair_mask], cov_target)
    conflict_gate_loss = F.binary_cross_entropy_with_logits(out["conflict_gate_logit"][pair_mask], conflict_target)
    field_gate_loss = F.binary_cross_entropy_with_logits(out["field_valid_gate_logit"][pair_mask], field_valid_target)

    loss = (
        args.relation_weight * rel_loss
        + args.field_weight * field_loss
        + args.polarity_weight * 0.5 * (q_pol_loss + c_pol_loss)
        + args.necessity_weight * nec_loss
        + args.gate_weight * (coverage_gate_loss + conflict_gate_loss + field_gate_loss) / 3.0
    )
    return loss, {
        "rel_ce": float(rel_loss.detach().cpu()),
        "field_ce": float(field_loss.detach().cpu()),
        "q_pol_ce": float(q_pol_loss.detach().cpu()),
        "c_pol_ce": float(c_pol_loss.detach().cpu()),
        "necessity_ce": float(nec_loss.detach().cpu()),
        "coverage_gate_bce": float(coverage_gate_loss.detach().cpu()),
        "conflict_gate_bce": float(conflict_gate_loss.detach().cpu()),
        "field_gate_bce": float(field_gate_loss.detach().cpu()),
    }


def run_fold(data: ResidualNeuralData, fold: int, dev_qids: set[str], args: argparse.Namespace, device: torch.device) -> dict[str, Any]:
    train_qids = set(data.case_qids) - dev_qids
    train_case_mask, train_pair_mask = data.subset_mask(train_qids)
    dev_indices = [i for i, qid in enumerate(data.case_qids) if qid in dev_qids]
    train_indices = [i for i, qid in enumerate(data.case_qids) if qid in train_qids]
    model = CFDNetV52ResidualFull(
        input_dim=data.input_dim,
        hidden_dim=args.hidden_dim,
        num_types=8,
        num_fields=10,
        num_polarities=4,
        max_qf=data.max_qf,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    history: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    best_state: dict[str, torch.Tensor] | None = None
    no_improve_evals = 0
    stopped_early = False

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        scores, out = model(data)
        p_loss, parts = full_pair_supervision_loss(out, data, train_pair_mask, args)
        r_loss = ranking_loss(scores, data.case_labels, train_case_mask, data.case_qids)
        residual_l2 = out["residual_correction"][train_case_mask].pow(2).mean()
        loss = p_loss + args.ranking_weight * r_loss + args.residual_l2_weight * residual_l2
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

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
                "residual_l2": float(residual_l2.detach().cpu()),
                "residual_scale": float(out["residual_scale"].detach().cpu()),
                "train_ndcg@10": train_metrics["ndcg@10"],
                "dev_ndcg@10": dev_metrics["ndcg@10"],
                **parts,
            }
            history.append(rec)
            improved = best is None or dev_metrics["ndcg@10"] > best["dev_metrics"]["ndcg@10"] + args.early_stop_min_delta
            if improved:
                best = {"epoch": epoch, "train_metrics": train_metrics, "dev_metrics": dev_metrics, "loss": rec}
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve_evals = 0
            else:
                no_improve_evals += 1
            print(json.dumps({"fold": fold, **rec}, ensure_ascii=False), flush=True)
            if args.early_stop_patience and no_improve_evals >= args.early_stop_patience:
                stopped_early = True
                print(json.dumps({"fold": fold, "event": "early_stop", "epoch": epoch, "best_epoch": best["epoch"] if best else None}, ensure_ascii=False), flush=True)
                break

    if best_state is not None and args.checkpoint_dir:
        out_dir = Path(args.checkpoint_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, out_dir / f"cfdnet_v52_residual_full_fold{fold}.pt")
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
    ap.add_argument("--base-features", type=Path, default=Path("features/lecardv2_train_cfdnet_v52_protocolB_light_features.jsonl"))
    ap.add_argument("--base-feature-name", default="relation_rule_score")
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--report-md", required=True, type=Path)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--hidden-dim", type=int, default=224)
    ap.add_argument("--dropout", type=float, default=0.12)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--grad-clip", type=float, default=2.0)
    ap.add_argument("--relation-weight", type=float, default=1.0)
    ap.add_argument("--field-weight", type=float, default=0.35)
    ap.add_argument("--polarity-weight", type=float, default=0.25)
    ap.add_argument("--necessity-weight", type=float, default=0.25)
    ap.add_argument("--gate-weight", type=float, default=0.20)
    ap.add_argument("--ranking-weight", type=float, default=0.40)
    ap.add_argument("--residual-l2-weight", type=float, default=0.02)
    ap.add_argument("--early-stop-patience", type=int, default=20)
    ap.add_argument("--early-stop-min-delta", type=float, default=0.00001)
    ap.add_argument("--limit-folds", type=int, default=0)
    ap.add_argument("--checkpoint-dir", default="")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    data = ResidualNeuralData(args.tensors, device, args.base_features, args.base_feature_name)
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
        "stage": "v5.2_protocolB_residual_full_cfdnet",
        "tensors": str(args.tensors),
        "base_features": data.base_features,
        "base_feature_name": data.base_feature_name,
        "device": str(device),
        "num_pairs": data.num_pairs,
        "num_cases": data.num_cases,
        "qid_count": len(all_qids),
        "label_counts": dict(Counter(str(int(x)) for x in data.case_labels.detach().cpu().numpy())),
        "folds": fold_reports,
        "summary": {metric: summarize(values) for metric, values in metric_values.items()},
        "config": config,
        "model_note": "Residual-Full CFD-Net v5.2: strong relation-rule evidence backbone + neural legal correction from pair interaction matrix, learned gates, query-factor attention and critical missingness.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")

    lines = [
        "# CFD-Net v5.2 Residual-Full K-fold Results",
        "",
        "Residual neural model: relation-rule evidence base score plus bounded legal correction from pair interaction matrix, conflict-aware coverage, field/polarity gates, query-factor attention, and critical missingness aggregation.",
        "",
        f"- device: {device}",
        f"- pairs: {data.num_pairs}",
        f"- cases: {data.num_cases}",
        f"- qids: {len(all_qids)}",
        f"- base feature: {data.base_feature_name}",
        f"- ranking_weight: {args.ranking_weight}",
        f"- residual_l2_weight: {args.residual_l2_weight}",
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
            f"MAP={fr['best']['dev_metrics']['map']:.4f}, "
            f"MRR={fr['best']['dev_metrics']['mrr']:.4f}"
        )
    args.report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary["summary"], ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
