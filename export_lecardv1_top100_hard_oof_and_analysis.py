#!/usr/bin/env python3
"""Export LeCaRD v1 top100-hard OOF scores and analysis reports.

This script is intentionally post-hoc: it does not train or change any model.
It loads the frozen Protocol-B tensor, trained CFD-Net checkpoints, and CPU
light features, then writes reproducible score/metric/significance artifacts.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np
import torch


ROOT = Path("/root/workspace/pythonProject/experiments_new_cfd_net_v5_fielddistill_20260806")
sys.path.insert(0, str(ROOT / "scripts"))

from train_cfdnet_v52_neural_lite import (  # noqa: E402
    CFDNetV52NeuralLite,
    NeuralLiteData,
    split_qids,
)
from train_cfdnet_v52_residual_full import (  # noqa: E402
    CFDNetV52ResidualFull,
    ResidualNeuralData,
)


METRICS = ["P@5", "P@10", "MAP", "MRR", "NDCG@10", "NDCG@20", "NDCG@30"]


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def ndcg_at_k(labels: list[float], scores: list[float], k: int) -> float:
    order = sorted(range(len(labels)), key=lambda i: (-scores[i], i))[:k]
    dcg = sum((2**labels[i] - 1.0) / math.log2(rank + 2) for rank, i in enumerate(order))
    ideal = sorted(labels, reverse=True)[:k]
    idcg = sum((2**label - 1.0) / math.log2(rank + 2) for rank, label in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def precision_at_k(labels: list[float], scores: list[float], k: int, threshold: float = 2.0) -> float:
    order = sorted(range(len(labels)), key=lambda i: (-scores[i], i))[:k]
    if not order:
        return 0.0
    return sum(1.0 for i in order if labels[i] >= threshold) / float(k)


def average_precision(labels: list[float], scores: list[float], threshold: float = 2.0) -> float:
    positives = sum(1 for x in labels if x >= threshold)
    if positives <= 0:
        return 0.0
    order = sorted(range(len(labels)), key=lambda i: (-scores[i], i))
    hit = 0
    vals: list[float] = []
    for rank, i in enumerate(order, 1):
        if labels[i] >= threshold:
            hit += 1
            vals.append(hit / rank)
    return sum(vals) / positives


def mrr(labels: list[float], scores: list[float], threshold: float = 2.0) -> float:
    order = sorted(range(len(labels)), key=lambda i: (-scores[i], i))
    for rank, i in enumerate(order, 1):
        if labels[i] >= threshold:
            return 1.0 / rank
    return 0.0


def group_indices(qids: list[str], indices: list[int] | None = None) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = defaultdict(list)
    if indices is None:
        indices = list(range(len(qids)))
    for i in indices:
        groups[str(qids[i])].append(i)
    return groups


def per_query_metrics(qids: list[str], labels: list[float], scores: list[float]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for qid, idxs in group_indices(qids).items():
        y = [float(labels[i]) for i in idxs]
        s = [float(scores[i]) for i in idxs]
        out[qid] = {
            "P@5": precision_at_k(y, s, 5),
            "P@10": precision_at_k(y, s, 10),
            "MAP": average_precision(y, s),
            "MRR": mrr(y, s),
            "NDCG@10": ndcg_at_k(y, s, 10),
            "NDCG@20": ndcg_at_k(y, s, 20),
            "NDCG@30": ndcg_at_k(y, s, 30),
        }
    return out


def aggregate_query_metrics(pq: dict[str, dict[str, float]]) -> dict[str, float]:
    return {m: mean([row[m] for row in pq.values()]) if pq else 0.0 for m in METRICS}


def paired_randomization(
    a: dict[str, dict[str, float]],
    b: dict[str, dict[str, float]],
    metric: str,
    rounds: int = 10000,
    seed: int = 42,
) -> dict[str, float]:
    qids = sorted(set(a) & set(b))
    diffs = [b[q][metric] - a[q][metric] for q in qids]
    observed = mean(diffs) if diffs else 0.0
    rng = random.Random(seed)
    extreme = 0
    for _ in range(rounds):
        val = mean([d if rng.random() < 0.5 else -d for d in diffs]) if diffs else 0.0
        if abs(val) >= abs(observed) - 1e-15:
            extreme += 1
    p = (extreme + 1) / (rounds + 1)
    wins = sum(1 for d in diffs if d > 1e-12)
    losses = sum(1 for d in diffs if d < -1e-12)
    ties = len(diffs) - wins - losses
    return {
        "metric": metric,
        "qids": len(qids),
        "mean_delta_b_minus_a": observed,
        "p_two_sided_randomization": p,
        "wins_b": wins,
        "losses_b": losses,
        "ties": ties,
    }


def load_light_features(path: Path) -> tuple[list[dict[str, Any]], dict[tuple[str, str], dict[str, float]]]:
    rows = read_jsonl(path)
    fmap: dict[tuple[str, str], dict[str, float]] = {}
    for row in rows:
        fmap[(str(row["qid"]), str(row["candidate_id"]))] = {k: float(v) for k, v in (row.get("features") or {}).items()}
    return rows, fmap


def normalize_query_local(qids: list[str], vals: np.ndarray) -> np.ndarray:
    out = vals.astype("float64").copy()
    for idxs in group_indices(qids).values():
        arr = vals[idxs].astype("float64")
        lo, hi = float(np.min(arr)), float(np.max(arr))
        if hi > lo:
            out[idxs] = (arr - lo) / (hi - lo)
        else:
            out[idxs] = 0.0
    return out


def compute_delta_factor_maxsim(data: NeuralLiteData) -> np.ndarray:
    with torch.no_grad():
        q = torch.nn.functional.normalize(data.q_emb, dim=-1)
        c = torch.nn.functional.normalize(data.c_emb, dim=-1)
        cos = (q * c).sum(dim=-1).detach().cpu().numpy()
    case_id = data.case_id.detach().cpu().numpy().astype(int)
    qfi = data.q_factor_index.detach().cpu().numpy().astype(int)
    qimp = data.q_importance.detach().cpu().numpy().astype(float)
    seen = data.case_q_seen.detach().cpu().numpy().astype(bool)
    case_imp = data.case_q_importance.detach().cpu().numpy().astype(float)
    mat = np.zeros((data.num_cases, data.max_qf), dtype=np.float64)
    for i, score in enumerate(cos):
        ci = case_id[i]
        qi = qfi[i]
        if score > mat[ci, qi]:
            mat[ci, qi] = float(score)
    out = np.zeros(data.num_cases, dtype=np.float64)
    for ci in range(data.num_cases):
        weights = np.where(seen[ci], np.maximum(case_imp[ci], 1.0), 0.0)
        denom = float(weights.sum())
        out[ci] = float((mat[ci] * weights).sum() / denom) if denom > 0 else 0.0
    return out


def export_neural_scores(
    data: NeuralLiteData,
    method_specs: dict[str, dict[str, Any]],
    folds: list[list[str]],
    device: torch.device,
) -> dict[str, np.ndarray]:
    scores_by_method: dict[str, np.ndarray] = {}
    all_qids = data.case_qids
    for method, spec in method_specs.items():
        out = np.full(data.num_cases, np.nan, dtype=np.float64)
        run = read_json(ROOT / spec["run"])
        hidden_dim = int(run["config"].get("hidden_dim", spec.get("hidden_dim", 192)))
        for fold, dev_qids in enumerate(folds):
            dev_set = set(dev_qids)
            dev_indices = [i for i, qid in enumerate(all_qids) if qid in dev_set]
            if spec["kind"] == "neural":
                model = CFDNetV52NeuralLite(
                    input_dim=data.input_dim,
                    hidden_dim=hidden_dim,
                    num_types=8,
                    num_fields=10,
                    num_polarities=4,
                    max_qf=data.max_qf,
                ).to(device)
            else:
                # Reuse one ResidualNeuralData object per call through spec.
                rdata = spec["data"]
                model = CFDNetV52ResidualFull(
                    input_dim=rdata.input_dim,
                    hidden_dim=hidden_dim,
                    num_types=8,
                    num_fields=10,
                    num_polarities=4,
                    max_qf=rdata.max_qf,
                    dropout=float(run["config"].get("dropout", 0.12)),
                ).to(device)
            ckpt = ROOT / spec["checkpoint"].format(fold=fold)
            state = torch.load(ckpt, map_location=device)
            model.load_state_dict(state)
            model.eval()
            with torch.no_grad():
                use_data = spec.get("data", data)
                pred, _ = model(use_data)
            arr = pred.detach().cpu().numpy().astype(np.float64)
            out[dev_indices] = arr[dev_indices]
        if np.isnan(out).any():
            raise RuntimeError(f"Missing OOF scores for {method}: {int(np.isnan(out).sum())}")
        scores_by_method[method] = out
    return scores_by_method


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--rounds", type=int, default=10000)
    args = ap.parse_args()

    reports = ROOT / "reports"
    reports.mkdir(parents=True, exist_ok=True)

    tensor = ROOT / "features/lecardv1_v52_top100_hard_cfdnet_v52_neural_lite_tensors_delta.npz"
    light_path = ROOT / "features/lecardv1_v52_top100_hard_cfdnet_light_features_protocolB.jsonl"
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    data = NeuralLiteData(tensor, device)
    rdata = ResidualNeuralData(
        tensor,
        device,
        light_path,
        "relation_rule_score",
    )
    folds = split_qids(sorted(set(data.case_qids)), 5, 42)
    labels = [float(x) for x in data.case_labels.detach().cpu().numpy().tolist()]
    qids = data.case_qids
    cids = data.case_candidate_ids
    light_rows, fmap = load_light_features(light_path)

    method_specs = {
        "CFD-Net no relation labels": {
            "kind": "neural",
            "run": "runs/lecardv1_v52_top100_hard_cfdnet_no_relation.json",
            "checkpoint": "checkpoints/lecardv1_v52_top100_hard/no_relation/cfdnet_v52_neural_lite_fold{fold}.pt",
        },
        "CFD-Net full relation": {
            "kind": "neural",
            "run": "runs/lecardv1_v52_top100_hard_cfdnet_full_relation.json",
            "checkpoint": "checkpoints/lecardv1_v52_top100_hard/full_relation/cfdnet_v52_neural_lite_fold{fold}.pt",
        },
        "CFD-Net support/partial only": {
            "kind": "neural",
            "run": "runs/lecardv1_v52_top100_hard_cfdnet_support_partial_only.json",
            "checkpoint": "checkpoints/lecardv1_v52_top100_hard/support_partial_only/cfdnet_v52_neural_lite_support_partial_only_fold{fold}.pt",
        },
        "CFD-Net Residual-Full": {
            "kind": "residual",
            "data": rdata,
            "run": "runs/lecardv1_v52_top100_hard_cfdnet_residual_full.json",
            "checkpoint": "checkpoints/lecardv1_v52_top100_hard/residual_full/cfdnet_v52_residual_full_fold{fold}.pt",
        },
        "CFD-Net full-minus-conflict": {
            "kind": "neural",
            "run": "runs/lecardv1_v52_top100_hard_cfdnet_full_minus_conflict.json",
            "checkpoint": "checkpoints/lecardv1_v52_top100_hard/full_minus_conflict/cfdnet_v52_neural_lite_minus_conflict_fold{fold}.pt",
        },
        "CFD-Net full-minus-unrelated": {
            "kind": "neural",
            "run": "runs/lecardv1_v52_top100_hard_cfdnet_full_minus_unrelated.json",
            "checkpoint": "checkpoints/lecardv1_v52_top100_hard/full_minus_unrelated/cfdnet_v52_neural_lite_minus_unrelated_fold{fold}.pt",
        },
    }
    scores = export_neural_scores(data, method_specs, folds, device)
    scores["LLM factor MaxSim (DELTA)"] = compute_delta_factor_maxsim(data)
    for feature_name, method_name in [
        ("relation_rule_score", "Relation rule score"),
        ("necessity_weighted_coverage", "Coverage score"),
        ("support_or_partial_rate", "Support/partial rate"),
        ("unrelated_rate", "Unrelated rate"),
    ]:
        scores[method_name] = np.asarray(
            [fmap.get((str(q), str(c)), {}).get(feature_name, 0.0) for q, c in zip(qids, cids, strict=True)],
            dtype=np.float64,
        )
    scores["Official pool order"] = -np.asarray([i % 100 for i in range(len(qids))], dtype=np.float64)

    # Static fusion used only for a compact v1 system sanity check.
    bm25 = normalize_query_local(qids, scores["Official pool order"])
    for base in ["LLM factor MaxSim (DELTA)", "Relation rule score", "Coverage score", "CFD-Net full relation", "CFD-Net Residual-Full"]:
        norm = normalize_query_local(qids, scores[base])
        for alpha in [0.4, 0.5, 0.6]:
            scores[f"Static fusion BM25+{base} alpha={alpha:.1f}"] = alpha * bm25 + (1.0 - alpha) * norm

    metric_rows: list[dict[str, Any]] = []
    per_query_by_method: dict[str, dict[str, dict[str, float]]] = {}
    for method, vals in scores.items():
        pq = per_query_metrics(qids, labels, vals.tolist())
        per_query_by_method[method] = pq
        agg = aggregate_query_metrics(pq)
        metric_rows.append({"method": method, **agg})
    metric_rows.sort(key=lambda r: (-float(r["NDCG@10"]), -float(r["MAP"]), str(r["method"])))

    metrics_json = reports / "lecardv1_v52_top100_hard_cfdnet_oof_metrics.json"
    metrics_tsv = reports / "lecardv1_v52_top100_hard_cfdnet_oof_metrics.tsv"
    oof_jsonl = reports / "lecardv1_v52_top100_hard_cfdnet_oof_scores.jsonl"
    per_query_json = reports / "lecardv1_v52_top100_hard_cfdnet_per_query_metrics.json"
    sig_json = reports / "lecardv1_v52_top100_hard_cfdnet_significance.json"
    conflict_json = reports / "lecardv1_v52_top100_hard_cfdnet_conflict_subset.json"
    md_path = reports / "lecardv1_v52_top100_hard_cfdnet_analysis_report.md"

    metrics_json.write_text(
        json.dumps(
            {
                "dataset": "LeCaRD v1",
                "protocol": "top100-hard",
                "rows": len(qids),
                "qids": len(set(qids)),
                "device": str(device),
                "metrics": metric_rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    with metrics_tsv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["method", *METRICS], delimiter="\t")
        writer.writeheader()
        writer.writerows(metric_rows)

    with oof_jsonl.open("w", encoding="utf-8") as f:
        for i, (qid, cid, label) in enumerate(zip(qids, cids, labels, strict=True)):
            row = {
                "qid": qid,
                "candidate_id": cid,
                "label": label,
                "scores": {method: float(vals[i]) for method, vals in scores.items()},
            }
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    per_query_json.write_text(json.dumps(per_query_by_method, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")

    comparisons = [
        ("LLM factor MaxSim (DELTA)", "CFD-Net full relation"),
        ("CFD-Net no relation labels", "CFD-Net full relation"),
        ("CFD-Net support/partial only", "CFD-Net full relation"),
        ("CFD-Net full-minus-conflict", "CFD-Net full relation"),
        ("CFD-Net full-minus-unrelated", "CFD-Net full relation"),
        ("CFD-Net full relation", "CFD-Net Residual-Full"),
    ]
    sig_rows: list[dict[str, Any]] = []
    for a, b in comparisons:
        for metric in ["NDCG@10", "MAP", "MRR"]:
            sig_rows.append({"a": a, "b": b, **paired_randomization(per_query_by_method[a], per_query_by_method[b], metric, args.rounds)})
    sig_json.write_text(json.dumps(sig_rows, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")

    maxsim = normalize_query_local(qids, scores["LLM factor MaxSim (DELTA)"])
    full = normalize_query_local(qids, scores["CFD-Net full relation"])
    residual = normalize_query_local(qids, scores["CFD-Net Residual-Full"])
    threshold = float(np.quantile(maxsim, 0.80))
    hard_indices = [i for i, y in enumerate(labels) if maxsim[i] >= threshold and y <= 1.0]
    hard_by_q = group_indices(qids, hard_indices)
    conflict_summary = {
        "definition": "MaxSim top 20% and official hard label <= 1",
        "threshold_maxsim_query_global": threshold,
        "candidate_count": len(hard_indices),
        "qid_count": len(hard_by_q),
        "mean_normalized_scores": {
            "LLM factor MaxSim (DELTA)": float(np.mean(maxsim[hard_indices])) if hard_indices else 0.0,
            "CFD-Net full relation": float(np.mean(full[hard_indices])) if hard_indices else 0.0,
            "CFD-Net Residual-Full": float(np.mean(residual[hard_indices])) if hard_indices else 0.0,
        },
        "false_high_rate_score_ge_0.70": {
            "LLM factor MaxSim (DELTA)": float(np.mean(maxsim[hard_indices] >= 0.70)) if hard_indices else 0.0,
            "CFD-Net full relation": float(np.mean(full[hard_indices] >= 0.70)) if hard_indices else 0.0,
            "CFD-Net Residual-Full": float(np.mean(residual[hard_indices] >= 0.70)) if hard_indices else 0.0,
        },
        "examples": [
            {
                "qid": qids[i],
                "candidate_id": cids[i],
                "label": labels[i],
                "maxsim_norm": float(maxsim[i]),
                "full_relation_norm": float(full[i]),
                "residual_full_norm": float(residual[i]),
                "relation_features": fmap.get((str(qids[i]), str(cids[i])), {}),
            }
            for i in sorted(hard_indices, key=lambda j: (full[j] - maxsim[j], labels[j]))[:30]
        ],
    }
    conflict_json.write_text(json.dumps(conflict_summary, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")

    lines = [
        "# LeCaRD v1 top100-hard CFD-Net v5.2 analysis",
        "",
        f"- rows: {len(qids)}",
        f"- qids: {len(set(qids))}",
        f"- device for OOF export: {device}",
        f"- OOF scores: `{oof_jsonl}`",
        f"- per-query metrics: `{per_query_json}`",
        "",
        "## Metrics sorted by NDCG@10",
        "",
        "| Method | P@5 | P@10 | MAP | MRR | NDCG@10 | NDCG@20 | NDCG@30 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in metric_rows:
        lines.append(
            "| {method} | {P@5:.4f} | {P@10:.4f} | {MAP:.4f} | {MRR:.4f} | {NDCG@10:.4f} | {NDCG@20:.4f} | {NDCG@30:.4f} |".format(**row)
        )
    lines.extend(["", "## Key paired randomization tests", ""])
    for row in sig_rows:
        if row["metric"] == "NDCG@10":
            lines.append(
                f"- {row['b']} vs {row['a']}: Δ{row['metric']}={row['mean_delta_b_minus_a']:.6f}, "
                f"p={row['p_two_sided_randomization']:.6f}, win/tie/loss={row['wins_b']}/{row['ties']}/{row['losses_b']}"
            )
    lines.extend(
        [
            "",
            "## High-similarity low-relevance subset",
            "",
            f"- definition: {conflict_summary['definition']}",
            f"- candidates: {conflict_summary['candidate_count']}",
            f"- qids: {conflict_summary['qid_count']}",
            f"- mean normalized scores: {json.dumps(conflict_summary['mean_normalized_scores'], ensure_ascii=False)}",
            f"- false-high rate >=0.70: {json.dumps(conflict_summary['false_high_rate_score_ge_0.70'], ensure_ascii=False)}",
        ]
    )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps({"ok": True, "metrics": str(metrics_json), "oof": str(oof_jsonl), "significance": str(sig_json), "conflict": str(conflict_json), "report": str(md_path)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
