#!/usr/bin/env python3
"""LeCaRD v1 v5.2 difficult-subset and error analysis.

Outputs:
  - conflict/high-risk subset statistics;
  - query-level win/loss between MaxSim, CFD-Net and controller variants;
  - compact qualitative case examples grounded in factor-pair relation labels.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def key(row: dict[str, Any]) -> tuple[str, str]:
    return str(row["qid"]), str(row["candidate_id"])


def normalize_by_query(rows: list[dict[str, Any]], field: str, out_field: str) -> None:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["qid"])].append(row)
    for group in grouped.values():
        vals = [float(row.get(field, 0.0)) for row in group]
        lo, hi = min(vals), max(vals)
        for row, val in zip(group, vals, strict=True):
            row[out_field] = 0.0 if hi <= lo else (val - lo) / (hi - lo)


def dcg(labels: list[float]) -> float:
    return sum((2**label - 1) / math.log2(i + 2) for i, label in enumerate(labels))


def ndcg_at_k(labels: list[float], scores: list[float], k: int = 10) -> float:
    order = sorted(range(len(labels)), key=lambda i: (-scores[i], i))[:k]
    ideal = sorted(labels, reverse=True)[:k]
    denom = dcg(ideal)
    return dcg([labels[i] for i in order]) / denom if denom else 0.0


def average_precision(labels: list[float], scores: list[float], threshold: float = 2.0) -> float:
    if not any(x >= threshold for x in labels):
        return 0.0
    order = sorted(range(len(labels)), key=lambda i: (-scores[i], i))
    hit = 0
    vals = []
    for rank, idx in enumerate(order, 1):
        if labels[idx] >= threshold:
            hit += 1
            vals.append(hit / rank)
    return sum(vals) / sum(x >= threshold for x in labels)


def reciprocal_rank(labels: list[float], scores: list[float], threshold: float = 2.0) -> float:
    for rank, idx in enumerate(sorted(range(len(labels)), key=lambda i: (-scores[i], i)), 1):
        if labels[idx] >= threshold:
            return 1.0 / rank
    return 0.0


def query_metrics(rows: list[dict[str, Any]], score_field: str) -> dict[str, dict[str, float]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["qid"])].append(row)
    out = {}
    for qid, group in grouped.items():
        labels = [float(row["label"]) for row in group]
        scores = [float(row[score_field]) for row in group]
        out[qid] = {
            "ndcg@10": ndcg_at_k(labels, scores, 10),
            "map": average_precision(labels, scores),
            "mrr": reciprocal_rank(labels, scores),
            "candidate_count": float(len(group)),
            "positive_count": float(sum(x >= 2 for x in labels)),
        }
    return out


def summarize(values: list[float]) -> dict[str, float]:
    return {
        "mean": float(mean(values)) if values else 0.0,
        "median": float(np.median(values)) if values else 0.0,
        "min": float(min(values)) if values else 0.0,
        "max": float(max(values)) if values else 0.0,
        "count": float(len(values)),
    }


def load_feature_map(light_features: Path) -> dict[tuple[str, str], dict[str, float]]:
    fmap = {}
    for row in read_jsonl(light_features):
        fmap[(str(row["qid"]), str(row["candidate_id"]))] = {
            str(k): float(v)
            for k, v in (row.get("features") or {}).items()
            if isinstance(v, (int, float))
        }
    return fmap


def attach_features(scores: Path, light_features: Path, controller_predictions: Path) -> list[dict[str, Any]]:
    fmap = load_feature_map(light_features)
    ctrl = {(str(r["qid"]), str(r["candidate_id"])): r for r in read_jsonl(controller_predictions)}
    rows = []
    for row in read_jsonl(scores):
        out = dict(row)
        k = key(out)
        feats = fmap.get(k, {})
        out.update({f"feat_{name}": value for name, value in feats.items()})
        c = ctrl.get(k, {})
        for field in [
            "static_fusion_bm25_maxsim_alpha0p15",
            "query_level_source_selector",
            "candidate_level_control_sources",
            "controller_without_legal_context",
            "controller_without_source_specific_gate",
            "full_adaptive_evidence_control",
        ]:
            out[field] = float(c.get(field, 0.0))
        rows.append(out)
    for field in ["bm25", "llm_factor_maxsim_delta", "relation_rule_score", "cfdnet_residual_full_oof"]:
        normalize_by_query(rows, field, field + "_norm")
    return rows


def risk_score(row: dict[str, Any]) -> float:
    fields = [
        "feat_conflict_rate",
        "feat_field_mismatch_rate",
        "feat_negative_candidate_polarity_rate",
        "feat_necessity_weighted_conflict",
        "feat_necessity_weighted_missing",
        "feat_critical_missing_rate",
        "feat_critical_conflict_rate",
        "feat_risk_negation_or_denial_risk_rate",
        "feat_risk_charge_or_article_mismatch_risk_rate",
        "feat_risk_role_mismatch_risk_rate",
        "feat_risk_amount_degree_mismatch_risk_rate",
        "feat_risk_field_mismatch_risk_rate",
        "feat_risk_type_mismatch_risk_rate",
    ]
    return float(sum(float(row.get(f, 0.0)) for f in fields))


def ranks_by_query(rows: list[dict[str, Any]], score_field: str) -> dict[tuple[str, str], int]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["qid"])].append(row)
    out = {}
    for group in grouped.values():
        order = sorted(group, key=lambda r: (-float(r[score_field]), str(r["candidate_id"])))
        for i, row in enumerate(order, 1):
            out[key(row)] = i
    return out


def pair_examples(factor_labels: Path, max_per_case: int = 5) -> dict[tuple[str, str], list[dict[str, Any]]]:
    rel_order = {"conflict": 0, "support": 1, "partial": 2, "unrelated": 3}
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in read_jsonl(factor_labels):
        ann = row.get("annotation") or {}
        inp = row.get("input") or {}
        qf = inp.get("query_factor") or {}
        cf = inp.get("candidate_factor") or {}
        item = {
            "relation": ann.get("relation_primary"),
            "field_risk": ann.get("field_risk"),
            "query_polarity": ann.get("query_polarity"),
            "candidate_polarity": ann.get("candidate_polarity"),
            "necessity_for_query": ann.get("necessity_for_query"),
            "confidence": ann.get("confidence"),
            "query_factor": str(qf.get("canonical_text") or "")[:120],
            "candidate_factor": str(cf.get("canonical_text") or "")[:120],
            "reason": str(ann.get("reason") or "")[:120],
        }
        grouped[(str(row["qid"]), str(row["candidate_id"]))].append(item)
    out = {}
    for k, vals in grouped.items():
        vals.sort(
            key=lambda x: (
                rel_order.get(str(x.get("relation")), 9),
                -float(x.get("necessity_for_query") or 0),
                -float(x.get("confidence") or 0),
            )
        )
        out[k] = vals[:max_per_case]
    return out


def pick_examples(rows: list[dict[str, Any]], pairs: dict[tuple[str, str], list[dict[str, Any]]]) -> dict[str, list[dict[str, Any]]]:
    def compact(row: dict[str, Any]) -> dict[str, Any]:
        k = key(row)
        return {
            "qid": row["qid"],
            "candidate_id": row["candidate_id"],
            "label": row["label"],
            "bm25_norm": row["bm25_norm"],
            "maxsim_norm": row["llm_factor_maxsim_delta_norm"],
            "cfdnet_norm": row["cfdnet_residual_full_oof_norm"],
            "conflict_rate": row.get("feat_conflict_rate", 0.0),
            "field_mismatch_rate": row.get("feat_field_mismatch_rate", 0.0),
            "critical_missing_rate": row.get("feat_critical_missing_rate", 0.0),
            "support_rate": row.get("feat_support_rate", 0.0),
            "partial_rate": row.get("feat_partial_rate", 0.0),
            "selected_factor_pairs": pairs.get(k, [])[:5],
        }

    categories = {
        "support_coverage": sorted(
            [r for r in rows if float(r["label"]) >= 2 and float(r.get("feat_support_rate", 0)) > 0],
            key=lambda r: (-float(r.get("feat_support_rate", 0)), -float(r["llm_factor_maxsim_delta_norm"])),
        ),
        "partial_coverage": sorted(
            [r for r in rows if float(r.get("feat_partial_rate", 0)) >= 0.25],
            key=lambda r: (-float(r.get("feat_partial_rate", 0)), abs(float(r["label"]) - 1.5)),
        ),
        "conflict": sorted(
            [r for r in rows if float(r["label"]) <= 1 and float(r.get("feat_conflict_rate", 0)) > 0],
            key=lambda r: (-float(r["llm_factor_maxsim_delta_norm"]), -float(r.get("feat_conflict_rate", 0))),
        ),
        "critical_missing": sorted(
            [r for r in rows if float(r.get("feat_critical_missing_rate", 0)) > 0],
            key=lambda r: (-float(r.get("feat_critical_missing_rate", 0)), -float(r.get("feat_necessity_weighted_missing", 0))),
        ),
        "field_mismatch": sorted(
            [r for r in rows if float(r.get("feat_field_mismatch_rate", 0)) > 0],
            key=lambda r: (-float(r.get("feat_field_mismatch_rate", 0)), -float(r["llm_factor_maxsim_delta_norm"])),
        ),
        "bm25_low_structured_high": sorted(
            [r for r in rows if float(r["label"]) >= 2 and float(r["bm25_norm"]) <= 0.3 and float(r["llm_factor_maxsim_delta_norm"]) >= 0.7],
            key=lambda r: (float(r["bm25_norm"]), -float(r["llm_factor_maxsim_delta_norm"])),
        ),
    }
    return {name: [compact(r) for r in vals[:3]] for name, vals in categories.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True, type=Path)
    ap.add_argument("--light-features", required=True, type=Path)
    ap.add_argument("--controller-predictions", required=True, type=Path)
    ap.add_argument("--factor-labels", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--report-md", required=True, type=Path)
    ap.add_argument("--examples-jsonl", required=True, type=Path)
    args = ap.parse_args()

    rows = attach_features(args.scores, args.light_features, args.controller_predictions)
    for row in rows:
        row["risk_score"] = risk_score(row)

    hard = [
        row
        for row in rows
        if float(row["label"]) <= 1
        and float(row["llm_factor_maxsim_delta_norm"]) >= 0.70
        and float(row["risk_score"]) > 0
    ]
    maxsim_rank = ranks_by_query(rows, "llm_factor_maxsim_delta_norm")
    cfdnet_rank = ranks_by_query(rows, "cfdnet_residual_full_oof_norm")
    for row in hard:
        k = key(row)
        row["maxsim_rank"] = maxsim_rank[k]
        row["cfdnet_rank"] = cfdnet_rank[k]
        row["rank_down_by_cfdnet"] = cfdnet_rank[k] - maxsim_rank[k]
        row["score_reduction_cfdnet_minus_maxsim"] = float(row["cfdnet_residual_full_oof_norm"]) - float(row["llm_factor_maxsim_delta_norm"])

    hard_summary = {
        "definition": "label<=1, query-normalized LLM factor MaxSim>=0.70, and at least one conflict/missingness/field/risk feature is active",
        "count": len(hard),
        "unique_qids": len({r["qid"] for r in hard}),
        "avg_maxsim_norm": mean([r["llm_factor_maxsim_delta_norm"] for r in hard]) if hard else 0.0,
        "avg_cfdnet_norm": mean([r["cfdnet_residual_full_oof_norm"] for r in hard]) if hard else 0.0,
        "avg_score_reduction_cfdnet_minus_maxsim": mean([r["score_reduction_cfdnet_minus_maxsim"] for r in hard]) if hard else 0.0,
        "avg_rank_down_by_cfdnet": mean([r["rank_down_by_cfdnet"] for r in hard]) if hard else 0.0,
        "cfdnet_scores_lower_than_maxsim_count": sum(r["score_reduction_cfdnet_minus_maxsim"] < 0 for r in hard),
    }

    maxsim_q = query_metrics(rows, "llm_factor_maxsim_delta_norm")
    cfdnet_q = query_metrics(rows, "cfdnet_residual_full_oof_norm")
    static_q = query_metrics(rows, "static_fusion_bm25_maxsim_alpha0p15")
    full_q = query_metrics(rows, "full_adaptive_evidence_control")

    def deltas(a: dict[str, dict[str, float]], b: dict[str, dict[str, float]], metric: str = "ndcg@10") -> list[dict[str, Any]]:
        out = []
        for qid in sorted(a):
            out.append({"qid": qid, "delta": b[qid][metric] - a[qid][metric], "a": a[qid], "b": b[qid]})
        return out

    maxsim_to_cfd = deltas(maxsim_q, cfdnet_q)
    static_to_full = deltas(static_q, full_q)
    winloss = {
        "cfdnet_vs_maxsim": {
            "cfdnet_win_queries": sum(x["delta"] > 1e-9 for x in maxsim_to_cfd),
            "maxsim_win_queries": sum(x["delta"] < -1e-9 for x in maxsim_to_cfd),
            "tie_queries": sum(abs(x["delta"]) <= 1e-9 for x in maxsim_to_cfd),
            "delta_summary": summarize([x["delta"] for x in maxsim_to_cfd]),
            "top_cfdnet_wins": sorted(maxsim_to_cfd, key=lambda x: -x["delta"])[:10],
            "top_maxsim_wins": sorted(maxsim_to_cfd, key=lambda x: x["delta"])[:10],
        },
        "full_controller_vs_static_fusion": {
            "full_win_queries": sum(x["delta"] > 1e-9 for x in static_to_full),
            "static_win_queries": sum(x["delta"] < -1e-9 for x in static_to_full),
            "tie_queries": sum(abs(x["delta"]) <= 1e-9 for x in static_to_full),
            "delta_summary": summarize([x["delta"] for x in static_to_full]),
            "top_full_wins": sorted(static_to_full, key=lambda x: -x["delta"])[:10],
            "top_static_wins": sorted(static_to_full, key=lambda x: x["delta"])[:10],
        },
    }

    pair_map = pair_examples(args.factor_labels)
    examples = pick_examples(rows, pair_map)
    flat_examples = []
    for category, vals in examples.items():
        for row in vals:
            flat_examples.append({"category": category, **row})
    write_jsonl(args.examples_jsonl, flat_examples)

    result = {
        "dataset": "LeCaRD_v1",
        "protocol": "v5.2_sampled_4low4pos_query_level_5fold",
        "hard_conflict_subset": hard_summary,
        "query_win_loss": winloss,
        "case_examples": examples,
        "inputs": {
            "scores": str(args.scores),
            "light_features": str(args.light_features),
            "controller_predictions": str(args.controller_predictions),
            "factor_labels": str(args.factor_labels),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report_md.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")

    lines = [
        "# LeCaRD v1 v5.2 difficult-subset and error analysis",
        "",
        "## F1 Conflict subset analysis",
        "",
        f"- subset definition: {hard_summary['definition']}",
        f"- cases: {hard_summary['count']}",
        f"- qids: {hard_summary['unique_qids']}",
        f"- avg MaxSim norm: {hard_summary['avg_maxsim_norm']:.6f}",
        f"- avg CFD-Net norm: {hard_summary['avg_cfdnet_norm']:.6f}",
        f"- avg CFD-Net minus MaxSim: {hard_summary['avg_score_reduction_cfdnet_minus_maxsim']:.6f}",
        f"- low-scored by CFD-Net count: {hard_summary['cfdnet_scores_lower_than_maxsim_count']}",
        "",
        "## F2 Query-level win/loss",
        "",
        "| comparison | wins A | wins B | ties | mean delta NDCG@10 |",
        "|---|---:|---:|---:|---:|",
        f"| CFD-Net vs MaxSim | {winloss['cfdnet_vs_maxsim']['cfdnet_win_queries']} | {winloss['cfdnet_vs_maxsim']['maxsim_win_queries']} | {winloss['cfdnet_vs_maxsim']['tie_queries']} | {winloss['cfdnet_vs_maxsim']['delta_summary']['mean']:.6f} |",
        f"| Full controller vs static fusion | {winloss['full_controller_vs_static_fusion']['full_win_queries']} | {winloss['full_controller_vs_static_fusion']['static_win_queries']} | {winloss['full_controller_vs_static_fusion']['tie_queries']} | {winloss['full_controller_vs_static_fusion']['delta_summary']['mean']:.6f} |",
        "",
        "## F3 Qualitative examples",
        "",
        f"Examples JSONL: `{args.examples_jsonl}`",
        "",
    ]
    for category, vals in examples.items():
        lines.append(f"### {category}")
        if not vals:
            lines.append("")
            lines.append("- No example matched this category.")
            lines.append("")
            continue
        for row in vals:
            lines.append("")
            lines.append(
                f"- qid={row['qid']}, candidate={row['candidate_id']}, label={row['label']}, "
                f"BM25={row['bm25_norm']:.3f}, MaxSim={row['maxsim_norm']:.3f}, CFD-Net={row['cfdnet_norm']:.3f}, "
                f"conflict={row['conflict_rate']:.3f}, field_mismatch={row['field_mismatch_rate']:.3f}, critical_missing={row['critical_missing_rate']:.3f}"
            )
            for pair in row["selected_factor_pairs"][:3]:
                lines.append(
                    f"  - [{pair['relation']}/{pair['field_risk']}] Q: {pair['query_factor']} | C: {pair['candidate_factor']} | reason: {pair['reason']}"
                )
        lines.append("")
    args.report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "report": str(args.report_md), "examples": str(args.examples_jsonl), "hard_subset": hard_summary}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
