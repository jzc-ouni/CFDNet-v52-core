#!/usr/bin/env python3
"""CAIL2022 v5.2 difficult subset and error analysis.

This script reads already-generated predictions/features/relations. It does not
train models and does not call external APIs.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def ndcg_at_k(labels: list[float], scores: list[float], k: int) -> float:
    order = sorted(range(len(labels)), key=lambda i: (-scores[i], i))[:k]
    ideal = sorted(labels, reverse=True)[:k]
    dcg = sum((2**labels[i] - 1) / math.log2(rank + 2) for rank, i in enumerate(order))
    idcg = sum((2**label - 1) / math.log2(rank + 2) for rank, label in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def average_precision(labels: list[float], scores: list[float], threshold: float = 2.0) -> float:
    if not any(x >= threshold for x in labels):
        return 0.0
    order = sorted(range(len(labels)), key=lambda i: (-scores[i], i))
    hit = 0
    vals: list[float] = []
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


def grouped_metrics(rows: list[dict[str, Any]], score_field: str) -> dict[str, float]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["qid"])].append(row)
    vals: dict[str, list[float]] = defaultdict(list)
    for group in grouped.values():
        labels = [float(r["label"]) for r in group]
        scores = [float(r[score_field]) for r in group]
        vals["ndcg@10"].append(ndcg_at_k(labels, scores, 10))
        vals["ndcg@20"].append(ndcg_at_k(labels, scores, 20))
        vals["map"].append(average_precision(labels, scores))
        vals["mrr"].append(reciprocal_rank(labels, scores))
    return {key: mean(value) if value else 0.0 for key, value in vals.items()} | {"qid_count": float(len(grouped))}


def add_query_norm_and_rank(rows: list[dict[str, Any]], fields: list[str]) -> None:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["qid"])].append(row)
    for field in fields:
        for group in grouped.values():
            vals = [float(row[field]) for row in group]
            lo, hi = min(vals), max(vals)
            for row, val in zip(group, vals, strict=True):
                row[field + "_norm"] = 0.0 if hi <= lo else (val - lo) / (hi - lo)
            order = sorted(range(len(group)), key=lambda i: (-float(group[i][field]), str(group[i]["candidate_id"])))
            for rank, idx in enumerate(order, 1):
                group[idx][field + "_rank"] = rank


def pred_map(path: Path, score_name: str = "score", label_name: str = "label") -> dict[tuple[str, str], dict[str, float]]:
    out: dict[tuple[str, str], dict[str, float]] = {}
    for row in read_jsonl(path):
        qid = str(row["qid"])
        cid = str(row["candidate_id"])
        label = float(row.get(label_name, row.get("official_label", row.get("label", 0))))
        out[(qid, cid)] = {"score": float(row[score_name]), "label": label}
    return out


def truncate(text: str, n: int = 130) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[: n - 1] + "…"


def load_case_factors(path: Path) -> dict[str, dict[str, Any]]:
    cases = {}
    for row in read_jsonl(path):
        if row.get("status") == "ok":
            cases[str(row.get("case_uid") or row.get("case_id"))] = row
    return cases


def load_pair_labels(path: Path) -> dict[tuple[str, str], list[dict[str, Any]]]:
    out: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in read_jsonl(path):
        qid = str(row.get("qid"))
        cid = str(row.get("candidate_id"))
        ann = row.get("annotation") or {}
        inp = row.get("input") or {}
        qf = inp.get("query_factor") or {}
        cf = inp.get("candidate_factor") or {}
        out[(qid, cid)].append(
            {
                "pair_id": row.get("pair_id"),
                "relation": ann.get("relation_primary"),
                "field_risk": ann.get("field_risk"),
                "query_polarity": ann.get("query_polarity"),
                "candidate_polarity": ann.get("candidate_polarity"),
                "necessity_for_query": ann.get("necessity_for_query"),
                "confidence": ann.get("confidence"),
                "reason": ann.get("reason"),
                "query_factor": {
                    "factor_id": qf.get("factor_id"),
                    "type": qf.get("factor_type"),
                    "importance": qf.get("importance"),
                    "text": qf.get("canonical_text"),
                    "evidence": qf.get("evidence_text"),
                },
                "candidate_factor": {
                    "factor_id": cf.get("factor_id"),
                    "type": cf.get("factor_type"),
                    "importance": cf.get("importance"),
                    "text": cf.get("canonical_text"),
                    "evidence": cf.get("evidence_text"),
                },
            }
        )
    return out


def pair_priority(pair: dict[str, Any], prefer: set[str]) -> tuple[int, float, int]:
    rel = str(pair.get("relation"))
    conf = float(pair.get("confidence") or 0.0)
    nec = int(pair.get("necessity_for_query") or 0)
    return (1 if rel in prefer else 0, conf, nec)


def select_pairs(pairs: list[dict[str, Any]], prefer: set[str], n: int = 4) -> list[dict[str, Any]]:
    picked = sorted(pairs, key=lambda p: pair_priority(p, prefer), reverse=True)[:n]
    compact = []
    for p in picked:
        compact.append(
            {
                "relation": p["relation"],
                "field_risk": p["field_risk"],
                "confidence": p["confidence"],
                "necessity_for_query": p["necessity_for_query"],
                "reason": p["reason"],
                "query_factor": truncate(p["query_factor"]["text"], 90),
                "candidate_factor": truncate(p["candidate_factor"]["text"], 90),
            }
        )
    return compact


def build_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    bm25 = pred_map(args.bm25_predictions, score_name="score", label_name="official_label")
    maxsim = pred_map(args.maxsim_predictions)
    cfd = pred_map(args.cfdnet_predictions)
    controller_raw = read_jsonl(args.controller_predictions)
    controller = {
        (str(r["qid"]), str(r["candidate_id"])): {
            "candidate_level_control_sources": float(r.get("candidate_level_control_sources", 0.0)),
            "full_adaptive_evidence_control": float(r.get("full_adaptive_evidence_control", 0.0)),
            "static_fusion_bm25_maxsim_alpha0p15": float(r.get("static_fusion_bm25_maxsim_alpha0p15", 0.0)),
        }
        for r in controller_raw
    }
    features = {
        (str(r["qid"]), str(r["candidate_id"])): {k: float(v) for k, v in (r.get("features") or {}).items() if isinstance(v, (int, float))}
        for r in read_jsonl(args.light_features)
    }
    selection = {
        (str(r["qid"]), str(r["candidate_id"])): r
        for r in read_jsonl(args.selection)
    }
    keys = sorted(set(maxsim) & set(cfd) & set(bm25) & set(controller) & set(features))
    rows: list[dict[str, Any]] = []
    for qid, cid in keys:
        feats = features[(qid, cid)]
        risk_score = sum(
            float(feats.get(name, 0.0))
            for name in [
                "conflict_rate",
                "critical_conflict_rate",
                "field_mismatch_rate",
                "critical_field_mismatch_rate",
                "negative_candidate_polarity_rate",
                "critical_negative_candidate_rate",
                "risk_negation_or_denial_risk_rate",
                "risk_charge_or_article_mismatch_risk_rate",
                "risk_role_mismatch_risk_rate",
                "risk_amount_degree_mismatch_risk_rate",
                "risk_field_mismatch_risk_rate",
                "risk_type_mismatch_risk_rate",
            ]
        )
        sel = selection.get((qid, cid), {})
        rows.append(
            {
                "qid": qid,
                "candidate_id": cid,
                "label": float(maxsim[(qid, cid)]["label"]),
                "bm25": float(bm25[(qid, cid)]["score"]),
                "maxsim_delta": float(maxsim[(qid, cid)]["score"]),
                "cfdnet_residual_full": float(cfd[(qid, cid)]["score"]),
                "candidate_level_control": controller[(qid, cid)]["candidate_level_control_sources"],
                "full_adaptive_control": controller[(qid, cid)]["full_adaptive_evidence_control"],
                "static_fusion": controller[(qid, cid)]["static_fusion_bm25_maxsim_alpha0p15"],
                "bm25_rank_from_source": int(sel.get("bm25_rank", 9999)),
                "risk_score": risk_score,
                **{f"feat_{k}": v for k, v in feats.items()},
            }
        )
    add_query_norm_and_rank(rows, ["bm25", "maxsim_delta", "cfdnet_residual_full", "candidate_level_control", "full_adaptive_control", "static_fusion"])
    return rows


def subset_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"count": 0}
    methods = ["maxsim_delta", "cfdnet_residual_full", "candidate_level_control", "full_adaptive_control", "static_fusion", "bm25"]
    out: dict[str, Any] = {
        "count": len(rows),
        "qids": len({r["qid"] for r in rows}),
        "mean_label": mean(float(r["label"]) for r in rows),
        "mean_risk_score": mean(float(r["risk_score"]) for r in rows),
    }
    for m in methods:
        out[f"{m}_mean_norm_score"] = mean(float(r[m + "_norm"]) for r in rows)
        out[f"{m}_mean_rank"] = mean(float(r[m + "_rank"]) for r in rows)
        out[f"{m}_false_top10_rate"] = mean(1.0 if int(r[m + "_rank"]) <= 10 else 0.0 for r in rows)
    out["cfdnet_minus_maxsim_norm"] = mean(float(r["cfdnet_residual_full_norm"] - r["maxsim_delta_norm"]) for r in rows)
    out["candidate_control_minus_maxsim_norm"] = mean(float(r["candidate_level_control_norm"] - r["maxsim_delta_norm"]) for r in rows)
    return out


def query_win_loss(rows: list[dict[str, Any]], a: str, b: str) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["qid"]].append(row)
    out = []
    for qid, group in grouped.items():
        ma = grouped_metrics(group, a)
        mb = grouped_metrics(group, b)
        out.append(
            {
                "qid": qid,
                f"{a}_ndcg@10": ma["ndcg@10"],
                f"{b}_ndcg@10": mb["ndcg@10"],
                "delta_ndcg@10": ma["ndcg@10"] - mb["ndcg@10"],
                f"{a}_map": ma["map"],
                f"{b}_map": mb["map"],
                "delta_map": ma["map"] - mb["map"],
            }
        )
    return sorted(out, key=lambda r: r["delta_ndcg@10"], reverse=True)


def qualitative_examples(rows: list[dict[str, Any]], pair_labels: dict[tuple[str, str], list[dict[str, Any]]], cases: dict[str, dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    def enrich(row: dict[str, Any], prefer: set[str]) -> dict[str, Any]:
        qid, cid = row["qid"], row["candidate_id"]
        qcase = cases.get(f"cail2022_query:{qid}", {})
        ccase = cases.get(f"cail2022_candidate:{qid}:{cid}", {})
        return {
            "qid": qid,
            "candidate_id": cid,
            "label": row["label"],
            "scores": {
                "bm25_rank": row["bm25_rank"],
                "maxsim_rank": row["maxsim_delta_rank"],
                "cfdnet_rank": row["cfdnet_residual_full_rank"],
                "candidate_control_rank": row["candidate_level_control_rank"],
                "maxsim_norm": row["maxsim_delta_norm"],
                "cfdnet_norm": row["cfdnet_residual_full_norm"],
                "candidate_control_norm": row["candidate_level_control_norm"],
            },
            "feature_snapshot": {
                "support_or_partial_rate": row.get("feat_support_or_partial_rate"),
                "conflict_rate": row.get("feat_conflict_rate"),
                "unrelated_rate": row.get("feat_unrelated_rate"),
                "field_mismatch_rate": row.get("feat_field_mismatch_rate"),
                "critical_missing_rate": row.get("feat_critical_missing_rate"),
                "critical_coverage": row.get("feat_critical_coverage"),
                "relation_rule_score": row.get("feat_relation_rule_score"),
            },
            "query_summary": truncate(qcase.get("evidence_summary", ""), 180),
            "candidate_summary": truncate(ccase.get("evidence_summary", ""), 180),
            "representative_pairs": select_pairs(pair_labels.get((qid, cid), []), prefer, 4),
        }

    examples: dict[str, list[dict[str, Any]]] = {}
    examples["support_coverage"] = [
        enrich(r, {"support", "partial"})
        for r in sorted(
            [r for r in rows if r["label"] >= 2 and r.get("feat_support_or_partial_rate", 0.0) >= 0.65],
            key=lambda r: (r.get("feat_support_or_partial_rate", 0.0), r["label"], -r["maxsim_delta_rank"]),
            reverse=True,
        )[:3]
    ]
    examples["partial_coverage"] = [
        enrich(r, {"partial"})
        for r in sorted(
            [r for r in rows if r.get("feat_partial_rate", 0.0) >= 0.45 and r.get("feat_support_rate", 0.0) <= 0.20],
            key=lambda r: (r.get("feat_partial_rate", 0.0), r["label"]),
            reverse=True,
        )[:3]
    ]
    examples["conflict"] = [
        enrich(r, {"conflict"})
        for r in sorted(
            [r for r in rows if r["label"] <= 1 and r.get("feat_conflict_count", 0.0) > 0 and r["maxsim_delta_rank"] <= 10],
            key=lambda r: (r.get("feat_conflict_rate", 0.0), -r["cfdnet_residual_full_norm"]),
            reverse=True,
        )[:3]
    ]
    examples["critical_missing"] = [
        enrich(r, {"unrelated", "partial", "conflict"})
        for r in sorted(
            [r for r in rows if r.get("feat_critical_missing_rate", 0.0) >= 0.65],
            key=lambda r: (r.get("feat_critical_missing_rate", 0.0), r["maxsim_delta_norm"]),
            reverse=True,
        )[:3]
    ]
    examples["field_mismatch"] = [
        enrich(r, {"conflict", "partial", "unrelated"})
        for r in sorted(
            [r for r in rows if r.get("feat_field_mismatch_rate", 0.0) >= 0.40],
            key=lambda r: (r.get("feat_field_mismatch_rate", 0.0), r["maxsim_delta_norm"]),
            reverse=True,
        )[:3]
    ]
    examples["bm25_low_structure_strong"] = [
        enrich(r, {"support", "partial"})
        for r in sorted(
            [r for r in rows if r["label"] >= 2 and r["bm25_rank_from_source"] >= 15 and r["maxsim_delta_rank"] <= 8],
            key=lambda r: (r["bm25_rank_from_source"], -r["maxsim_delta_rank"], r["label"]),
            reverse=True,
        )[:3]
    ]
    return examples


def main() -> int:
    ap = argparse.ArgumentParser()
    root = Path(".")
    ap.add_argument("--selection", type=Path, default=root / "annotations/cail2022_v52_stage2_labeled_top30_selection.jsonl")
    ap.add_argument("--light-features", type=Path, default=root / "features/cail2022_v52_stage2_labeled_top30_protocolB_light_features.jsonl")
    ap.add_argument("--relations", type=Path, default=root / "annotations/cail2022_v52_stage2_labeled_top30_factor_pair_labels_final_protocolB.jsonl")
    ap.add_argument("--case-factors", type=Path, default=root / "annotations/cail2022_v52_stage2_labeled_top30_case_factors_qwen35b_best_ok.jsonl")
    ap.add_argument("--bm25-predictions", type=Path, default=root / "runs/cail2022_v52_stage2_labeled_top30_bm25_predictions_20260810.jsonl")
    ap.add_argument("--maxsim-predictions", type=Path, default=root / "runs/cail2022_v52_stage2_labeled_top30_llm_factor_maxsim_delta_predictions.jsonl")
    ap.add_argument("--cfdnet-predictions", type=Path, default=root / "runs/cail2022_v52_stage2_labeled_top30_cfdnet_residual_full_oof_predictions_seed42.jsonl")
    ap.add_argument("--controller-predictions", type=Path, default=root / "runs/cail2022_v52_stage2_labeled_top30_adaptive_controller_ablation_predictions_seed42.jsonl")
    ap.add_argument("--output", type=Path, default=root / "runs/cail2022_v52_stage2_labeled_top30_f_difficult_error_analysis_20260811.json")
    ap.add_argument("--report-md", type=Path, default=root / "reports/cail2022_v52_stage2_labeled_top30_f_difficult_error_analysis_20260811.md")
    ap.add_argument("--examples-json", type=Path, default=root / "reports/cail2022_v52_stage2_labeled_top30_f_qualitative_examples_20260811.json")
    args = ap.parse_args()

    rows = build_rows(args)
    pair_labels = load_pair_labels(args.relations)
    cases = load_case_factors(args.case_factors)

    high_sim_low = [r for r in rows if r["label"] <= 1 and r["maxsim_delta_rank"] <= 10]
    risk_high_sim_low = [r for r in high_sim_low if r["risk_score"] > 0]
    explicit_conflict = [r for r in high_sim_low if r.get("feat_conflict_count", 0.0) > 0]
    field_mismatch = [r for r in high_sim_low if r.get("feat_field_mismatch_rate", 0.0) > 0]
    critical_missing = [r for r in high_sim_low if r.get("feat_critical_missing_rate", 0.0) >= 0.5]

    subsets = {
        "high_maxsim_low_label": subset_summary(high_sim_low),
        "risk_high_maxsim_low_label": subset_summary(risk_high_sim_low),
        "explicit_conflict_high_maxsim_low_label": subset_summary(explicit_conflict),
        "field_mismatch_high_maxsim_low_label": subset_summary(field_mismatch),
        "critical_missing_high_maxsim_low_label": subset_summary(critical_missing),
    }

    q_maxsim_minus_cfd = query_win_loss(rows, "maxsim_delta", "cfdnet_residual_full")
    q_cfd_minus_maxsim = query_win_loss(rows, "cfdnet_residual_full", "maxsim_delta")
    q_controller_minus_static = query_win_loss(rows, "candidate_level_control", "static_fusion")
    q_static_minus_controller = query_win_loss(rows, "static_fusion", "candidate_level_control")

    examples = qualitative_examples(rows, pair_labels, cases)

    result = {
        "dataset": "CAIL2022",
        "protocol": "v5.2_stage2_labeled_top30_qid_level_5fold_seed42",
        "rows": len(rows),
        "qids": len({r["qid"] for r in rows}),
        "subsets": subsets,
        "query_win_loss": {
            "maxsim_wins_over_cfdnet_top10": q_maxsim_minus_cfd[:10],
            "cfdnet_wins_over_maxsim_top10": q_cfd_minus_maxsim[:10],
            "candidate_controller_wins_over_static_top10": q_controller_minus_static[:10],
            "static_wins_over_candidate_controller_top10": q_static_minus_controller[:10],
        },
        "qualitative_examples": examples,
        "notes": [
            "For low-label high-MaxSim subsets, lower normalized score and larger rank indicate stronger suppression.",
            "high_maxsim_low_label is defined as official label <= 1 and MaxSim rank <= 10 within the query.",
            "risk subsets use relation-derived conflict/field/polarity/legal-risk features; official labels are used only for analysis grouping, not as model input.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    args.examples_json.parent.mkdir(parents=True, exist_ok=True)
    args.examples_json.write_text(json.dumps(examples, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")

    lines = [
        "# CAIL2022 v5.2 F. Difficult subset and error analysis",
        "",
        f"- rows: {len(rows)}",
        f"- qids: {len({r['qid'] for r in rows})}",
        "",
        "## F1 Conflict subset analysis",
        "",
        "For low-label high-MaxSim subsets, lower normalized score and larger rank indicate stronger suppression.",
        "",
        "| subset | count | qids | MaxSim false top10 | CFD-Net false top10 | Candidate control false top10 | MaxSim mean rank | CFD-Net mean rank | Candidate control mean rank |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, s in subsets.items():
        lines.append(
            f"| {name} | {s.get('count',0)} | {s.get('qids',0)} | "
            f"{s.get('maxsim_delta_false_top10_rate',0):.4f} | {s.get('cfdnet_residual_full_false_top10_rate',0):.4f} | {s.get('candidate_level_control_false_top10_rate',0):.4f} | "
            f"{s.get('maxsim_delta_mean_rank',0):.2f} | {s.get('cfdnet_residual_full_mean_rank',0):.2f} | {s.get('candidate_level_control_mean_rank',0):.2f} |"
        )
    lines.extend(
        [
            "",
            "## F2 Query-level win/loss analysis",
            "",
            "### MaxSim wins over CFD-Net Residual-Full",
            "",
            "| rank | qid | ΔNDCG@10 | MaxSim | CFD-Net |",
            "|---:|---|---:|---:|---:|",
        ]
    )
    for i, r in enumerate(q_maxsim_minus_cfd[:8], 1):
        lines.append(f"| {i} | {r['qid']} | {r['delta_ndcg@10']:.4f} | {r['maxsim_delta_ndcg@10']:.4f} | {r['cfdnet_residual_full_ndcg@10']:.4f} |")
    lines.extend(["", "### CFD-Net Residual-Full wins over MaxSim", "", "| rank | qid | ΔNDCG@10 | CFD-Net | MaxSim |", "|---:|---|---:|---:|---:|"])
    for i, r in enumerate(q_cfd_minus_maxsim[:8], 1):
        lines.append(f"| {i} | {r['qid']} | {r['delta_ndcg@10']:.4f} | {r['cfdnet_residual_full_ndcg@10']:.4f} | {r['maxsim_delta_ndcg@10']:.4f} |")
    lines.extend(["", "### Candidate-level controller wins over static fusion", "", "| rank | qid | ΔNDCG@10 | controller | static |", "|---:|---|---:|---:|---:|"])
    for i, r in enumerate(q_controller_minus_static[:8], 1):
        lines.append(f"| {i} | {r['qid']} | {r['delta_ndcg@10']:.4f} | {r['candidate_level_control_ndcg@10']:.4f} | {r['static_fusion_ndcg@10']:.4f} |")
    lines.extend(["", "### Static fusion wins over candidate-level controller", "", "| rank | qid | ΔNDCG@10 | static | controller |", "|---:|---|---:|---:|---:|"])
    for i, r in enumerate(q_static_minus_controller[:8], 1):
        lines.append(f"| {i} | {r['qid']} | {r['delta_ndcg@10']:.4f} | {r['static_fusion_ndcg@10']:.4f} | {r['candidate_level_control_ndcg@10']:.4f} |")

    lines.extend(["", "## F3 Case-level qualitative examples", ""])
    for cat, exs in examples.items():
        lines.extend([f"### {cat}", ""])
        for ex in exs:
            lines.append(
                f"- qid={ex['qid']}, candidate={ex['candidate_id']}, label={ex['label']}, "
                f"ranks: BM25={ex['scores']['bm25_rank']}, MaxSim={ex['scores']['maxsim_rank']}, "
                f"CFD-Net={ex['scores']['cfdnet_rank']}, Control={ex['scores']['candidate_control_rank']}"
            )
            if ex["representative_pairs"]:
                p = ex["representative_pairs"][0]
                lines.append(
                    f"  - representative pair: {p['relation']} / {p['field_risk']}; "
                    f"Q: {p['query_factor']} → C: {p['candidate_factor']}; reason: {p['reason']}"
                )
        lines.append("")
    lines.extend(["", "## Output files", "", f"- JSON: `{args.output}`", f"- examples JSON: `{args.examples_json}`"])
    args.report_md.parent.mkdir(parents=True, exist_ok=True)
    args.report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "report": str(args.report_md), "examples": str(args.examples_json), "subsets": subsets}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

