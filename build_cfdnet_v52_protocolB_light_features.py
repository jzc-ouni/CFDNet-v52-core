#!/usr/bin/env python3
"""Build CPU-light CFD-Net v5.2 Protocol B training features.

This is a *light/prototype* validator, not the final neural CFD-Net:
  - no DELTA re-encoding;
  - no trainable FactorPairMLP;
  - no GPU dependency.

Its job is to test whether the newly cleaned relation supervision has useful
case-ranking signal before we spend GPU time on the full architecture.

Strict no-leak policy for features:
  - official relevance labels are used only as top-level training targets;
  - features exclude candidate_label, label_bucket, official_rank,
    selection_policy, qwen397b_arbitrated flags/rates, and label-aware risk
    names;
  - 397B arbitration is already baked into final relation labels, but the model
    is not told which pairs were arbitrated.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

try:
    from scipy.stats import spearmanr
except Exception:  # pragma: no cover
    spearmanr = None


REL_SCORE = {
    "support": 1.0,
    "partial": 0.5,
    "conflict": -1.0,
    "unrelated": 0.0,
}

SAFE_RISK_GROUPS = [
    "negation_or_denial_risk",
    "role_mismatch_risk",
    "charge_or_article_mismatch_risk",
    "amount_degree_mismatch_risk",
    "numeric_amount_mismatch_risk",
    "field_mismatch_risk",
    "type_mismatch_risk",
    "critical_query_factor",
]

FORBIDDEN_FEATURE_TERMS = [
    "candidate_label",
    "label_bucket",
    "official_rank",
    "selection_policy",
    "hard_low_label_high_lexical_sim",
    "support_on_low_label_candidate",
    "qwen397b",
    "arbitrated",
]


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
                raise SystemExit(f"Bad JSON at {path}:{line_no}: {exc}") from exc
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def safe_int(value: Any, default: int = 0) -> int:
    try:
        if value is None:
            return default
        return int(value)
    except (TypeError, ValueError):
        return default


def factor_index(factor: dict[str, Any], fallback: int = -1) -> int:
    if "index" in factor:
        return safe_int(factor.get("index"), fallback)
    fid = str(factor.get("factor_id", ""))
    digits = "".join(ch for ch in fid if ch.isdigit())
    if digits:
        return max(0, int(digits) - 1)
    return fallback


def factor_importance(factor: dict[str, Any]) -> float:
    return max(1.0, min(3.0, safe_float(factor.get("importance"), 1.0)))


def load_case_factors(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path):
        uid = str(row.get("case_uid") or row.get("case_id") or "")
        if not uid or row.get("status") != "ok":
            continue
        out[uid] = row
    return out


def load_relation_labels(path: Path) -> dict[tuple[str, str], list[dict[str, Any]]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in read_jsonl(path):
        if row.get("valid") is not True:
            continue
        qid = str(row.get("qid") or row.get("input", {}).get("qid") or "")
        cid = str(row.get("candidate_id") or row.get("input", {}).get("candidate_id") or "")
        if qid and cid:
            grouped[(qid, cid)].append(row)
    return grouped


def relation_feature_row(
    *,
    query_case: dict[str, Any] | None,
    candidate_case: dict[str, Any] | None,
    relation_rows: list[dict[str, Any]],
) -> dict[str, float]:
    q_factors = list((query_case or {}).get("factors") or [])
    c_factors = list((candidate_case or {}).get("factors") or [])
    q_count = len(q_factors)
    c_count = len(c_factors)
    q_importance = {idx: factor_importance(f) for idx, f in enumerate(q_factors)}
    q_critical = {idx for idx, imp in q_importance.items() if imp >= 3}

    pair_count = len(relation_rows)
    rel_counts: Counter[str] = Counter()
    field_counts: Counter[str] = Counter()
    risk_counts: Counter[str] = Counter()
    confs: list[float] = []

    q_best_cov: dict[int, float] = {idx: 0.0 for idx in range(q_count)}
    q_best_support: dict[int, float] = {idx: 0.0 for idx in range(q_count)}
    q_best_partial_or_support: dict[int, float] = {idx: 0.0 for idx in range(q_count)}
    q_best_conflict: dict[int, float] = {idx: 0.0 for idx in range(q_count)}
    q_field_mismatch: dict[int, float] = {idx: 0.0 for idx in range(q_count)}
    q_negative_candidate: dict[int, float] = {idx: 0.0 for idx in range(q_count)}
    q_relation_seen: Counter[int] = Counter()

    same_type = 0
    same_field = 0
    negative_candidate = 0
    affirmative_negative = 0
    low_conf = 0
    relation_confidence_weight_sum = 0.0
    relation_score_weighted_sum = 0.0

    for row in relation_rows:
        ann = row.get("annotation") or {}
        inp = row.get("input") or {}
        qf = inp.get("query_factor") or {}
        cf = inp.get("candidate_factor") or {}
        qidx = factor_index(qf)
        rel = str(ann.get("relation_primary") or "")
        field_risk = str(ann.get("field_risk") or "")
        q_pol = str(ann.get("query_polarity") or "")
        c_pol = str(ann.get("candidate_polarity") or "")
        conf = safe_float(ann.get("confidence"), 0.0)
        necessity = max(1.0, min(3.0, safe_float(ann.get("necessity_for_query"), q_importance.get(qidx, 1.0))))
        imp = q_importance.get(qidx, necessity)
        weight = max(1.0, imp, necessity) * max(0.25, conf)
        rel_score = REL_SCORE.get(rel, 0.0)

        rel_counts[rel] += 1
        field_counts[field_risk] += 1
        for risk in inp.get("risk_groups") or []:
            if risk in SAFE_RISK_GROUPS:
                risk_counts[str(risk)] += 1
        confs.append(conf)
        if conf < 0.65:
            low_conf += 1
        if c_pol == "negative":
            negative_candidate += 1
        if q_pol == "affirmative" and c_pol == "negative":
            affirmative_negative += 1
        if str(qf.get("factor_type")) == str(cf.get("factor_type")):
            same_type += 1
        if str(qf.get("source_field")) == str(cf.get("source_field")):
            same_field += 1
        relation_confidence_weight_sum += weight
        relation_score_weighted_sum += rel_score * weight

        if qidx >= 0:
            q_relation_seen[qidx] += 1
            coverage_value = 1.0 if rel == "support" else 0.5 if rel == "partial" else 0.0
            q_best_cov[qidx] = max(q_best_cov.get(qidx, 0.0), coverage_value)
            q_best_support[qidx] = max(q_best_support.get(qidx, 0.0), 1.0 if rel == "support" else 0.0)
            q_best_partial_or_support[qidx] = max(
                q_best_partial_or_support.get(qidx, 0.0),
                1.0 if rel in {"support", "partial"} else 0.0,
            )
            q_best_conflict[qidx] = max(q_best_conflict.get(qidx, 0.0), 1.0 if rel == "conflict" else 0.0)
            q_field_mismatch[qidx] = max(q_field_mismatch.get(qidx, 0.0), 1.0 if field_risk == "field_mismatch" else 0.0)
            q_negative_candidate[qidx] = max(q_negative_candidate.get(qidx, 0.0), 1.0 if c_pol == "negative" else 0.0)

    def rate(count: float, denom: float | None = None) -> float:
        d = pair_count if denom is None else denom
        return float(count) / d if d else 0.0

    def weighted_q_mean(values: dict[int, float], only_critical: bool = False) -> float:
        indices = sorted(q_critical if only_critical else range(q_count))
        if not indices:
            return 0.0
        denom = sum(q_importance.get(i, 1.0) for i in indices)
        return sum(values.get(i, 0.0) * q_importance.get(i, 1.0) for i in indices) / denom if denom else 0.0

    coverages = [q_best_cov.get(i, 0.0) for i in range(q_count)]
    critical_coverages = [q_best_cov.get(i, 0.0) for i in sorted(q_critical)]
    missing = {i: 1.0 - q_best_cov.get(i, 0.0) for i in range(q_count)}
    critical_missing = {i: 1.0 - q_best_cov.get(i, 0.0) for i in q_critical}

    features: dict[str, float] = {
        "query_factor_count": float(q_count),
        "candidate_factor_count": float(c_count),
        "pair_relation_count": float(pair_count),
        "query_critical_factor_count": float(len(q_critical)),
        "support_count": float(rel_counts["support"]),
        "partial_count": float(rel_counts["partial"]),
        "conflict_count": float(rel_counts["conflict"]),
        "unrelated_count": float(rel_counts["unrelated"]),
        "support_rate": rate(rel_counts["support"]),
        "partial_rate": rate(rel_counts["partial"]),
        "support_or_partial_rate": rate(rel_counts["support"] + rel_counts["partial"]),
        "conflict_rate": rate(rel_counts["conflict"]),
        "unrelated_rate": rate(rel_counts["unrelated"]),
        "field_mismatch_count": float(field_counts["field_mismatch"]),
        "cross_field_valid_count": float(field_counts["cross_field_valid"]),
        "field_mismatch_rate": rate(field_counts["field_mismatch"]),
        "cross_field_valid_rate": rate(field_counts["cross_field_valid"]),
        "same_type_pair_rate": rate(same_type),
        "same_field_pair_rate": rate(same_field),
        "negative_candidate_polarity_rate": rate(negative_candidate),
        "affirmative_query_negative_candidate_rate": rate(affirmative_negative),
        "mean_confidence": mean(confs) if confs else 0.0,
        "low_confidence_rate": rate(low_conf),
        "mean_query_factor_coverage": mean(coverages) if coverages else 0.0,
        "tail_query_factor_coverage": mean(sorted(coverages)[: max(1, math.ceil(len(coverages) * 0.25))]) if coverages else 0.0,
        "min_query_factor_coverage": min(coverages) if coverages else 0.0,
        "necessity_weighted_coverage": weighted_q_mean(q_best_cov),
        "necessity_weighted_support": weighted_q_mean(q_best_support),
        "necessity_weighted_support_or_partial": weighted_q_mean(q_best_partial_or_support),
        "necessity_weighted_missing": weighted_q_mean(missing),
        "necessity_weighted_conflict": weighted_q_mean(q_best_conflict),
        "necessity_weighted_field_mismatch": weighted_q_mean(q_field_mismatch),
        "necessity_weighted_negative_candidate": weighted_q_mean(q_negative_candidate),
        "critical_coverage": mean(critical_coverages) if critical_coverages else 0.0,
        "critical_support_rate": weighted_q_mean(q_best_support, only_critical=True),
        "critical_covered_rate": weighted_q_mean(q_best_partial_or_support, only_critical=True),
        "critical_missing_rate": weighted_q_mean(critical_missing, only_critical=True),
        "critical_conflict_rate": weighted_q_mean(q_best_conflict, only_critical=True),
        "critical_field_mismatch_rate": weighted_q_mean(q_field_mismatch, only_critical=True),
        "critical_negative_candidate_rate": weighted_q_mean(q_negative_candidate, only_critical=True),
        "relation_weighted_score": (
            relation_score_weighted_sum / relation_confidence_weight_sum if relation_confidence_weight_sum else 0.0
        ),
        "missing_query_factor_rate": (
            sum(1 for i in range(q_count) if q_relation_seen[i] == 0) / q_count if q_count else 0.0
        ),
    }

    for name in SAFE_RISK_GROUPS:
        features[f"risk_{name}_rate"] = rate(risk_counts[name])

    # Hand-built interpretable score: useful as one baseline feature and as a
    # sanity indicator; the trained models also see the components separately.
    features["relation_rule_score"] = (
        1.20 * features["necessity_weighted_coverage"]
        + 0.70 * features["necessity_weighted_support"]
        + 0.35 * features["support_or_partial_rate"]
        - 1.15 * features["necessity_weighted_conflict"]
        - 0.90 * features["critical_missing_rate"]
        - 0.50 * features["field_mismatch_rate"]
        - 0.35 * features["affirmative_query_negative_candidate_rate"]
        - 0.20 * features["negative_candidate_polarity_rate"]
    )
    return features


def feature_diagnosis(rows: list[dict[str, Any]], feature_names: list[str]) -> dict[str, Any]:
    by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_label[str(int(row["label"]))].append(row)
    key_features = [
        "support_or_partial_rate",
        "conflict_rate",
        "field_mismatch_rate",
        "necessity_weighted_coverage",
        "critical_missing_rate",
        "affirmative_query_negative_candidate_rate",
        "relation_rule_score",
    ]
    label_means: dict[str, dict[str, float]] = {}
    for label, items in sorted(by_label.items(), key=lambda kv: int(kv[0])):
        label_means[label] = {
            name: mean([safe_float(x.get("features", {}).get(name), 0.0) for x in items]) for name in key_features
        } | {"n": float(len(items))}
    labels = [safe_float(x["label"]) for x in rows]
    correlations: dict[str, float | None] = {}
    for name in feature_names:
        values = [safe_float(x.get("features", {}).get(name), 0.0) for x in rows]
        if len(set(values)) <= 1:
            correlations[name] = None
            continue
        if spearmanr is not None:
            corr = spearmanr(values, labels).correlation
            correlations[name] = None if corr is None or math.isnan(float(corr)) else float(corr)
        else:
            correlations[name] = None
    return {
        "rows": len(rows),
        "qid_count": len({str(x["qid"]) for x in rows}),
        "label_counts": dict(Counter(str(int(x["label"])) for x in rows)),
        "label_means": label_means,
        "spearman_with_label_top_positive": sorted(
            [(k, v) for k, v in correlations.items() if v is not None],
            key=lambda kv: kv[1],
            reverse=True,
        )[:20],
        "spearman_with_label_top_negative": sorted(
            [(k, v) for k, v in correlations.items() if v is not None],
            key=lambda kv: kv[1],
        )[:20],
    }


def diagnosis_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# CFD-Net v5.2 Protocol B Light Feature Diagnosis",
        "",
        "CPU-only light/prototype diagnostic. This is not the final neural CFD-Net.",
        "",
        f"- rows: {report['rows']}",
        f"- qids: {report['qid_count']}",
        f"- label counts: {report['label_counts']}",
        f"- feature count: {report['feature_count']}",
        f"- leakage feature hits: {report['leakage_feature_hits']}",
        "",
        "## Means by relevance label",
        "",
        "| label | n | support_or_partial | conflict | field_mismatch | weighted_coverage | critical_missing | polarity_conflict | rule_score |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, vals in report["label_means"].items():
        lines.append(
            f"| {label} | {int(vals['n'])} | {vals['support_or_partial_rate']:.4f} | "
            f"{vals['conflict_rate']:.4f} | {vals['field_mismatch_rate']:.4f} | "
            f"{vals['necessity_weighted_coverage']:.4f} | {vals['critical_missing_rate']:.4f} | "
            f"{vals['affirmative_query_negative_candidate_rate']:.4f} | {vals['relation_rule_score']:.4f} |"
        )
    lines.extend(["", "## Top positive Spearman correlations", ""])
    for name, val in report["spearman_with_label_top_positive"][:12]:
        lines.append(f"- {name}: {val:.4f}")
    lines.extend(["", "## Top negative Spearman correlations", ""])
    for name, val in report["spearman_with_label_top_negative"][:12]:
        lines.append(f"- {name}: {val:.4f}")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection", required=True, type=Path)
    ap.add_argument("--case-factors", required=True, type=Path)
    ap.add_argument("--relation-labels", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--report-json", required=True, type=Path)
    ap.add_argument("--report-md", required=True, type=Path)
    args = ap.parse_args()

    selections = read_jsonl(args.selection)
    cases = load_case_factors(args.case_factors)
    rels = load_relation_labels(args.relation_labels)

    rows: list[dict[str, Any]] = []
    missing_query_case = 0
    missing_candidate_case = 0
    missing_relations = 0
    for sel in selections:
        qid = str(sel.get("qid"))
        cid = str(sel.get("candidate_id"))
        qcase = cases.get(f"query:{qid}")
        ccase = cases.get(f"candidate:{cid}")
        pair_rels = rels.get((qid, cid), [])
        if qcase is None:
            missing_query_case += 1
        if ccase is None:
            missing_candidate_case += 1
        if not pair_rels:
            missing_relations += 1
        feat = relation_feature_row(query_case=qcase, candidate_case=ccase, relation_rows=pair_rels)
        rows.append(
            {
                "qid": qid,
                "candidate_id": cid,
                "label": safe_float(sel.get("relevance_label"), 0.0),
                "features": feat,
            }
        )

    feature_names = sorted(rows[0]["features"]) if rows else []
    leakage_hits = [name for name in feature_names if any(term in name for term in FORBIDDEN_FEATURE_TERMS)]
    if leakage_hits:
        raise SystemExit(f"Forbidden feature names detected: {leakage_hits}")

    # Also scan row JSON for forbidden fields outside the top-level target label.
    forbidden_text_hits: Counter[str] = Counter()
    for row in rows:
        row_for_scan = dict(row)
        row_for_scan.pop("label", None)
        text = json.dumps(row_for_scan, ensure_ascii=False)
        for term in FORBIDDEN_FEATURE_TERMS:
            if term in text:
                forbidden_text_hits[term] += 1
    if forbidden_text_hits:
        raise SystemExit(f"Forbidden non-target text detected: {dict(forbidden_text_hits)}")

    report = feature_diagnosis(rows, feature_names)
    report.update(
        {
            "selection": str(args.selection),
            "case_factors": str(args.case_factors),
            "relation_labels": str(args.relation_labels),
            "output": str(args.output),
            "feature_names": feature_names,
            "feature_count": len(feature_names),
            "leakage_feature_hits": leakage_hits,
            "forbidden_non_target_text_hits": dict(forbidden_text_hits),
            "missing_query_case_rows": missing_query_case,
            "missing_candidate_case_rows": missing_candidate_case,
            "missing_relation_rows": missing_relations,
            "stage": "v5.2_protocolB_light_signal_validation",
            "not_final_cfdnet": True,
            "target_label_note": "Top-level label is the supervised relevance target, not an input feature.",
        }
    )
    write_jsonl(args.output, rows)
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    args.report_md.write_text(diagnosis_markdown(report), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
