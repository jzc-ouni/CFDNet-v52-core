#!/usr/bin/env python3
"""Select 397B arbitration candidates for CFD-Net v5.2 Protocol B.

Protocol B deliberately keeps factor-pair supervision label-agnostic:
case-level query-candidate sampling may use official relevance labels, but
factor-pair selection, relation annotation, arbitration selection, and model
features must not use candidate_label / label_bucket / official rank.

This script reads qwen35B best-valid relation rows and creates a prioritized
subset for expensive qwen397B arbitration using only:
  - 35B relation/confidence/polarity/field-risk outputs;
  - factor text/type/field/importance;
  - label-agnostic risk groups created by the v5.2 pair selector;
  - whether a factor came from rule fallback extraction.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


LEGAL_RISK_GROUPS = {
    "negation_or_denial_risk",
    "role_mismatch_risk",
    "charge_or_article_mismatch_risk",
    "amount_degree_mismatch_risk",
    "numeric_amount_mismatch_risk",
    "field_mismatch_risk",
    "type_mismatch_risk",
    "critical_query_factor",
}

LABEL_LEAK_KEYS = {
    "candidate_label",
    "label",
    "label_bucket",
    "official_rank",
    "official_rank_score",
    "selection_policy",
    "hard_low_label_high_lexical_sim",
    "support_on_low_label_candidate",
}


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
        return float(value)
    except (TypeError, ValueError):
        return default


def safe_int(value: Any, default: int = 1) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def case_uid(row: dict[str, Any], side: str) -> str | None:
    inp = row.get("input", {})
    if side == "query":
        qid = inp.get("qid")
        return f"query:{qid}" if qid is not None else None
    cid = inp.get("candidate_id")
    return f"candidate:{cid}" if cid is not None else None


def load_rule_fallback_cases(path: Path | None) -> set[str]:
    if not path or not path.exists():
        return set()
    fallback: set[str] = set()
    for row in read_jsonl(path):
        if row.get("model") == "rule_fallback_not_llm" or "rule-fallback" in str(row.get("prompt_version", "")):
            uid = row.get("case_uid") or row.get("case_id")
            if uid:
                fallback.add(str(uid))
    return fallback


def factor_text(factor: dict[str, Any]) -> str:
    return f"{factor.get('canonical_text','')} {factor.get('evidence_text','')}"


def lexical_legal_red_flags(qtext: str, ctext: str) -> list[str]:
    joined = f"{qtext} {ctext}"
    flags: list[str] = []
    patterns = [
        ("negation_or_denial_terms", r"未|无|没有|不能认定|证据不足|不予认定|否认|辩称|不构成"),
        ("role_terms", r"主犯|从犯|组织者|纠集|召集|参与者|帮助|望风|介绍|伙同"),
        ("charge_terms", r"抢劫罪|盗窃罪|诈骗罪|开设赌场罪|赌博罪|强奸罪|故意伤害罪|窝藏罪|寻衅滋事罪|非法经营罪"),
        ("amount_degree_terms", r"数额巨大|数额较大|数额特别巨大|情节严重|情节较轻|后果严重|特别严重"),
        ("crime_form_terms", r"既遂|未遂|中止|预备"),
    ]
    for name, pattern in patterns:
        if re.search(pattern, joined):
            flags.append(name)
    return flags


def score_row(row: dict[str, Any], fallback_cases: set[str]) -> tuple[int, list[str]]:
    ann = row.get("annotation", {})
    inp = row.get("input", {})
    relation = ann.get("relation_primary")
    confidence = safe_float(ann.get("confidence"))
    field_risk = ann.get("field_risk")
    q_pol = ann.get("query_polarity")
    c_pol = ann.get("candidate_polarity")
    necessity = safe_int(ann.get("necessity_for_query"), 1)
    risk_groups = set(inp.get("risk_groups") or [])
    qf = inp.get("query_factor", {})
    cf = inp.get("candidate_factor", {})
    qtext = factor_text(qf)
    ctext = factor_text(cf)
    q_type = qf.get("factor_type")
    c_type = cf.get("factor_type")
    q_field = qf.get("source_field")
    c_field = cf.get("source_field")

    flags: list[str] = []
    score = 0

    if confidence < 0.50:
        flags.append("very_low_confidence")
        score += 105
    elif confidence <= 0.65:
        flags.append("low_confidence")
        score += 80
    elif confidence <= 0.75:
        flags.append("medium_confidence")
        score += 34

    if relation == "partial":
        flags.append("partial_boundary")
        score += 34 + 7 * necessity
    elif relation == "conflict":
        flags.append("conflict_label")
        score += 42 + 9 * necessity
    elif relation == "support" and confidence <= 0.80:
        flags.append("support_not_high_confidence")
        score += 40
    elif relation == "unrelated" and confidence <= 0.75:
        flags.append("unrelated_not_high_confidence")
        score += 28

    if field_risk == "field_mismatch":
        flags.append("field_mismatch")
        score += 45
    elif field_risk == "uncertain":
        flags.append("field_uncertain")
        score += 35
    elif field_risk == "cross_field_valid":
        flags.append("cross_field_valid")
        score += 12

    if q_pol == "affirmative" and c_pol == "negative":
        flags.append("affirmative_query_negative_candidate")
        score += 70
        if relation != "conflict":
            flags.append("polarity_conflict_not_labeled_conflict")
            score += 45
    if relation in {"support", "partial"} and c_pol == "negative":
        flags.append("positive_relation_to_negative_candidate")
        score += 70
    if q_pol in {"negative", "uncertain"} or c_pol in {"negative", "uncertain"}:
        flags.append("non_affirmative_polarity_present")
        score += 12

    legal_risk = sorted(risk_groups & LEGAL_RISK_GROUPS)
    if legal_risk:
        flags.extend(f"risk_group:{x}" for x in legal_risk)
        score += 10 * min(len(legal_risk), 5)
    if "critical_query_factor" in risk_groups and relation in {"partial", "conflict", "unrelated"}:
        flags.append("critical_query_factor_non_support")
        score += 35
    if "critical_query_factor" in risk_groups and relation == "support" and confidence <= 0.85:
        flags.append("critical_query_factor_support_needs_audit")
        score += 28

    if q_type and c_type and q_type != c_type:
        flags.append("factor_type_mismatch")
        score += 18
    if q_field and c_field and q_field != c_field:
        flags.append("source_field_mismatch")
        score += 16

    lexical_flags = lexical_legal_red_flags(qtext, ctext)
    if lexical_flags:
        flags.extend(f"lexical:{x}" for x in lexical_flags)
        score += min(24, 6 * len(lexical_flags))

    if case_uid(row, "query") in fallback_cases or case_uid(row, "candidate") in fallback_cases:
        flags.append("involves_rule_fallback_case_factor")
        score += 95

    # Extra caution around high-necessity factors: these are exactly where a
    # bad relation label most strongly distorts learned missingness/coverage.
    if necessity == 3:
        flags.append("necessity_3")
        score += 12
    elif necessity == 2:
        score += 4

    # If nothing else marks it as difficult, keep score low so it can still be
    # sampled only by optional stratified tail, not priority arbitration.
    return score, flags


def scrub_label_leakage(value: Any) -> Any:
    """Remove label/rank/policy fields recursively from rows sent to 397B."""
    if isinstance(value, dict):
        return {
            k: scrub_label_leakage(v)
            for k, v in value.items()
            if k not in LABEL_LEAK_KEYS and not any(leak in k for leak in ("candidate_label", "label_bucket", "official_rank"))
        }
    if isinstance(value, list):
        return [scrub_label_leakage(x) for x in value]
    return value


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--best-valid", required=True, type=Path)
    ap.add_argument("--case-factors", type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--scored-output", required=True, type=Path)
    ap.add_argument("--report", required=True, type=Path)
    ap.add_argument("--max-candidates", type=int, default=3000)
    ap.add_argument("--min-score", type=int, default=60)
    ap.add_argument("--max-per-qid", type=int, default=8)
    ap.add_argument("--max-per-relation", type=int, default=1200)
    args = ap.parse_args()

    fallback_cases = load_rule_fallback_cases(args.case_factors)
    rows = read_jsonl(args.best_valid)

    scored: list[dict[str, Any]] = []
    relation_counts_all: Counter[str] = Counter()
    flag_counts_all: Counter[str] = Counter()
    leakage_hits: Counter[str] = Counter()

    for row in rows:
        ann = row.get("annotation", {})
        inp = row.get("input", {})
        relation_counts_all[str(ann.get("relation_primary"))] += 1
        for key in LABEL_LEAK_KEYS:
            if key in json.dumps(inp, ensure_ascii=False):
                leakage_hits[key] += 1
        score, flags = score_row(row, fallback_cases)
        flag_counts_all.update(flags)
        cleaned_input = scrub_label_leakage(inp)
        item = {
            "pair_id": row.get("pair_id") or ann.get("pair_id"),
            "qid": inp.get("qid"),
            "candidate_id": inp.get("candidate_id"),
            "arbitration_priority_score": score,
            "arbitration_reasons": flags,
            "qwen35b_annotation": ann,
            "input": cleaned_input,
            "schema_version": "v2.1",
            "protocol": "v5.2_protocolB_label_agnostic_arbitration",
            "requested_arbiter": "qwen3.5-397b-a17b",
        }
        scored.append(item)

    scored.sort(
        key=lambda x: (
            -int(x["arbitration_priority_score"]),
            str(x.get("qid")),
            str(x.get("candidate_id")),
            str(x.get("pair_id")),
        )
    )

    selected: list[dict[str, Any]] = []
    selected_pair_ids: set[str] = set()
    selected_by_qid: Counter[str] = Counter()
    selected_relation_counts: Counter[str] = Counter()
    selected_flag_counts: Counter[str] = Counter()

    for row in scored:
        score = int(row["arbitration_priority_score"])
        if score < args.min_score:
            break
        relation = str(row.get("qwen35b_annotation", {}).get("relation_primary"))
        qid = str(row.get("qid"))
        if selected_by_qid[qid] >= args.max_per_qid:
            continue
        if selected_relation_counts[relation] >= args.max_per_relation:
            continue
        selected.append(row)
        selected_pair_ids.add(str(row["pair_id"]))
        selected_by_qid[qid] += 1
        selected_relation_counts[relation] += 1
        selected_flag_counts.update(row.get("arbitration_reasons") or [])
        if len(selected) >= args.max_candidates:
            break

    # If strict qid/relation caps under-fill, add the highest scoring remaining
    # rows above threshold while preserving uniqueness. This keeps the requested
    # budget useful without reintroducing labels.
    if len(selected) < args.max_candidates:
        for row in scored:
            if len(selected) >= args.max_candidates:
                break
            if int(row["arbitration_priority_score"]) < args.min_score:
                break
            pid = str(row["pair_id"])
            if pid in selected_pair_ids:
                continue
            selected.append(row)
            selected_pair_ids.add(pid)
            selected_by_qid[str(row.get("qid"))] += 1
            selected_relation_counts[str(row.get("qwen35b_annotation", {}).get("relation_primary"))] += 1
            selected_flag_counts.update(row.get("arbitration_reasons") or [])

    write_jsonl(args.scored_output, scored)
    write_jsonl(args.output, selected)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "protocol": "v5.2_protocolB_label_agnostic_arbitration",
        "best_valid": str(args.best_valid),
        "case_factors": str(args.case_factors) if args.case_factors else None,
        "output": str(args.output),
        "scored_output": str(args.scored_output),
        "total_best_valid_rows": len(rows),
        "fallback_case_count": len(fallback_cases),
        "fallback_cases": sorted(fallback_cases),
        "max_candidates": args.max_candidates,
        "min_score": args.min_score,
        "max_per_qid_first_pass": args.max_per_qid,
        "max_per_relation_first_pass": args.max_per_relation,
        "selected_count": len(selected),
        "relation_counts_all": dict(relation_counts_all),
        "selected_relation_counts": dict(selected_relation_counts),
        "flag_counts_all_scored_top50": flag_counts_all.most_common(50),
        "selected_flag_counts_top50": selected_flag_counts.most_common(50),
        "selected_top_score": selected[0]["arbitration_priority_score"] if selected else None,
        "selected_bottom_score": selected[-1]["arbitration_priority_score"] if selected else None,
        "selected_qid_count": len(selected_by_qid),
        "selected_by_qid_top20": selected_by_qid.most_common(20),
        "label_leakage_keys_detected_in_input_before_scrub": dict(leakage_hits),
        "label_leakage_policy": "scrubbed from arbitration candidate input; not used for scoring",
        "selected_samples": [
            {
                "pair_id": x["pair_id"],
                "score": x["arbitration_priority_score"],
                "reasons": x["arbitration_reasons"][:10],
                "relation": x.get("qwen35b_annotation", {}).get("relation_primary"),
                "confidence": x.get("qwen35b_annotation", {}).get("confidence"),
                "qid": x.get("qid"),
                "candidate_id": x.get("candidate_id"),
            }
            for x in selected[:20]
        ],
    }
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
