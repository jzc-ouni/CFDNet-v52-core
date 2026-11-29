#!/usr/bin/env python3
"""Build CAIL2022-adapted CFD-Net v5.2 Protocol B light features.

This adapter reuses the generic v5.2 feature functions but fixes the dataset
boundary:
- CAIL2022 selection rows carry explicit query_case_uid / candidate_case_uid;
- the supervised target is official_label, mapped to top-level label only;
- candidate ids can repeat across query ids, so candidate:{cid} aliases are unsafe.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from collections import Counter
from pathlib import Path
from typing import Any


def load_generic_module(project_root: Path):
    script = project_root / "scripts" / "build_cfdnet_v52_protocolB_light_features.py"
    spec = importlib.util.spec_from_file_location("cfdnet_v52_light_generic", script)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import generic builder: {script}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def diagnosis_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# CAIL2022 CFD-Net v5.2 Protocol B Light Feature Diagnosis",
        "",
        "CAIL2022 adapter: explicit query_case_uid/candidate_case_uid; official_label is used only as the case-level target.",
        "",
        f"- rows: {report['rows']}",
        f"- qids: {report['qid_count']}",
        f"- label counts: {report['label_counts']}",
        f"- feature count: {report['feature_count']}",
        f"- leakage feature hits: {report['leakage_feature_hits']}",
        f"- forbidden non-target text hits: {report['forbidden_non_target_text_hits']}",
        f"- missing query case rows: {report['missing_query_case_rows']}",
        f"- missing candidate case rows: {report['missing_candidate_case_rows']}",
        f"- missing relation rows: {report['missing_relation_rows']}",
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
    lines += ["", "## Top positive Spearman correlations", ""]
    for name, val in report["spearman_with_label_top_positive"][:12]:
        lines.append(f"- {name}: {val:.4f}")
    lines += ["", "## Top negative Spearman correlations", ""]
    for name, val in report["spearman_with_label_top_negative"][:12]:
        lines.append(f"- {name}: {val:.4f}")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=".", type=Path)
    parser.add_argument("--selection", required=True, type=Path)
    parser.add_argument("--case-factors", required=True, type=Path)
    parser.add_argument("--relation-labels", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report-json", required=True, type=Path)
    parser.add_argument("--report-md", required=True, type=Path)
    args = parser.parse_args()

    root = args.project_root.resolve()
    mod = load_generic_module(root)

    selections = mod.read_jsonl(args.selection)
    cases = mod.load_case_factors(args.case_factors)
    rels = mod.load_relation_labels(args.relation_labels)

    rows: list[dict[str, Any]] = []
    missing_query_case = 0
    missing_candidate_case = 0
    missing_relations = 0
    for sel in selections:
        qid = str(sel.get("qid"))
        cid = str(sel.get("candidate_id"))
        q_uid = str(sel.get("query_case_uid") or f"cail2022_query:{qid}")
        c_uid = str(sel.get("candidate_case_uid") or f"cail2022_candidate:{qid}:{cid}")
        qcase = cases.get(q_uid)
        ccase = cases.get(c_uid)
        pair_rels = rels.get((qid, cid), [])
        if qcase is None:
            missing_query_case += 1
        if ccase is None:
            missing_candidate_case += 1
        if not pair_rels:
            missing_relations += 1
        feat = mod.relation_feature_row(query_case=qcase, candidate_case=ccase, relation_rows=pair_rels)
        rows.append(
            {
                "qid": qid,
                "candidate_id": cid,
                "label": mod.safe_float(sel.get("official_label", sel.get("relevance_label")), 0.0),
                "features": feat,
            }
        )

    feature_names = sorted(rows[0]["features"]) if rows else []
    leakage_hits = [name for name in feature_names if any(term in name for term in mod.FORBIDDEN_FEATURE_TERMS)]
    if leakage_hits:
        raise SystemExit(f"Forbidden feature names detected: {leakage_hits}")

    forbidden_text_hits: Counter[str] = Counter()
    for row in rows:
        row_for_scan = dict(row)
        row_for_scan.pop("label", None)
        text = json.dumps(row_for_scan, ensure_ascii=False)
        for term in mod.FORBIDDEN_FEATURE_TERMS:
            if term in text:
                forbidden_text_hits[term] += 1
    if forbidden_text_hits:
        raise SystemExit(f"Forbidden non-target text detected: {dict(forbidden_text_hits)}")

    report = mod.feature_diagnosis(rows, feature_names)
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
            "stage": "cail2022_v5.2_protocolB_light_signal_validation",
            "target_label_note": "official_label is used only as the supervised relevance target.",
        }
    )
    write_jsonl(args.output, rows)
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    args.report_md.parent.mkdir(parents=True, exist_ok=True)
    args.report_md.write_text(diagnosis_markdown(report), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
