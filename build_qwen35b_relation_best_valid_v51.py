#!/usr/bin/env python3
"""Build a clean one-row-per-pair best-valid relation file for CFD-Net v5.1.

The raw qwen35b relation output is an append-style log: invalid rows may appear
before a later retry succeeds. This script keeps only schema-valid rows and
selects the last valid row per pair_id, then writes a compact QC report.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


RELATION_PRIMARY = {"support", "partial", "conflict", "unrelated"}
FIELD_RISK = {"none", "cross_field_valid", "field_mismatch", "uncertain"}
POLARITIES = {"affirmative", "negative", "uncertain", "not_applicable"}


def read_jsonl_lenient(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    bad: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            text = line.strip()
            if not text:
                continue
            try:
                obj = json.loads(text)
            except json.JSONDecodeError as exc:
                bad.append({"line_no": line_no, "error": str(exc), "line_prefix": text[:300]})
                continue
            obj["_line_no"] = line_no
            rows.append(obj)
    return rows, bad


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def validate_annotation(row: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    pair_id = str(row.get("pair_id") or row.get("input", {}).get("pair_id") or "")
    ann = row.get("annotation")
    if not isinstance(ann, dict):
        return ["annotation_not_object"]
    required = [
        "pair_id",
        "relation_primary",
        "field_risk",
        "query_polarity",
        "candidate_polarity",
        "necessity_for_query",
        "confidence",
        "reason",
    ]
    for field in required:
        if field not in ann:
            errors.append(f"missing:{field}")
    if str(ann.get("pair_id")) != pair_id:
        errors.append("pair_id_mismatch")
    if ann.get("relation_primary") not in RELATION_PRIMARY:
        errors.append("bad_relation_primary")
    if ann.get("field_risk") not in FIELD_RISK:
        errors.append("bad_field_risk")
    if ann.get("query_polarity") not in POLARITIES:
        errors.append("bad_query_polarity")
    if ann.get("candidate_polarity") not in POLARITIES:
        errors.append("bad_candidate_polarity")
    if ann.get("necessity_for_query") not in {1, 2, 3}:
        errors.append("bad_necessity")
    try:
        conf = float(ann.get("confidence"))
        if not (0 <= conf <= 1):
            errors.append("bad_confidence_range")
    except (TypeError, ValueError):
        errors.append("bad_confidence")
    if not str(ann.get("reason", "")).strip():
        errors.append("blank_reason")
    return errors


def normalized_valid_row(row: dict[str, Any], source_path: Path) -> dict[str, Any]:
    out = {k: v for k, v in row.items() if k != "_line_no"}
    ann = dict(out["annotation"])
    ann["confidence"] = float(ann["confidence"])
    ann["necessity_for_query"] = int(ann["necessity_for_query"])
    ann["reason"] = str(ann.get("reason", "")).strip()
    out["annotation"] = ann
    out["valid"] = True
    out["label_source"] = "qwen3.5-35b-a3b"
    out["cleaning"] = {
        "selected_by": "last_schema_valid_row_per_pair_id",
        "source_file": str(source_path),
        "source_line_no": row.get("_line_no"),
    }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--expected-pairs", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--invalid-output", required=True, type=Path)
    ap.add_argument("--report", required=True, type=Path)
    args = ap.parse_args()

    expected_rows, expected_bad = read_jsonl_lenient(args.expected_pairs)
    if expected_bad:
        raise SystemExit(f"Expected-pairs file has bad JSON lines: {len(expected_bad)}")
    expected_ids = [str(r.get("pair_id")) for r in expected_rows if r.get("pair_id") is not None]
    expected_id_set = set(expected_ids)

    rows, bad_json = read_jsonl_lenient(args.input)
    valid_by_pair: dict[str, dict[str, Any]] = {}
    valid_attempts_by_pair: dict[str, int] = defaultdict(int)
    invalid_rows: list[dict[str, Any]] = []
    error_counts: Counter[str] = Counter()
    status_counts: Counter[str] = Counter()

    for row in rows:
        pair_id = str(row.get("pair_id") or row.get("input", {}).get("pair_id") or "")
        status_counts[str(row.get("valid"))] += 1
        errors = validate_annotation(row)
        row_claims_valid = row.get("valid") is True
        if row_claims_valid and not errors and pair_id:
            valid_by_pair[pair_id] = normalized_valid_row(row, args.input)
            valid_attempts_by_pair[pair_id] += 1
        else:
            if not errors and not row_claims_valid:
                errors = ["row_valid_flag_not_true"]
            for err in errors:
                error_counts[err] += 1
            invalid_rows.append(
                {
                    "line_no": row.get("_line_no"),
                    "pair_id": pair_id,
                    "errors": errors,
                    "covered_by_valid": False,
                    "raw_valid_flag": row.get("valid"),
                    "annotation": row.get("annotation"),
                    "input": row.get("input"),
                }
            )

    for row in invalid_rows:
        row["covered_by_valid"] = bool(row.get("pair_id") in valid_by_pair)

    clean_rows = [valid_by_pair[pid] for pid in sorted(valid_by_pair)]
    missing_expected = sorted(expected_id_set - set(valid_by_pair))
    extra_valid = sorted(set(valid_by_pair) - expected_id_set)
    duplicate_valid_ids = sorted(pid for pid, n in valid_attempts_by_pair.items() if n > 1)

    relation_counts = Counter(r["annotation"]["relation_primary"] for r in clean_rows)
    field_risk_counts = Counter(r["annotation"]["field_risk"] for r in clean_rows)
    polarity_counts = Counter()
    necessity_counts = Counter()
    confidence_bins = Counter()
    for r in clean_rows:
        ann = r["annotation"]
        polarity_counts[f"q:{ann['query_polarity']}"] += 1
        polarity_counts[f"c:{ann['candidate_polarity']}"] += 1
        necessity_counts[str(ann["necessity_for_query"])] += 1
        conf = float(ann["confidence"])
        if conf < 0.5:
            confidence_bins["<0.50"] += 1
        elif conf < 0.65:
            confidence_bins["0.50-0.65"] += 1
        elif conf < 0.8:
            confidence_bins["0.65-0.80"] += 1
        else:
            confidence_bins[">=0.80"] += 1

    write_jsonl(args.output, clean_rows)
    write_jsonl(args.invalid_output, invalid_rows)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "input": str(args.input),
        "expected_pairs": str(args.expected_pairs),
        "output": str(args.output),
        "invalid_output": str(args.invalid_output),
        "raw_rows": len(rows),
        "bad_json_lines": len(bad_json),
        "raw_valid_flag_counts": dict(status_counts),
        "expected_pair_count": len(expected_id_set),
        "best_valid_pair_count": len(clean_rows),
        "invalid_row_count": len(invalid_rows),
        "invalid_covered_by_valid": sum(1 for r in invalid_rows if r["covered_by_valid"]),
        "invalid_uncovered": sum(1 for r in invalid_rows if not r["covered_by_valid"]),
        "missing_expected_pair_count": len(missing_expected),
        "extra_valid_pair_count": len(extra_valid),
        "duplicate_valid_pair_count": len(duplicate_valid_ids),
        "duplicate_valid_pair_ids_sample": duplicate_valid_ids[:20],
        "invalid_error_counts": dict(error_counts),
        "relation_primary_counts": dict(relation_counts),
        "field_risk_counts": dict(field_risk_counts),
        "polarity_counts": dict(polarity_counts),
        "necessity_counts": dict(necessity_counts),
        "confidence_bins": dict(confidence_bins),
        "missing_expected_pair_ids_sample": missing_expected[:50],
        "extra_valid_pair_ids_sample": extra_valid[:50],
        "bad_json_sample": bad_json[:5],
    }
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if not missing_expected else 2


if __name__ == "__main__":
    raise SystemExit(main())
