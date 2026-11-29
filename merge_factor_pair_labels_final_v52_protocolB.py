#!/usr/bin/env python3
"""Merge CFD-Net v5.2 Protocol B factor-pair relation labels.

Inputs:
  - qwen35B v5.2 best_valid relation labels for every selected factor pair;
  - optional qwen397B v5.2 arbitration labels for a subset of pair_ids.

Protocol-B hygiene:
  - final relation supervision must not carry candidate_label, label_bucket,
    official_rank, selection_policy, or label-aware risk names;
  - 397B overrides 35B only for valid arbitration rows with matching pair_id;
  - official relevance labels are joined later only as training targets at the
    query-candidate level, never as factor-pair label inputs.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


LEAK_KEYS = {
    "candidate_label",
    "label_bucket",
    "official_rank",
    "official_rank_score",
    "selection_policy",
    "hard_low_label_high_lexical_sim",
    "support_on_low_label_candidate",
}


def read_jsonl(path: Path | None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path or not path.exists():
        return rows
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


def scrub(value: Any) -> Any:
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if k in LEAK_KEYS:
                continue
            if any(term in k for term in ("candidate_label", "label_bucket", "official_rank")):
                continue
            out[k] = scrub(v)
        return out
    if isinstance(value, list):
        return [scrub(x) for x in value]
    return value


def contains_leak_term(value: Any) -> list[str]:
    text = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return sorted([k for k in LEAK_KEYS if k in text])


def annotation_from_arbitration(row: dict[str, Any]) -> dict[str, Any] | None:
    ann = row.get("annotation") or row.get("qwen397b_annotation")
    return ann if isinstance(ann, dict) else None


def pair_id_from_row(row: dict[str, Any]) -> str:
    return str(row.get("pair_id") or row.get("input", {}).get("pair_id") or "")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--best-valid", required=True, type=Path)
    ap.add_argument("--arbitration", type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--report", required=True, type=Path)
    args = ap.parse_args()

    base_rows = read_jsonl(args.best_valid)
    arb_rows = read_jsonl(args.arbitration)

    arb_by_pair: dict[str, dict[str, Any]] = {}
    invalid_arb_rows = 0
    duplicate_arb = 0
    for row in arb_rows:
        pid = pair_id_from_row(row)
        ann = annotation_from_arbitration(row)
        if not pid or not ann or row.get("valid") is not True:
            invalid_arb_rows += 1
            continue
        if pid in arb_by_pair:
            duplicate_arb += 1
        arb_by_pair[pid] = row

    final_rows: list[dict[str, Any]] = []
    source_counts: Counter[str] = Counter()
    relation_counts: Counter[str] = Counter()
    field_risk_counts: Counter[str] = Counter()
    polarity_counts: Counter[str] = Counter()
    changed_counts: Counter[str] = Counter()
    base_pair_ids: set[str] = set()
    leak_hits_after_scrub: Counter[str] = Counter()

    for row in base_rows:
        pid = pair_id_from_row(row)
        if not pid:
            raise SystemExit("Encountered best_valid row without pair_id")
        base_pair_ids.add(pid)
        base_ann = row.get("annotation")
        arb = arb_by_pair.get(pid)
        arb_ann = annotation_from_arbitration(arb) if arb else None
        if arb_ann:
            final_ann = arb_ann
            label_source = "qwen397b_arbitration"
        else:
            final_ann = base_ann
            label_source = "qwen35b_best_valid"

        if not isinstance(final_ann, dict):
            raise SystemExit(f"Missing final annotation for pair_id={pid}")

        clean_input = scrub(row.get("input", {}))
        out = {
            "pair_id": pid,
            "qid": row.get("input", {}).get("qid"),
            "candidate_id": row.get("input", {}).get("candidate_id"),
            "input": clean_input,
            "annotation": final_ann,
            "label_source": label_source,
            "qwen35b_annotation": base_ann,
            "qwen397b_arbitration": arb_ann,
            "schema_version": "v2.1",
            "protocol": "v5.2_protocolB",
            "valid": True,
        }
        leaks = contains_leak_term(out)
        for term in leaks:
            leak_hits_after_scrub[term] += 1
        final_rows.append(out)

        source_counts[label_source] += 1
        relation_counts[str(final_ann.get("relation_primary"))] += 1
        field_risk_counts[str(final_ann.get("field_risk"))] += 1
        polarity_counts[f"q:{final_ann.get('query_polarity')}"] += 1
        polarity_counts[f"c:{final_ann.get('candidate_polarity')}"] += 1
        if arb_ann and isinstance(base_ann, dict):
            for key in ("relation_primary", "field_risk", "query_polarity", "candidate_polarity", "necessity_for_query"):
                if base_ann.get(key) != arb_ann.get(key):
                    changed_counts[f"{key}:{base_ann.get(key)}->{arb_ann.get(key)}"] += 1

    extra_arb = sorted(set(arb_by_pair) - base_pair_ids)
    if extra_arb:
        raise SystemExit(f"Arbitration rows not in best_valid: {extra_arb[:10]}")
    if leak_hits_after_scrub:
        raise SystemExit(f"Leakage terms remain after scrub: {dict(leak_hits_after_scrub)}")

    write_jsonl(args.output, final_rows)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "protocol": "v5.2_protocolB",
        "best_valid": str(args.best_valid),
        "arbitration": str(args.arbitration) if args.arbitration else None,
        "output": str(args.output),
        "base_rows": len(base_rows),
        "arbitration_rows": len(arb_rows),
        "invalid_arbitration_rows_ignored": invalid_arb_rows,
        "duplicate_arbitration_rows_overwritten": duplicate_arb,
        "arbitration_used": source_counts.get("qwen397b_arbitration", 0),
        "final_rows": len(final_rows),
        "label_source_counts": dict(source_counts),
        "relation_primary_counts": dict(relation_counts),
        "field_risk_counts": dict(field_risk_counts),
        "polarity_counts": dict(polarity_counts),
        "changed_counts_top50": changed_counts.most_common(50),
        "leakage_terms_after_scrub": dict(leak_hits_after_scrub),
    }
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
