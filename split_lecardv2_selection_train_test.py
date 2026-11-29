#!/usr/bin/env python3
"""Split LeCaRDv2 candidate selection into official train/test query-id subsets.

Important LeCaRDv2 quirk:
- query/test_query.json has internal qid values like "00000"; those do not align
  with label/ranking_pool.json or qrels.
- Official ranking/qrels query ids are numeric IDs. In this copy, official test
  query IDs are the first column of label/test_relevence.json.
- Official train query IDs are from query/train_query.json line-wise JSON field
  "id" (or all ranking-pool IDs minus test qrels IDs as a fallback).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def read_qrels_qids(path: Path) -> set[str]:
    qids: set[str] = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 4:
                qids.add(str(parts[0]))
    return qids


def read_train_query_ids(path: Path) -> set[str]:
    qids: set[str] = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            qid = row.get("id", row.get("qid"))
            if qid is not None:
                qids.add(str(qid))
    return qids


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "rows": len(rows),
        "query_count": len({r["qid"] for r in rows}),
        "candidate_count": len({r["candidate_id"] for r in rows}),
        "label_counts": {str(k): v for k, v in sorted(Counter(r["relevance_label"] for r in rows).items())},
        "bucket_counts": dict(Counter(r["label_bucket"] for r in rows)),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", required=True, type=Path)
    parser.add_argument("--lecard-root", type=Path, default=Path("/root/workspace/LeCaRDv2-main"))
    parser.add_argument("--train-query", type=Path, default=None)
    parser.add_argument("--test-qrels", type=Path, default=None)
    parser.add_argument("--train-output", required=True, type=Path)
    parser.add_argument("--test-output", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()

    root = args.lecard_root
    train_query_path = args.train_query or root / "query" / "train_query.json"
    test_qrels_path = args.test_qrels or root / "label" / "test_relevence.json"

    rows = read_jsonl(args.selection)
    selection_qids = {str(r["qid"]) for r in rows}
    train_qids = read_train_query_ids(train_query_path)
    test_qids = read_qrels_qids(test_qrels_path)

    overlap = train_qids & test_qids
    if overlap:
        raise SystemExit(f"Train/test qid overlap is not allowed: {sorted(overlap)[:20]}")

    train_rows = [r | {"official_split": "train"} for r in rows if str(r["qid"]) in train_qids]
    test_rows = [r | {"official_split": "test"} for r in rows if str(r["qid"]) in test_qids]
    unknown_rows = [r for r in rows if str(r["qid"]) not in train_qids and str(r["qid"]) not in test_qids]

    write_jsonl(args.train_output, train_rows)
    write_jsonl(args.test_output, test_rows)

    report = {
        "selection": str(args.selection),
        "train_query_path": str(train_query_path),
        "test_qrels_path": str(test_qrels_path),
        "train_output": str(args.train_output),
        "test_output": str(args.test_output),
        "selection_query_count": len(selection_qids),
        "train_qid_count": len(train_qids),
        "test_qid_count": len(test_qids),
        "train_qids_missing_from_selection_count": len(train_qids - selection_qids),
        "test_qids_missing_from_selection_count": len(test_qids - selection_qids),
        "selection_qids_in_neither_split_count": len({str(r["qid"]) for r in unknown_rows}),
        "train": summarize(train_rows),
        "test": summarize(test_rows),
        "unknown_rows": len(unknown_rows),
        "sample_train_qids_missing": sorted(train_qids - selection_qids, key=lambda x: int(x) if x.isdigit() else x)[:20],
        "sample_test_qids_missing": sorted(test_qids - selection_qids, key=lambda x: int(x) if x.isdigit() else x)[:20],
        "sample_unknown_qids": sorted({str(r["qid"]) for r in unknown_rows}, key=lambda x: int(x) if x.isdigit() else x)[:20],
        "note": "test_query.json internal qid values like 00000 are not used for this split; test ids come from label/test_relevence.json first column.",
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
