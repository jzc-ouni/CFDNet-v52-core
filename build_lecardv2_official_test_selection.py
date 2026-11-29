#!/usr/bin/env python3
"""Build the full official LeCaRDv2 test query-candidate selection.

This script uses the official test qrels file directly:
  label/test_relevence.json

Important dataset quirk:
  query/test_query.json contains internal qid values such as "00000"; these are
  not the official qids used by qrels. Therefore downstream code should use the
  first column of test_relevence.json as qid and load query text from
  query/query.json by the numeric official id.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


def label_bucket(label: int) -> str:
    if label in {0, 1}:
        return "low01"
    if label in {2, 3}:
        return "positive23"
    return "other"


def read_qrels(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    q_rank: dict[str, int] = Counter()
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            parts = line.strip().split()
            if not parts:
                continue
            if len(parts) < 4:
                raise ValueError(f"bad qrels line {path}:{line_no}: {line!r}")
            qid, _unused, docid, rel = parts[:4]
            qid = str(qid)
            docid = str(docid)
            label = int(rel)
            q_rank[qid] += 1
            rows.append(
                {
                    "qid": qid,
                    "candidate_id": docid,
                    "official_rank": q_rank[qid],
                    "relevance_label": label,
                    "label_bucket": label_bucket(label),
                    "official_split": "test",
                    "selection_policy": {
                        "source": "LeCaRDv2-main/label/test_relevence.json",
                        "scope": "official_test_all_labeled_candidates",
                        "note": "all qid-candidate rows from official test qrels; labels are used only for final evaluation, not for factor-pair selection or LLM prompts",
                    },
                }
            )
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lecard-root", type=Path, default=Path("/root/workspace/LeCaRDv2-main"))
    ap.add_argument("--qrels", type=Path, default=None)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--report", required=True, type=Path)
    args = ap.parse_args()

    qrels = args.qrels or args.lecard_root / "label" / "test_relevence.json"
    rows = read_qrels(qrels)
    label_counts = Counter(row["relevance_label"] for row in rows)
    per_query_counts = Counter()
    for row in rows:
        per_query_counts[row["qid"]] += 1

    write_jsonl(args.output, rows)
    report = {
        "qrels": str(qrels),
        "output": str(args.output),
        "candidate_pairs": len(rows),
        "query_count": len(per_query_counts),
        "candidate_count": len({row["candidate_id"] for row in rows}),
        "label_counts": {str(k): label_counts[k] for k in sorted(label_counts)},
        "rows_per_query_counts": {str(k): v for k, v in sorted(Counter(per_query_counts.values()).items())},
        "first_qids": list(per_query_counts.keys())[:20],
        "protocol": "official_test_all_labeled_candidates",
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
