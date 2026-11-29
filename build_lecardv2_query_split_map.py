#!/usr/bin/env python3
"""Build a robust LeCaRDv2 official query split map.

Why this exists:
- `query/query.json` is the canonical source for official numeric query IDs.
- `query/train_query.json` is JSONL and contains official `id` values for train.
- `query/test_query.json` contains internal IDs like "00000"; these are not the
  official qids used by qrels/ranking_pool.
- `label/test_relevence.json` first column contains official test qids. Its first
  appearance order mostly maps to the order of `test_query.json`, but this copy
  has one official test qid that is present in qrels and missing from
  test_query.json. Therefore all downstream pipelines should use `query/query.json`
  by official `id`.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


def read_query_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            qid = row.get("id", row.get("qid"))
            if qid is None:
                raise ValueError(f"missing id/qid in {path}:{line_no}")
            rows[str(qid)] = row
    return rows


def read_test_query_list(path: Path) -> list[dict[str, Any]]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, list):
        raise ValueError(f"{path} must be a JSON list")
    return obj


def read_qrels_first_order(path: Path) -> list[str]:
    order: list[str] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 4:
                continue
            qid = str(parts[0])
            if qid not in seen:
                seen.add(qid)
                order.append(qid)
    return order


def prefix_match(a: str, b: str, n: int = 300) -> bool:
    return (a or "")[:n] == (b or "")[:n]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lecard-root", type=Path, default=Path("/root/workspace/LeCaRDv2-main"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()

    root = args.lecard_root
    all_queries = read_query_jsonl(root / "query" / "query.json")
    train_queries = read_query_jsonl(root / "query" / "train_query.json")
    test_query_internal = read_test_query_list(root / "query" / "test_query.json")
    test_order = read_qrels_first_order(root / "label" / "test_relevence.json")
    train_qids = set(train_queries)
    test_qids = set(test_order)

    if train_qids & test_qids:
        raise SystemExit(f"train/test overlap: {sorted(train_qids & test_qids)[:20]}")

    # Map test_query.json internal rows to official qids by text, not by internal qid.
    prefix_to_official: dict[str, str] = {}
    duplicate_prefixes = Counter()
    for qid, row in all_queries.items():
        pref = str(row.get("query", ""))[:500]
        duplicate_prefixes[pref] += 1
        prefix_to_official[pref] = qid

    internal_by_official: dict[str, dict[str, Any]] = {}
    unmatched_test_internal: list[dict[str, Any]] = []
    for idx, row in enumerate(test_query_internal):
        text = str(row.get("fact", ""))
        official_qid = prefix_to_official.get(text[:500])
        if official_qid is None:
            # Fallback to shorter prefix search.
            for qid, qrow in all_queries.items():
                if prefix_match(text, str(qrow.get("query", "")), 200):
                    official_qid = qid
                    break
        if official_qid is None:
            unmatched_test_internal.append({"test_query_index": idx, "test_query_internal_qid": row.get("qid")})
            continue
        internal_by_official[official_qid] = {
            "test_query_index": idx,
            "test_query_internal_qid": str(row.get("qid")),
            "test_query_text_prefix_matches_query_json": prefix_match(text, str(all_queries[official_qid].get("query", "")), 300),
        }

    test_order_pos = {qid: i for i, qid in enumerate(test_order)}
    rows: list[dict[str, Any]] = []
    for qid in sorted(all_queries, key=lambda x: int(x) if x.isdigit() else x):
        if qid in train_qids:
            split = "train"
        elif qid in test_qids:
            split = "test"
        else:
            split = "unknown"
        qrow = all_queries[qid]
        item = {
            "official_qid": qid,
            "split": split,
            "query_text_source": "query/query.json",
            "has_query_json": True,
            "query_text_chars": len(str(qrow.get("query", ""))),
            "fact_text_chars": len(str(qrow.get("fact", ""))),
            "test_qrels_first_order": test_order_pos.get(qid),
            "test_query_internal_qid": None,
            "test_query_index": None,
            "test_query_text_prefix_matches_query_json": None,
            "note": "",
        }
        if qid in internal_by_official:
            item.update(internal_by_official[qid])
        elif split == "test":
            item["note"] = "present in test_relevence/query.json but missing from test_query.json"
        rows.append(item)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    split_counts = Counter(row["split"] for row in rows)
    test_missing_internal = [row["official_qid"] for row in rows if row["split"] == "test" and row["test_query_internal_qid"] is None]
    test_order_mismatch = []
    for row in rows:
        if row["split"] == "test" and row["test_query_index"] is not None:
            if row["test_query_index"] != row["test_qrels_first_order"]:
                test_order_mismatch.append(
                    {
                        "official_qid": row["official_qid"],
                        "test_query_index": row["test_query_index"],
                        "test_qrels_first_order": row["test_qrels_first_order"],
                    }
                )

    report = {
        "lecard_root": str(root),
        "output": str(args.output),
        "all_query_count": len(all_queries),
        "train_query_count": len(train_qids),
        "test_qrels_unique_count": len(test_qids),
        "test_query_internal_count": len(test_query_internal),
        "split_counts": dict(split_counts),
        "unmatched_test_internal_count": len(unmatched_test_internal),
        "unmatched_test_internal": unmatched_test_internal[:20],
        "test_qids_missing_from_test_query_json_count": len(test_missing_internal),
        "test_qids_missing_from_test_query_json": test_missing_internal,
        "test_order_mismatch_count": len(test_order_mismatch),
        "test_order_mismatch_sample": test_order_mismatch[:30],
        "duplicate_query_prefix_count": sum(1 for _, c in duplicate_prefixes.items() if c > 1),
        "note": "Downstream query text should be loaded from query/query.json by official_qid. test_query.json internal qid values like 00000 are not official qids.",
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
