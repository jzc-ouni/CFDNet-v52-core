#!/usr/bin/env python3
"""Build deduplicated case/factor extraction tasks from a selection JSONL."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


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
                raise RuntimeError(f"bad JSON at {path}:{line_no}: {exc}") from exc
    return rows


def load_queries(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path):
        qid = row.get("id", row.get("qid"))
        if qid is not None:
            out[str(qid)] = row
    return out


def load_candidate(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def build_candidate_index(root: Path) -> dict[str, Path]:
    """Index candidate json files once.

    Avoid per-candidate recursive glob: candidate_55192 is large, and repeated
    globbing can turn a tiny preparation step into a minutes-long crawl.
    """
    out: dict[str, Path] = {}
    for dirname in ("candidate_55192", "candiate_558"):
        directory = root / "candidate" / dirname
        if not directory.exists():
            continue
        for path in directory.glob("*.json"):
            out.setdefault(path.stem, path)
    return out


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection", required=True, type=Path)
    ap.add_argument("--lecard-root", type=Path, default=Path("/root/workspace/LeCaRDv2-main"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--report", required=True, type=Path)
    args = ap.parse_args()

    selection = read_jsonl(args.selection)
    queries = load_queries(args.lecard_root / "query" / "query.json")
    candidate_index = build_candidate_index(args.lecard_root)

    qids = sorted({str(row["qid"]) for row in selection}, key=lambda x: int(x) if x.isdigit() else x)
    cids = sorted({str(row["candidate_id"]) for row in selection}, key=lambda x: int(x) if x.isdigit() else x)

    rows: list[dict[str, Any]] = []
    missing_queries: list[str] = []
    missing_candidates: list[str] = []

    for qid in qids:
        qrow = queries.get(qid)
        if not qrow:
            missing_queries.append(qid)
            continue
        text = str(qrow.get("query") or qrow.get("fact") or "")
        fact = str(qrow.get("fact") or "")
        rows.append(
            {
                "case_uid": f"query:{qid}",
                "official_qid": int(qid) if qid.isdigit() else qid,
                "role": "query",
                "split": args.split,
                "text": text,
                "text_chars": len(text),
                "fact_chars": len(fact),
                "text_field": "query",
                "text_source": str(args.lecard_root / "query" / "query.json"),
            }
        )

    for cid in cids:
        path = candidate_index.get(cid)
        if path is None:
            missing_candidates.append(cid)
            continue
        crow = load_candidate(path)
        text = str(crow.get("qw") or crow.get("fact") or "")
        fact = str(crow.get("fact") or "")
        rows.append(
            {
                "case_uid": f"candidate:{cid}",
                "candidate_id": int(cid) if cid.isdigit() else cid,
                "role": "candidate",
                "split": args.split,
                "text": text,
                "text_chars": len(text),
                "fact_chars": len(fact),
                "text_field": "qw" if crow.get("qw") else "fact",
                "text_source": str(path),
            }
        )

    if missing_queries or missing_candidates:
        raise SystemExit(
            f"missing query/candidate texts: queries={missing_queries[:20]} candidates={missing_candidates[:20]}"
        )

    write_jsonl(args.output, rows)
    role_counts = Counter(row["role"] for row in rows)
    report = {
        "selection": str(args.selection),
        "output": str(args.output),
        "split": args.split,
        "selection_rows": len(selection),
        "unique_query_count": len(qids),
        "unique_candidate_count": len(cids),
        "task_rows": len(rows),
        "role_counts": dict(role_counts),
        "text_chars": {
            "min": min((row["text_chars"] for row in rows), default=0),
            "max": max((row["text_chars"] for row in rows), default=0),
            "avg": sum(row["text_chars"] for row in rows) / max(1, len(rows)),
        },
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
