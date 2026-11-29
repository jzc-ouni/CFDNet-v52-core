#!/usr/bin/env python3
"""Build DELTA tensors for CFD-Net v5.2 Neural-Lite.

This stage turns final factor-pair relation labels into model-ready tensors:
  - DELTA embeddings for query/candidate factor text;
  - structural ids: factor type, source field, polarity;
  - pair-level supervision: relation, field risk, polarity, necessity;
  - case-level supervision: official query-candidate relevance label.

Official relevance labels are used only as case-level targets; they are never
stored as factor-pair input features.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


FACTOR_TYPES = [
    "actor",
    "conduct",
    "object",
    "mental_state",
    "circumstance",
    "consequence",
    "legal_basis",
    "procedure_or_remedy",
]
SOURCE_FIELDS = ["fact", "facts", "claims", "reason", "result", "charges", "articles", "mixed", "judgment", "unknown"]
RELATIONS = ["support", "partial", "conflict", "unrelated"]
FIELD_RISKS = ["none", "cross_field_valid", "field_mismatch", "uncertain"]
POLARITIES = ["affirmative", "negative", "uncertain", "not_applicable"]

TYPE_TO_ID = {x: i for i, x in enumerate(FACTOR_TYPES)}
FIELD_TO_ID = {x: i for i, x in enumerate(SOURCE_FIELDS)}
REL_TO_ID = {x: i for i, x in enumerate(RELATIONS)}
FIELD_RISK_TO_ID = {x: i for i, x in enumerate(FIELD_RISKS)}
POL_TO_ID = {x: i for i, x in enumerate(POLARITIES)}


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


def text_key(text: str) -> str:
    return hashlib.sha256(str(text).strip().encode("utf-8")).hexdigest()


def factor_text(factor: dict[str, Any]) -> str:
    pieces = [
        str(factor.get("factor_type", "")),
        str(factor.get("source_field", "")),
        str(factor.get("canonical_text", "")),
        str(factor.get("evidence_text", "")),
    ]
    return " ".join(x for x in pieces if x.strip())


def factor_index(factor: dict[str, Any], fallback: int = -1) -> int:
    if "index" in factor:
        try:
            return int(factor.get("index"))
        except Exception:
            pass
    fid = str(factor.get("factor_id", ""))
    digits = "".join(ch for ch in fid if ch.isdigit())
    return max(0, int(digits) - 1) if digits else fallback


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except Exception:
        return default


def safe_int(value: Any, default: int = 0) -> int:
    try:
        if value is None:
            return default
        return int(value)
    except Exception:
        return default


def load_embedding_cache(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        return {}
    data = np.load(path, allow_pickle=True)
    keys = [str(x) for x in data["keys"].tolist()]
    vectors = data["vectors"].astype("float32")
    return {key: vectors[i] for i, key in enumerate(keys)}


def save_embedding_cache(path: Path, cache: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted(cache)
    if keys:
        vectors = np.stack([cache[k].astype("float16") for k in keys])
    else:
        vectors = np.empty((0, 0), dtype=np.float16)
    np.savez_compressed(path, keys=np.array(keys, dtype=object), vectors=vectors)


@torch.inference_mode()
def encode_missing_texts(
    texts_by_key: dict[str, str],
    cache: dict[str, np.ndarray],
    model_path: str,
    device_name: str,
    batch_size: int,
    max_length: int,
) -> dict[str, np.ndarray]:
    missing = [k for k in sorted(texts_by_key) if k not in cache]
    if not missing:
        print("DELTA cache hit: no missing texts", flush=True)
        return cache
    device = torch.device(device_name if torch.cuda.is_available() or device_name == "cpu" else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    try:
        model = AutoModel.from_pretrained(model_path, dtype=torch.bfloat16, add_pooling_layer=False)
    except TypeError:
        model = AutoModel.from_pretrained(model_path, torch_dtype=torch.bfloat16, add_pooling_layer=False)
    model.eval().to(device)
    for start in range(0, len(missing), batch_size):
        keys = missing[start : start + batch_size]
        texts = [texts_by_key[k] for k in keys]
        tokens = tokenizer(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        tokens = {k: v.to(device) for k, v in tokens.items()}
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            hidden = model(**tokens).last_hidden_state[:, 0]
        vectors = hidden.float().cpu().numpy()
        for key, vec in zip(keys, vectors, strict=True):
            cache[key] = vec.astype("float32")
        print(f"encoded DELTA texts {min(start + len(keys), len(missing))}/{len(missing)}", flush=True)
    return cache


def build_case_map(selection_rows: list[dict[str, Any]]) -> tuple[list[tuple[str, str]], dict[tuple[str, str], int], np.ndarray, np.ndarray]:
    cases: list[tuple[str, str]] = []
    labels: list[float] = []
    for row in selection_rows:
        key = (str(row.get("qid")), str(row.get("candidate_id")))
        cases.append(key)
        labels.append(safe_float(row.get("relevance_label"), 0.0))
    case_to_id = {key: i for i, key in enumerate(cases)}
    qids = np.array([key[0] for key in cases], dtype=object)
    return cases, case_to_id, np.asarray(labels, dtype=np.float32), qids


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection", required=True, type=Path)
    ap.add_argument("--relation-labels", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--report", required=True, type=Path)
    ap.add_argument("--embedding-cache", default="caches/lecardv2_train_delta_factor_embeddings_v52_protocolB.npz", type=Path)
    ap.add_argument("--model", default="/root/workspace/models/DELTA_CH")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--max-length", type=int, default=128)
    ap.add_argument("--max-query-factors", type=int, default=8)
    args = ap.parse_args()

    selections = read_jsonl(args.selection)
    relation_rows = read_jsonl(args.relation_labels)
    cases, case_to_id, case_labels, case_qids = build_case_map(selections)

    texts: dict[str, str] = {}
    for row in relation_rows:
        inp = row.get("input") or {}
        for side in ("query_factor", "candidate_factor"):
            text = factor_text(inp.get(side) or {})
            if text.strip():
                texts[text_key(text)] = text

    cache = load_embedding_cache(args.embedding_cache)
    cache = encode_missing_texts(texts, cache, args.model, args.device, args.batch_size, args.max_length)
    save_embedding_cache(args.embedding_cache, cache)
    if not cache:
        raise SystemExit("No DELTA embeddings were produced.")
    dim = int(next(iter(cache.values())).shape[0])

    n_pairs = len(relation_rows)
    q_emb = np.zeros((n_pairs, dim), dtype=np.float32)
    c_emb = np.zeros((n_pairs, dim), dtype=np.float32)
    case_id = np.zeros((n_pairs,), dtype=np.int64)
    q_factor_index = np.zeros((n_pairs,), dtype=np.int64)
    q_importance = np.zeros((n_pairs,), dtype=np.float32)
    q_type = np.zeros((n_pairs,), dtype=np.int64)
    c_type = np.zeros((n_pairs,), dtype=np.int64)
    q_field = np.zeros((n_pairs,), dtype=np.int64)
    c_field = np.zeros((n_pairs,), dtype=np.int64)
    rel_y = np.zeros((n_pairs,), dtype=np.int64)
    field_y = np.zeros((n_pairs,), dtype=np.int64)
    q_pol_y = np.zeros((n_pairs,), dtype=np.int64)
    c_pol_y = np.zeros((n_pairs,), dtype=np.int64)
    necessity_y = np.zeros((n_pairs,), dtype=np.int64)
    pair_ids: list[str] = []

    missing_cases = 0
    label_source_counts: Counter[str] = Counter()
    relation_counts: Counter[str] = Counter()
    for i, row in enumerate(relation_rows):
        inp = row.get("input") or {}
        ann = row.get("annotation") or {}
        qid = str(row.get("qid") or inp.get("qid"))
        cid = str(row.get("candidate_id") or inp.get("candidate_id"))
        key = (qid, cid)
        if key not in case_to_id:
            missing_cases += 1
            continue
        qf = inp.get("query_factor") or {}
        cf = inp.get("candidate_factor") or {}
        q_text = factor_text(qf)
        c_text = factor_text(cf)
        q_emb[i] = cache[text_key(q_text)]
        c_emb[i] = cache[text_key(c_text)]
        case_id[i] = case_to_id[key]
        q_factor_index[i] = max(0, min(args.max_query_factors - 1, factor_index(qf, 0)))
        q_importance[i] = max(1.0, min(3.0, safe_float(qf.get("importance"), safe_float(ann.get("necessity_for_query"), 1.0))))
        q_type[i] = TYPE_TO_ID.get(str(qf.get("factor_type", "")), 0)
        c_type[i] = TYPE_TO_ID.get(str(cf.get("factor_type", "")), 0)
        q_field[i] = FIELD_TO_ID.get(str(qf.get("source_field", "unknown")), FIELD_TO_ID["unknown"])
        c_field[i] = FIELD_TO_ID.get(str(cf.get("source_field", "unknown")), FIELD_TO_ID["unknown"])
        rel = str(ann.get("relation_primary"))
        field = str(ann.get("field_risk"))
        qp = str(ann.get("query_polarity"))
        cp = str(ann.get("candidate_polarity"))
        rel_y[i] = REL_TO_ID.get(rel, REL_TO_ID["unrelated"])
        field_y[i] = FIELD_RISK_TO_ID.get(field, FIELD_RISK_TO_ID["uncertain"])
        q_pol_y[i] = POL_TO_ID.get(qp, POL_TO_ID["uncertain"])
        c_pol_y[i] = POL_TO_ID.get(cp, POL_TO_ID["uncertain"])
        necessity_y[i] = max(0, min(2, safe_int(ann.get("necessity_for_query"), 1) - 1))
        pair_ids.append(str(row.get("pair_id")))
        label_source_counts[str(row.get("label_source"))] += 1
        relation_counts[rel] += 1

    # Query-factor importance matrix for aggregation.
    num_cases = len(cases)
    max_q = args.max_query_factors
    case_q_importance = np.zeros((num_cases, max_q), dtype=np.float32)
    case_q_seen = np.zeros((num_cases, max_q), dtype=bool)
    for cid_i, qidx, imp in zip(case_id, q_factor_index, q_importance, strict=True):
        case_q_importance[cid_i, qidx] = max(case_q_importance[cid_i, qidx], imp)
        case_q_seen[cid_i, qidx] = True

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        q_emb=q_emb.astype(np.float16),
        c_emb=c_emb.astype(np.float16),
        case_id=case_id,
        q_factor_index=q_factor_index,
        q_importance=q_importance,
        q_type=q_type,
        c_type=c_type,
        q_field=q_field,
        c_field=c_field,
        rel_y=rel_y,
        field_y=field_y,
        q_pol_y=q_pol_y,
        c_pol_y=c_pol_y,
        necessity_y=necessity_y,
        case_labels=case_labels,
        case_qids=case_qids,
        case_candidate_ids=np.array([key[1] for key in cases], dtype=object),
        case_q_importance=case_q_importance,
        case_q_seen=case_q_seen,
        pair_ids=np.array(pair_ids, dtype=object),
        relations=np.array(RELATIONS, dtype=object),
        field_risks=np.array(FIELD_RISKS, dtype=object),
        polarities=np.array(POLARITIES, dtype=object),
        factor_types=np.array(FACTOR_TYPES, dtype=object),
        source_fields=np.array(SOURCE_FIELDS, dtype=object),
    )
    report = {
        "selection": str(args.selection),
        "relation_labels": str(args.relation_labels),
        "output": str(args.output),
        "embedding_cache": str(args.embedding_cache),
        "delta_model": args.model,
        "embedding_dim": dim,
        "unique_texts": len(texts),
        "cache_size": len(cache),
        "pair_rows": n_pairs,
        "case_rows": len(cases),
        "missing_cases": missing_cases,
        "label_source_counts": dict(label_source_counts),
        "relation_counts": dict(relation_counts),
        "label_counts": dict(Counter(str(int(x)) for x in case_labels)),
        "protocol": "v5.2_protocolB_neural_lite_tensors",
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
