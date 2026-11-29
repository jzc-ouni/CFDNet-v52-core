#!/usr/bin/env python3
"""Build CAIL2022 v5.2 Protocol B factor-pair relation annotation tasks.

Protocol boundary:
- query-candidate pool construction may use official relevance labels, because
  it defines the judged evaluation/training pool;
- factor-pair selection inside each selected query-candidate pair is label-agnostic;
- official relevance labels, label buckets, ranks, and selection policies are not
  written into the LLM-visible pair tasks.

This CAIL2022 adapter intentionally uses explicit ``query_case_uid`` and
``candidate_case_uid`` from the selection file instead of reconstructing ids.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any


NEGATION_RE = re.compile(
    r"(未|无|没有|不能认定|未能认定|不能证明|未证明|证据不足|不予认定|不予采信|否认|辩称|尚未|并非|不是)"
)

ROLE_CLASSES = {
    "organizer": re.compile(r"(组织|纠集|召集|首要分子|实际控制|开设|经营|管理)"),
    "participant": re.compile(r"(参与|参加|帮助|协助|介绍|接应|望风|从事|受雇)"),
    "principal": re.compile(r"(主犯|主要作用|首要)"),
    "accomplice": re.compile(r"(从犯|次要作用|辅助作用|帮助作用)"),
    "instigator": re.compile(r"(教唆|指使|授意)"),
    "victim": re.compile(r"(被害人|受害人)"),
    "defendant": re.compile(r"(被告人|犯罪嫌疑人|行为人)"),
}

CHARGE_RE = re.compile(r"[\u4e00-\u9fa5]{2,20}罪|刑法第[一二三四五六七八九十百千万零0-9]+条|第[0-9]{2,4}条")

DEGREE_CLASSES = {
    "amount_large": re.compile(r"(数额较大|金额较大|较大)"),
    "amount_huge": re.compile(r"(数额巨大|金额巨大|巨大)"),
    "amount_extreme": re.compile(r"(数额特别巨大|金额特别巨大|特别巨大)"),
    "minor_injury": re.compile(r"(轻微伤)"),
    "light_injury": re.compile(r"(轻伤)"),
    "serious_injury": re.compile(r"(重伤)"),
    "serious": re.compile(r"(情节严重|后果严重|恶劣)"),
    "especially_serious": re.compile(r"(情节特别严重|后果特别严重|特别恶劣)"),
    "attempted": re.compile(r"(未遂)"),
    "completed": re.compile(r"(既遂)"),
    "suspended": re.compile(r"(中止)"),
    "preparation": re.compile(r"(预备)"),
}

AMOUNT_NUMBER_RE = re.compile(r"([0-9０-９]+(?:\.[0-9０-９]+)?)\s*(?:余)?\s*(元|万元|千元|亿元|克|千克|公斤)")

LEAK_FIELD_PARTS = ("label", "relevance", "gold", "qrel", "rank", "bucket", "policy")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"Invalid JSONL at {path}:{line_no}: {exc}") from exc
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def compact_text(text: str, limit: int = 180) -> str:
    return re.sub(r"\s+", "", str(text or ""))[:limit]


def factor_text(factor: dict[str, Any]) -> str:
    return " ".join(
        str(factor.get(key, "")).strip()
        for key in ("canonical_text", "evidence_text")
        if str(factor.get(key, "")).strip()
    )


def char_bigrams(text: str) -> set[str]:
    text = compact_text(text)
    if len(text) <= 1:
        return {text} if text else set()
    return {text[i : i + 2] for i in range(len(text) - 1)}


def lexical_similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    aa, bb = compact_text(a), compact_text(b)
    seq = SequenceMatcher(None, aa, bb).ratio()
    ba, bb2 = char_bigrams(aa), char_bigrams(bb)
    jac = len(ba & bb2) / len(ba | bb2) if ba and bb2 else 0.0
    return round(0.55 * seq + 0.45 * jac, 6)


def classes_in(text: str, classes: dict[str, re.Pattern[str]]) -> set[str]:
    return {name for name, pat in classes.items() if pat.search(text)}


def charge_set(text: str) -> set[str]:
    return {m.group(0) for m in CHARGE_RE.finditer(text)}


def amount_numbers(text: str) -> set[str]:
    return {m.group(0) for m in AMOUNT_NUMBER_RE.finditer(text)}


def factor_importance(factor: dict[str, Any]) -> int:
    try:
        return int(factor.get("importance", 1))
    except (TypeError, ValueError):
        return 1


def factor_compact(factor: dict[str, Any], index: int) -> dict[str, Any]:
    return {
        "index": index,
        "factor_id": factor.get("factor_id", f"f{index + 1}"),
        "factor_type": factor.get("factor_type", "unknown"),
        "canonical_text": factor.get("canonical_text", ""),
        "importance": factor.get("importance", None),
        "source_field": factor.get("source_field", "unknown"),
        "evidence_text": factor.get("evidence_text", ""),
    }


def risk_groups(qf: dict[str, Any], cf: dict[str, Any], sim: float, min_risk_sim: float) -> list[str]:
    groups: list[str] = []
    qt = factor_text(qf)
    ct = factor_text(cf)
    qtype = str(qf.get("factor_type", ""))
    ctype = str(cf.get("factor_type", ""))
    qfield = str(qf.get("source_field", ""))
    cfield = str(cf.get("source_field", ""))
    q_neg = bool(NEGATION_RE.search(qt))
    c_neg = bool(NEGATION_RE.search(ct))
    q_roles = classes_in(qt, ROLE_CLASSES)
    c_roles = classes_in(ct, ROLE_CLASSES)
    q_degrees = classes_in(qt, DEGREE_CLASSES)
    c_degrees = classes_in(ct, DEGREE_CLASSES)
    q_charges = charge_set(qt)
    c_charges = charge_set(ct)
    q_amounts = amount_numbers(qt)
    c_amounts = amount_numbers(ct)

    if factor_importance(qf) >= 3:
        groups.append("critical_query_factor")
    if sim >= min_risk_sim and (q_neg ^ c_neg):
        groups.append("negation_or_denial_risk")
    if sim >= min(0.20, min_risk_sim) and q_roles and c_roles and q_roles != c_roles:
        groups.append("role_mismatch_risk")
    if sim >= min(0.20, min_risk_sim) and q_charges and c_charges and q_charges != c_charges:
        groups.append("charge_or_article_mismatch_risk")
    if sim >= min(0.20, min_risk_sim) and q_degrees and c_degrees and q_degrees != c_degrees:
        groups.append("amount_degree_mismatch_risk")
    if sim >= min(0.20, min_risk_sim) and q_amounts and c_amounts and q_amounts != c_amounts:
        groups.append("numeric_amount_mismatch_risk")
    if sim >= min_risk_sim and qfield and cfield and qfield != cfield:
        groups.append("field_mismatch_risk")
    if sim >= min_risk_sim and qtype and ctype and qtype != ctype:
        groups.append("type_mismatch_risk")
    return groups


def load_latest_ok_cases(path: Path) -> dict[str, dict[str, Any]]:
    cases: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path):
        uid = str(row.get("case_uid") or row.get("case_id") or "")
        if row.get("status") == "ok" and uid:
            cases[uid] = row
    return cases


def choose_pairs(
    pair_rows: list[dict[str, Any]],
    *,
    topk_base: int,
    topk_fill: int,
    max_pairs: int,
    min_risk_sim: float,
) -> tuple[list[dict[str, Any]], Counter[str]]:
    chosen: dict[str, str] = {}
    by_qi: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for pair in pair_rows:
        by_qi[int(pair["query_factor"]["index"])].append(pair)

    for pool in by_qi.values():
        pool.sort(key=lambda item: (-float(item["similarity_lexical"]), item["pair_id"]))
        for item in pool[:topk_base]:
            chosen.setdefault(item["pair_id"], "topk_base")

    risk_pool = [
        item
        for item in pair_rows
        if float(item["similarity_lexical"]) >= min(0.20, min_risk_sim)
        and any(group != "critical_query_factor" for group in item["groups"])
    ]
    risk_pool.sort(
        key=lambda item: (
            -len([g for g in item["groups"] if g != "critical_query_factor"]),
            -float(item["similarity_lexical"]),
            item["pair_id"],
        )
    )
    for item in risk_pool:
        if len(chosen) >= max_pairs:
            break
        chosen.setdefault(item["pair_id"], "legal_risk")

    for pool in by_qi.values():
        pool.sort(key=lambda item: (-float(item["similarity_lexical"]), item["pair_id"]))
        for item in pool[:topk_fill]:
            if len(chosen) >= max_pairs:
                break
            chosen.setdefault(item["pair_id"], "topk_fill")

    selected: list[dict[str, Any]] = []
    reason_counts: Counter[str] = Counter()
    for item in pair_rows:
        reason = chosen.get(item["pair_id"])
        if reason:
            item = dict(item)
            item["selection_reason"] = reason
            selected.append(item)
            reason_counts[reason] += 1
    selected.sort(key=lambda item: (int(item["query_factor"]["index"]), -float(item["similarity_lexical"]), item["pair_id"]))
    return selected, reason_counts


def visible_pair(row: dict[str, Any]) -> dict[str, Any]:
    """Return a LLM-visible task row without official labels or ranking metadata."""
    return {
        "pair_id": row["pair_id"],
        "qid": row["qid"],
        "candidate_id": row["candidate_id"],
        "query_case_uid": row["query_case_uid"],
        "candidate_case_uid": row["candidate_case_uid"],
        "similarity_lexical": row["similarity_lexical"],
        "groups": row["groups"],
        "query_factor": row["query_factor"],
        "candidate_factor": row["candidate_factor"],
        "query_factor_source_model": row["query_factor_source_model"],
        "candidate_factor_source_model": row["candidate_factor_source_model"],
        "selection_reason": row.get("selection_reason"),
        "protocol": row["protocol"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", required=True)
    parser.add_argument("--case-factors", required=True)
    parser.add_argument("--all-output", required=True)
    parser.add_argument("--selected-output", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--topk-base", type=int, default=2)
    parser.add_argument("--topk-fill", type=int, default=3)
    parser.add_argument("--max-pairs-per-case-pair", type=int, default=24)
    parser.add_argument("--min-risk-sim", type=float, default=0.30)
    args = parser.parse_args()

    selection = read_jsonl(Path(args.selection))
    cases = load_latest_ok_cases(Path(args.case_factors))

    all_pairs: list[dict[str, Any]] = []
    selected: list[dict[str, Any]] = []
    missing_case_pairs: list[dict[str, Any]] = []
    per_case_pair_counts: list[int] = []
    selected_group_counts: Counter[str] = Counter()
    selection_reason_counts: Counter[str] = Counter()
    source_model_counts: Counter[str] = Counter()

    for row in selection:
        qid = str(row["qid"])
        cid = str(row["candidate_id"])
        q_uid = str(row.get("query_case_uid") or f"cail2022_query:{qid}")
        c_uid = str(row.get("candidate_case_uid") or f"cail2022_candidate:{qid}:{cid}")
        qcase = cases.get(q_uid)
        ccase = cases.get(c_uid)
        if not qcase or not ccase:
            missing_case_pairs.append(
                {"qid": qid, "candidate_id": cid, "missing_query": not bool(qcase), "missing_candidate": not bool(ccase)}
            )
            continue

        qfs = list(qcase.get("factors", []) or [])[:8]
        cfs = list(ccase.get("factors", []) or [])[:8]
        pair_rows: list[dict[str, Any]] = []
        for qi, qf in enumerate(qfs):
            for ci, cf in enumerate(cfs):
                sim = lexical_similarity(factor_text(qf), factor_text(cf))
                groups = risk_groups(qf, cf, sim, args.min_risk_sim)
                pair = {
                    "pair_id": f"cail2022_q{qid}_c{cid}_qf{qi}_cf{ci}",
                    "qid": qid,
                    "candidate_id": cid,
                    "query_case_uid": q_uid,
                    "candidate_case_uid": c_uid,
                    "similarity_lexical": sim,
                    "groups": groups,
                    "query_factor": factor_compact(qf, qi),
                    "candidate_factor": factor_compact(cf, ci),
                    "query_factor_source_model": qcase.get("model"),
                    "candidate_factor_source_model": ccase.get("model"),
                    "protocol": {
                        "name": "cail2022_v5.2_protocolB_case_label_aware_pair_label_agnostic",
                        "case_sampling_uses_relevance_label": True,
                        "factor_pair_selection_uses_relevance_label": False,
                        "llm_prompt_shows_relevance_label": False,
                    },
                }
                pair_rows.append(pair)
                all_pairs.append(pair)

        chosen, reason_counts = choose_pairs(
            pair_rows,
            topk_base=args.topk_base,
            topk_fill=args.topk_fill,
            max_pairs=args.max_pairs_per_case_pair,
            min_risk_sim=args.min_risk_sim,
        )
        selected.extend(visible_pair(item) for item in chosen)
        per_case_pair_counts.append(len(chosen))
        selection_reason_counts.update(reason_counts)
        selected_group_counts.update(group for item in chosen for group in item["groups"])
        source_model_counts.update(f"{item.get('query_factor_source_model')}->{item.get('candidate_factor_source_model')}" for item in chosen)

    write_jsonl(Path(args.all_output), all_pairs)
    write_jsonl(Path(args.selected_output), selected)
    selected_keys = sorted(selected[0].keys()) if selected else []
    leak_like_fields = [key for key in selected_keys if any(part in key.lower() for part in LEAK_FIELD_PARTS)]
    report = {
        "protocol": "cail2022_v5.2_protocolB_case_label_aware_pair_label_agnostic",
        "case_sampling_uses_relevance_label": True,
        "factor_pair_selection_uses_relevance_label": False,
        "llm_prompt_shows_relevance_label": False,
        "selection_rows": len(selection),
        "sidecar_ok_cases": len(cases),
        "missing_case_pair_count": len(missing_case_pairs),
        "missing_case_pairs_sample": missing_case_pairs[:20],
        "all_pair_count": len(all_pairs),
        "selected_pair_count": len(selected),
        "selected_pairs_per_case_pair": {
            "min": min(per_case_pair_counts) if per_case_pair_counts else None,
            "max": max(per_case_pair_counts) if per_case_pair_counts else None,
            "mean": round(sum(per_case_pair_counts) / len(per_case_pair_counts), 3) if per_case_pair_counts else None,
        },
        "selected_group_counts": dict(selected_group_counts),
        "selection_reason_counts": dict(selection_reason_counts),
        "source_model_pair_counts": dict(source_model_counts),
        "fallback_factor_pair_count": sum(
            1
            for item in selected
            if item.get("query_factor_source_model") == "rule_fallback_not_llm"
            or item.get("candidate_factor_source_model") == "rule_fallback_not_llm"
        ),
        "leak_like_fields_in_selected_rows": leak_like_fields,
        "selected_row_keys": selected_keys,
        "params": {
            "topk_base": args.topk_base,
            "topk_fill": args.topk_fill,
            "max_pairs_per_case_pair": args.max_pairs_per_case_pair,
            "min_risk_sim": args.min_risk_sim,
        },
        "outputs": {
            "all_output": args.all_output,
            "selected_output": args.selected_output,
            "report": args.report,
        },
        "examples": selected[:5],
    }
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), "utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
