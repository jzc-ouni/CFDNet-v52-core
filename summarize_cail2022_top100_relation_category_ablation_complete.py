#!/usr/bin/env python3
"""Merge CAIL2022 OOF scores and summarize relation-category ablations."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


METRICS = ["P@5", "P@10", "MAP", "MRR", "NDCG@10", "NDCG@20", "NDCG@30"]
METHOD_CONFLICT = "CFD-Net full-minus-conflict"
METHOD_UNRELATED = "CFD-Net full-minus-unrelated"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def groups(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        result[str(row["qid"])].append(row)
    return result


def ordered(rows: list[dict[str, Any]], method: str) -> list[dict[str, Any]]:
    return sorted(rows, key=lambda row: (-float(row["scores"][method]), str(row["candidate_id"])))


def ndcg(rows: list[dict[str, Any]], method: str, k: int) -> float:
    ranked = ordered(rows, method)[:k]
    dcg = sum((2.0 ** float(row["label"]) - 1.0) / math.log2(rank + 2) for rank, row in enumerate(ranked))
    ideal = sorted((float(row["label"]) for row in rows), reverse=True)[:k]
    idcg = sum((2.0 ** label - 1.0) / math.log2(rank + 2) for rank, label in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def precision(rows: list[dict[str, Any]], method: str, k: int) -> float:
    return sum(float(row["label"]) >= 2.0 for row in ordered(rows, method)[:k]) / float(k)


def average_precision(rows: list[dict[str, Any]], method: str) -> float:
    total = sum(float(row["label"]) >= 2.0 for row in rows)
    if not total:
        return 0.0
    hit = 0
    values: list[float] = []
    for rank, row in enumerate(ordered(rows, method), 1):
        if float(row["label"]) >= 2.0:
            hit += 1
            values.append(hit / rank)
    return sum(values) / total


def reciprocal_rank(rows: list[dict[str, Any]], method: str) -> float:
    for rank, row in enumerate(ordered(rows, method), 1):
        if float(row["label"]) >= 2.0:
            return 1.0 / rank
    return 0.0


def per_query_metrics(rows: list[dict[str, Any]], method: str) -> dict[str, dict[str, float]]:
    return {
        qid: {
            "P@5": precision(items, method, 5), "P@10": precision(items, method, 10),
            "MAP": average_precision(items, method), "MRR": reciprocal_rank(items, method),
            "NDCG@10": ndcg(items, method, 10), "NDCG@20": ndcg(items, method, 20), "NDCG@30": ndcg(items, method, 30),
        }
        for qid, items in groups(rows).items()
    }


def randomization(a: dict[str, dict[str, float]], b: dict[str, dict[str, float]], metric: str, rounds: int, seed: int) -> dict[str, Any]:
    qids = sorted(set(a) & set(b))
    diffs = [b[qid][metric] - a[qid][metric] for qid in qids]
    observed = mean(diffs) if diffs else 0.0
    rng = random.Random(seed)
    extreme = sum(abs(mean([value if rng.random() < 0.5 else -value for value in diffs])) >= abs(observed) - 1e-15 for _ in range(rounds)) if diffs else 0
    wins = sum(value > 1e-12 for value in diffs)
    losses = sum(value < -1e-12 for value in diffs)
    return {"metric": metric, "qids": len(qids), "mean_delta_b_minus_a": observed,
            "p_two_sided_randomization": (extreme + 1) / (rounds + 1),
            "wins_b": wins, "ties": len(diffs) - wins - losses, "losses_b": losses}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-oof", type=Path, default=Path("reports/cail2022_v52_stage2_top100_hard_cfdnet_oof_scores.jsonl"))
    ap.add_argument("--minus-conflict-oof", type=Path, default=Path("reports/cail2022_v52_stage2_top100_hard_cfdnet_full_minus_conflict_oof_scores.jsonl"))
    ap.add_argument("--minus-unrelated-oof", type=Path, default=Path("reports/cail2022_v52_stage2_top100_hard_cfdnet_full_minus_unrelated_oof_scores.jsonl"))
    ap.add_argument("--output-json", type=Path, default=Path("reports/cail2022_v52_stage2_top100_hard_relation_category_ablation_complete.json"))
    ap.add_argument("--output-md", type=Path, default=Path("reports/cail2022_v52_stage2_top100_hard_relation_category_ablation_complete.md"))
    ap.add_argument("--merged-oof", type=Path, default=Path("reports/cail2022_v52_stage2_top100_hard_oof_scores_with_relation_category_ablation.jsonl"))
    ap.add_argument("--rounds", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    base_rows = read_jsonl(args.base_oof)
    by_key = {(str(row["qid"]), str(row["candidate_id"])): row for row in base_rows}
    for source, method in [(args.minus_conflict_oof, METHOD_CONFLICT), (args.minus_unrelated_oof, METHOD_UNRELATED)]:
        for row in read_jsonl(source):
            key = (str(row["qid"]), str(row["candidate_id"]))
            if key not in by_key:
                raise KeyError(f"Category OOF row not present in base OOF: {key}")
            by_key[key].setdefault("scores", {})[method] = float(row["score"])
    rows = list(by_key.values())
    method_names = sorted(set().union(*(set(row.get("scores", {})) for row in rows)))
    for method in method_names:
        if any(method not in row["scores"] for row in rows):
            raise RuntimeError(f"Incomplete scores for {method}")
    args.merged_oof.parent.mkdir(parents=True, exist_ok=True)
    with args.merged_oof.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    per_query = {method: per_query_metrics(rows, method) for method in method_names}
    metrics = [{"method": method, **{metric: mean(values[metric] for values in per_query[method].values()) for metric in METRICS}} for method in method_names]
    metrics.sort(key=lambda row: (-row["NDCG@10"], -row["MAP"], row["method"]))
    comparisons = [
        ("CFD-Net no relation labels", "CFD-Net full relation"),
        ("CFD-Net support/partial only", "CFD-Net full relation"),
        (METHOD_CONFLICT, "CFD-Net full relation"),
        (METHOD_UNRELATED, "CFD-Net full relation"),
    ]
    significance = [{"a": left, "b": right, **randomization(per_query[left], per_query[right], metric, args.rounds, args.seed)}
                    for left, right in comparisons if left in per_query and right in per_query for metric in ("NDCG@10", "MAP")]

    maxsim_name = "LLM factor MaxSim (DELTA)"
    hard: list[dict[str, Any]] = []
    if maxsim_name in per_query:
        for items in groups(rows).values():
            count = max(1, math.ceil(len(items) * 0.20))
            for row in ordered(items, maxsim_name)[:count]:
                if float(row["label"]) <= 1.0:
                    hard.append(row)
    ranks: dict[str, list[int]] = defaultdict(list)
    for method in method_names:
        for items in groups(rows).values():
            rank_map = {str(row["candidate_id"]): rank for rank, row in enumerate(ordered(items, method), 1)}
            for row in hard:
                if str(row["qid"]) == str(items[0]["qid"]):
                    ranks[method].append(rank_map[str(row["candidate_id"])])
    hard_summary = {"definition": "per-query MaxSim top 20% and official label <= 1", "candidate_count": len(hard),
                    "qid_count": len({str(row["qid"]) for row in hard}),
                    "methods": {method: {"mean_rank_in_full_top100": mean(values) if values else 0.0,
                                          "top10_count": sum(value <= 10 for value in values),
                                          "top10_rate": (sum(value <= 10 for value in values) / len(values)) if values else 0.0}
                                for method, values in ranks.items()}}
    result = {"dataset": "CAIL2022", "protocol": "top100-hard", "rows": len(rows), "qids": len(groups(rows)),
              "metrics": metrics, "significance": significance, "high_similarity_low_relevance": hard_summary}
    args.output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    lines = ["# CAIL2022 top100-hard relation category ablation", "", "| Method | P@5 | P@10 | MAP | MRR | NDCG@10 | NDCG@20 | NDCG@30 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    lines += ["| {method} | {P@5:.4f} | {P@10:.4f} | {MAP:.4f} | {MRR:.4f} | {NDCG@10:.4f} | {NDCG@20:.4f} | {NDCG@30:.4f} |".format(**row) for row in metrics]
    lines += ["", "## Paired randomization", ""]
    lines += [f"- {row['b']} vs {row['a']}, {row['metric']}: Δ={row['mean_delta_b_minus_a']:.6f}, p={row['p_two_sided_randomization']:.6f}, win/tie/loss={row['wins_b']}/{row['ties']}/{row['losses_b']}" for row in significance]
    lines += ["", "## High-similarity low-relevance subset", "", f"- definition: {hard_summary['definition']}", f"- candidates: {hard_summary['candidate_count']}", f"- qids: {hard_summary['qid_count']}"]
    args.output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"output_json": str(args.output_json), "output_md": str(args.output_md), "merged_oof": str(args.merged_oof)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
