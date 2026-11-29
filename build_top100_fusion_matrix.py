#!/usr/bin/env python3
"""Build a protocol-consistent static fusion matrix for top100-hard runs.

The script is intentionally post-hoc: it consumes candidate-level score JSONL
files and does not train neural models. It supports two protocols:

1. query-level K-fold tuning/evaluation from one score file;
2. official train/test tuning from separate score files.

Each score source is normalized within query before fusion. For every requested
source combination, weights are selected from the same simplex grid by training
NDCG@10 and then evaluated on held-out queries or the official test split.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


METRICS = ["P@5", "P@10", "MAP", "MRR", "NDCG@10", "NDCG@20", "NDCG@30"]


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


def parse_source_specs(specs: list[str]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for spec in specs:
        if "=" not in spec:
            raise SystemExit(f"Bad source spec {spec!r}; expected NAME=field.path")
        name, field = spec.split("=", 1)
        name, field = name.strip(), field.strip()
        if not name or not field:
            raise SystemExit(f"Bad source spec {spec!r}; expected NAME=field.path")
        out.append((name, field))
    return out


def get_nested(row: dict[str, Any], field: str) -> Any:
    cur: Any = row
    for part in field.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur


def get_first_available(row: dict[str, Any], field_spec: str) -> Any:
    for field in field_spec.split("|"):
        value = get_nested(row, field.strip())
        if value is not None:
            return value
    return None


def row_key(row: dict[str, Any]) -> tuple[str, str]:
    qid = row.get("qid", row.get("query_id"))
    cid = row.get("candidate_id", row.get("docid", row.get("case_id")))
    if qid is None or cid is None:
        raise SystemExit(f"Row missing qid/candidate_id: {row}")
    return str(qid), str(cid)


def load_score_file(path: Path, sources: list[tuple[str, str]]) -> dict[str, Any]:
    raw = read_jsonl(path)
    qids: list[str] = []
    cids: list[str] = []
    labels: list[float] = []
    scores: dict[str, list[float]] = {name: [] for name, _field in sources}
    seen: set[tuple[str, str]] = set()
    for row in raw:
        key = row_key(row)
        if key in seen:
            raise SystemExit(f"Duplicate qid/candidate_id in {path}: {key}")
        seen.add(key)
        label = row.get("label", row.get("relevance", row.get("official_label")))
        if label is None:
            raise SystemExit(f"Row missing label: {row}")
        qids.append(key[0])
        cids.append(key[1])
        labels.append(float(label))
        for name, field in sources:
            value = get_first_available(row, field)
            if value is None:
                raise SystemExit(f"Row missing source {name} field {field}: key={key}")
            scores[name].append(float(value))
    return {
        "path": str(path),
        "qids": qids,
        "cids": cids,
        "labels": labels,
        "scores": scores,
    }


def group_indices(qids: list[str], indices: list[int] | None = None) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = defaultdict(list)
    if indices is None:
        indices = list(range(len(qids)))
    for i in indices:
        groups[str(qids[i])].append(i)
    return groups


def query_local_minmax(qids: list[str], values: list[float]) -> list[float]:
    out = [0.0] * len(values)
    for idxs in group_indices(qids).values():
        vals = [float(values[i]) for i in idxs]
        lo, hi = min(vals), max(vals)
        if hi <= lo:
            continue
        for i in idxs:
            out[i] = (float(values[i]) - lo) / (hi - lo)
    return out


def ndcg_at_k(labels: list[float], scores: list[float], k: int) -> float:
    order = sorted(range(len(labels)), key=lambda i: (-scores[i], i))[:k]
    dcg = sum((2.0 ** labels[i] - 1.0) / math.log2(rank + 2) for rank, i in enumerate(order))
    ideal = sorted(labels, reverse=True)[:k]
    idcg = sum((2.0 ** label - 1.0) / math.log2(rank + 2) for rank, label in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def precision_at_k(labels: list[float], scores: list[float], k: int, threshold: float) -> float:
    order = sorted(range(len(labels)), key=lambda i: (-scores[i], i))[:k]
    if not order:
        return 0.0
    return sum(1.0 for i in order if labels[i] >= threshold) / float(k)


def average_precision(labels: list[float], scores: list[float], threshold: float) -> float:
    positives = sum(1 for x in labels if x >= threshold)
    if positives <= 0:
        return 0.0
    order = sorted(range(len(labels)), key=lambda i: (-scores[i], i))
    hit = 0
    vals: list[float] = []
    for rank, i in enumerate(order, 1):
        if labels[i] >= threshold:
            hit += 1
            vals.append(hit / rank)
    return sum(vals) / positives


def reciprocal_rank(labels: list[float], scores: list[float], threshold: float) -> float:
    order = sorted(range(len(labels)), key=lambda i: (-scores[i], i))
    for rank, i in enumerate(order, 1):
        if labels[i] >= threshold:
            return 1.0 / rank
    return 0.0


def per_query_metrics(qids: list[str], labels: list[float], scores: list[float], threshold: float, indices: list[int] | None = None) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for qid, idxs in group_indices(qids, indices).items():
        y = [float(labels[i]) for i in idxs]
        s = [float(scores[i]) for i in idxs]
        out[qid] = {
            "P@5": precision_at_k(y, s, 5, threshold),
            "P@10": precision_at_k(y, s, 10, threshold),
            "MAP": average_precision(y, s, threshold),
            "MRR": reciprocal_rank(y, s, threshold),
            "NDCG@10": ndcg_at_k(y, s, 10),
            "NDCG@20": ndcg_at_k(y, s, 20),
            "NDCG@30": ndcg_at_k(y, s, 30),
        }
    return out


def aggregate(pq: dict[str, dict[str, float]]) -> dict[str, float]:
    return {m: mean([row[m] for row in pq.values()]) if pq else 0.0 for m in METRICS}


def mean_ndcg10_for_groups(labels: list[float], scores: list[float], groups: list[list[int]]) -> float:
    if not groups:
        return 0.0
    return mean(ndcg_at_k([labels[i] for i in idxs], [scores[i] for i in idxs], 10) for idxs in groups)


def split_qids(qids: list[str], folds: int, seed: int) -> list[list[str]]:
    unique = sorted(set(qids))
    rng = random.Random(seed)
    rng.shuffle(unique)
    return [unique[i::folds] for i in range(folds)]


def simplex_weights(n: int, step: float) -> list[tuple[float, ...]]:
    units = round(1.0 / step)
    if abs(units * step - 1.0) > 1e-9:
        raise SystemExit("--grid-step must divide 1.0 exactly, e.g. 0.05 or 0.10")
    out: list[tuple[float, ...]] = []

    def rec(prefix: list[int], remaining: int, slots: int) -> None:
        if slots == 1:
            out.append(tuple((prefix + [remaining])[i] * step for i in range(n)))
            return
        for value in range(remaining + 1):
            rec(prefix + [value], remaining - value, slots - 1)

    rec([], units, n)
    return out


def combine(norm_scores: dict[str, list[float]], combo: tuple[str, ...], weights: tuple[float, ...]) -> list[float]:
    n = len(next(iter(norm_scores.values())))
    fused = [0.0] * n
    for name, weight in zip(combo, weights, strict=True):
        vals = norm_scores[name]
        for i in range(n):
            fused[i] += weight * vals[i]
    return fused


def tune_weights(
    labels: list[float],
    norm_scores: dict[str, list[float]],
    combo: tuple[str, ...],
    weights_grid: list[tuple[float, ...]],
    train_groups: list[list[int]],
) -> tuple[tuple[float, ...], float]:
    best_weights = weights_grid[0]
    best_score = -1.0
    for weights in weights_grid:
        fused = combine(norm_scores, combo, weights)
        score = mean_ndcg10_for_groups(labels, fused, train_groups)
        if score > best_score + 1e-15:
            best_score = score
            best_weights = weights
    return best_weights, best_score


def paired_randomization(
    baseline: dict[str, dict[str, float]],
    challenger: dict[str, dict[str, float]],
    metric: str,
    rounds: int,
    seed: int,
) -> dict[str, Any]:
    qids = sorted(set(baseline) & set(challenger))
    diffs = [challenger[q][metric] - baseline[q][metric] for q in qids]
    observed = mean(diffs) if diffs else 0.0
    rng = random.Random(seed)
    extreme = 0
    for _ in range(rounds):
        val = mean([d if rng.random() < 0.5 else -d for d in diffs]) if diffs else 0.0
        if abs(val) >= abs(observed) - 1e-15:
            extreme += 1
    p = (extreme + 1) / (rounds + 1)
    wins = sum(1 for d in diffs if d > 1e-12)
    losses = sum(1 for d in diffs if d < -1e-12)
    return {
        "metric": metric,
        "qids": len(qids),
        "mean_delta": observed,
        "p_raw": p,
        "wins": wins,
        "ties": len(diffs) - wins - losses,
        "losses": losses,
    }


def holm(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ordered = sorted(enumerate(rows), key=lambda x: x[1]["p_raw"])
    adjusted = [0.0] * len(rows)
    running = 0.0
    m = len(rows)
    for rank, (idx, row) in enumerate(ordered):
        value = min(1.0, row["p_raw"] * (m - rank))
        running = max(running, value)
        adjusted[idx] = running
    out = []
    for row, p_adj in zip(rows, adjusted, strict=True):
        new = dict(row)
        new["p_holm"] = p_adj
        out.append(new)
    return out


def evaluate_single_split(
    train_data: dict[str, Any],
    test_data: dict[str, Any],
    source_names: list[str],
    combos: list[tuple[str, ...]],
    grid_step: float,
    threshold: float,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, dict[str, float]]]]:
    train_norm = {name: query_local_minmax(train_data["qids"], train_data["scores"][name]) for name in source_names}
    test_norm = {name: query_local_minmax(test_data["qids"], test_data["scores"][name]) for name in source_names}
    rows: list[dict[str, Any]] = []
    per_query: dict[str, dict[str, dict[str, float]]] = {}

    for name in source_names:
        pq = per_query_metrics(test_data["qids"], test_data["labels"], test_norm[name], threshold)
        per_query[name] = pq
        rows.append({"method": name, "type": "single", "weights": {name: 1.0}, "train_NDCG@10": None, **aggregate(pq)})

    train_groups = list(group_indices(train_data["qids"]).values())
    for combo in combos:
        grid = simplex_weights(len(combo), grid_step)
        weights, train_score = tune_weights(train_data["labels"], train_norm, combo, grid, train_groups)
        fused = combine(test_norm, combo, weights)
        name = " + ".join(combo)
        pq = per_query_metrics(test_data["qids"], test_data["labels"], fused, threshold)
        per_query[name] = pq
        rows.append({"method": name, "type": "fusion", "weights": dict(zip(combo, weights, strict=True)), "train_NDCG@10": train_score, **aggregate(pq)})

    return rows, per_query


def evaluate_kfold(
    data: dict[str, Any],
    source_names: list[str],
    combos: list[tuple[str, ...]],
    grid_step: float,
    threshold: float,
    folds: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, dict[str, float]]]]:
    qids = data["qids"]
    labels = data["labels"]
    norm = {name: query_local_minmax(qids, data["scores"][name]) for name in source_names}
    fold_qids = split_qids(qids, folds, seed)
    qid_to_indices = group_indices(qids)
    all_indices = set(range(len(qids)))
    method_scores: dict[str, list[float]] = {name: norm[name] for name in source_names}
    train_records: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for combo in combos:
        method_name = " + ".join(combo)
        method_scores[method_name] = [0.0] * len(qids)
        grid = simplex_weights(len(combo), grid_step)
        for fold, dev_qid_list in enumerate(fold_qids):
            dev_indices = sorted(i for qid in dev_qid_list for i in qid_to_indices[qid])
            train_indices = sorted(all_indices - set(dev_indices))
            train_groups = list(group_indices(qids, train_indices).values())
            weights, train_score = tune_weights(labels, norm, combo, grid, train_groups)
            fused = combine(norm, combo, weights)
            for i in dev_indices:
                method_scores[method_name][i] = fused[i]
            train_records[method_name].append({"fold": fold, "weights": dict(zip(combo, weights, strict=True)), "train_NDCG@10": train_score})

    rows: list[dict[str, Any]] = []
    per_query: dict[str, dict[str, dict[str, float]]] = {}
    for name, scores in method_scores.items():
        pq = per_query_metrics(qids, labels, scores, threshold)
        per_query[name] = pq
        row_type = "single" if name in source_names else "fusion"
        row = {"method": name, "type": row_type, **aggregate(pq)}
        if row_type == "fusion":
            row["fold_weights"] = train_records[name]
        else:
            row["weights"] = {name: 1.0}
        rows.append(row)
    return rows, per_query


def default_combos(source_names: list[str]) -> list[tuple[str, ...]]:
    combos: list[tuple[str, ...]] = []
    for size in range(2, len(source_names) + 1):
        combos.extend(itertools.combinations(source_names, size))
    return combos


def write_outputs(
    rows: list[dict[str, Any]],
    per_query: dict[str, dict[str, dict[str, float]]],
    args: argparse.Namespace,
    metadata: dict[str, Any],
) -> None:
    rows = sorted(rows, key=lambda r: (r["NDCG@10"], r["MAP"]), reverse=True)
    best_fusion = next((r for r in rows if r["type"] == "fusion"), None)
    best_single = max((r for r in rows if r["type"] == "single"), key=lambda r: (r["NDCG@10"], r["MAP"]))

    sig_tests: list[dict[str, Any]] = []
    if best_fusion is not None:
        targets = [best_single["method"]]
        for name in ["BM25", "MaxSim", "LLM factor MaxSim", "relation rule", "CFD-Net", "Residual-Full"]:
            for method in per_query:
                if name.lower() in method.lower() and method not in targets and method != best_fusion["method"]:
                    targets.append(method)
                    break
        for target in targets:
            for metric in ["NDCG@10", "MAP"]:
                test = paired_randomization(per_query[target], per_query[best_fusion["method"]], metric, args.rounds, args.seed)
                sig_tests.append({"comparison": f"{best_fusion['method']} vs {target}", **test})
    sig_tests = holm(sig_tests)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_tsv.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "metadata": metadata,
        "grid_step": args.grid_step,
        "relevant_threshold": args.relevant_threshold,
        "leaderboard": rows,
        "best_fusion": best_fusion,
        "best_single": best_single,
        "significance": sig_tests,
    }
    args.output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    with args.output_tsv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["rank", "method", "type", "P@5", "P@10", "MAP", "MRR", "NDCG@10", "NDCG@20", "NDCG@30", "weights"])
        writer.writeheader()
        for rank, row in enumerate(rows, 1):
            writer.writerow({
                "rank": rank,
                "method": row["method"],
                "type": row["type"],
                **{m: f"{row[m]:.6f}" for m in METRICS},
                "weights": json.dumps(row.get("weights", row.get("fold_weights", "")), ensure_ascii=False),
            })

    lines = [
        f"# {args.dataset} top100-hard fusion matrix",
        "",
        f"- protocol: {metadata['protocol']}",
        f"- source normalization: query-local min-max",
        f"- fusion grid step: {args.grid_step}",
        f"- relevant threshold for P/MAP/MRR: label >= {args.relevant_threshold}",
        "",
        "## Leaderboard",
        "",
        "| rank | method | type | P@5 | P@10 | MAP | MRR | NDCG@10 | NDCG@20 | NDCG@30 |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rank, row in enumerate(rows, 1):
        lines.append(
            f"| {rank} | {row['method']} | {row['type']} | "
            f"{row['P@5']:.4f} | {row['P@10']:.4f} | {row['MAP']:.4f} | {row['MRR']:.4f} | "
            f"{row['NDCG@10']:.4f} | {row['NDCG@20']:.4f} | {row['NDCG@30']:.4f} |"
        )
    lines.extend(["", "## Key Significance Tests", "", "| comparison | metric | delta | p raw | p Holm | win/tie/loss |", "|---|---|---:|---:|---:|---:|"])
    for row in sig_tests:
        lines.append(
            f"| {row['comparison']} | {row['metric']} | {row['mean_delta']:.6f} | "
            f"{row['p_raw']:.6f} | {row['p_holm']:.6f} | {row['wins']}/{row['ties']}/{row['losses']} |"
        )
    args.output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--scores-jsonl", type=Path)
    ap.add_argument("--train-jsonl", type=Path)
    ap.add_argument("--test-jsonl", type=Path)
    ap.add_argument("--source", action="append", required=True, help="NAME=field.path; repeat for each source")
    ap.add_argument("--grid-step", type=float, default=0.05)
    ap.add_argument("--relevant-threshold", type=float, default=2.0)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rounds", type=int, default=20000)
    ap.add_argument("--output-json", type=Path, required=True)
    ap.add_argument("--output-tsv", type=Path, required=True)
    ap.add_argument("--output-md", type=Path, required=True)
    args = ap.parse_args()

    sources = parse_source_specs(args.source)
    source_names = [name for name, _field in sources]
    combos = default_combos(source_names)

    if args.train_jsonl and args.test_jsonl:
        train = load_score_file(args.train_jsonl, sources)
        test = load_score_file(args.test_jsonl, sources)
        rows, per_query = evaluate_single_split(train, test, source_names, combos, args.grid_step, args.relevant_threshold)
        metadata = {
            "dataset": args.dataset,
            "protocol": "official train tuned / official test evaluated",
            "train_path": str(args.train_jsonl),
            "test_path": str(args.test_jsonl),
            "train_queries": len(set(train["qids"])),
            "test_queries": len(set(test["qids"])),
            "test_rows": len(test["qids"]),
        }
    elif args.scores_jsonl:
        data = load_score_file(args.scores_jsonl, sources)
        rows, per_query = evaluate_kfold(data, source_names, combos, args.grid_step, args.relevant_threshold, args.folds, args.seed)
        metadata = {
            "dataset": args.dataset,
            "protocol": f"query-level {args.folds}-fold out-of-fold",
            "scores_path": str(args.scores_jsonl),
            "queries": len(set(data["qids"])),
            "rows": len(data["qids"]),
        }
    else:
        raise SystemExit("Provide either --scores-jsonl or both --train-jsonl and --test-jsonl")

    write_outputs(rows, per_query, args, metadata)
    print(json.dumps({"ok": True, "json": str(args.output_json), "tsv": str(args.output_tsv), "md": str(args.output_md)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
