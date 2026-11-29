#!/usr/bin/env python3
"""
Annotate legal factor-pair relations with Alibaba Bailian OpenAI-compatible API.

v2.1 schema:
- relation_primary: factual/legal relation only.
- field_risk: whether the match is risky because of field/context mismatch.

This separates "does candidate support the query factor?" from
"is this support reliable across fields?", which is better for CFD-Net v5.1.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any


DEFAULT_BASE_URL = "https://llm-nk6ajttiorffwqcp.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"

RELATION_PRIMARY = {"support", "partial", "conflict", "unrelated"}
FIELD_RISK = {"none", "cross_field_valid", "field_mismatch", "uncertain"}
POLARITIES = {"affirmative", "negative", "uncertain", "not_applicable"}


SYSTEM_PROMPT = """你是中国刑事案例检索的 factor-pair 标注员。只判断两个 factor 的法律语义关系，不判断两个案件整体相关性。

输出必须是 JSON object：{"items":[...]}。items 长度必须等于输入 pairs 长度。不要 Markdown，不要额外解释，不要输出思考过程。

请分开判断两个维度：

1) relation_primary：只判断 candidate factor 对 query factor 的事实/法律语义关系。
- support: candidate 基本覆盖 query 的关键法律事实。
- partial: 有重叠但不充分；角色、对象、程度、罪名、行为方式、完成形态等有差异。
- conflict: 表面相似但关键法律事实相反，如“抽头获利/未抽头获利”“组织者/参与者”“主犯/从犯”“未遂/既遂”。
- unrelated: 基本无关，既不支持也无明确冲突。

support 的门槛要严格：只有 candidate 明确覆盖 query 的核心事实、角色、对象、程度/数额、完成形态时才标 support。
如果只是罪名同类、事实概括相关，或者缺少 query 的关键限定条件，默认标 partial，不要标 support。
以下差异通常应判 partial 而不是 support：未遂/既遂不同；数额/程度不同；对象不同；组织者/参与者不同；构成要件路径不同；具体事实 vs 概括罪名但关键限定未体现。
只有 candidate 明确否定 query、或二者属于互斥法律事实时，才标 conflict；不要把“信息缺失”误标为 conflict。

2) field_risk：单独判断字段/语境是否造成假匹配风险。
- none: 同字段或语境一致，基本无字段风险。
- cross_field_valid: 字段不同，但事实与罪名、事实与裁判结论等可以合理对应。
- field_mismatch: 字段/语境方向可能造成假匹配，如事实 vs “不能认定/证据不足”的说理，或具体事实 vs 过度概括的罪名结论。
- uncertain: 信息不足。

polarity: affirmative 肯定；negative 明确否定；uncertain 不确定/指控/涉嫌；not_applicable 不适用。
necessity_for_query: 3 关键必要事实；2 重要但非决定性；1 背景/辅助事实。

每个输出对象字段固定为：
pair_id, relation_primary, field_risk, query_polarity, candidate_polarity, necessity_for_query, confidence, reason

reason 用中文短句，最多 25 字。confidence 为 0 到 1。
"""


USER_TEMPLATE = """请标注 pairs。参考示例：

输入 pair: Q=组织他人赌博(facts), C=组织多人赌博(facts)
输出: {{"relation_primary":"support","field_risk":"none","query_polarity":"affirmative","candidate_polarity":"affirmative","necessity_for_query":3,"confidence":0.92,"reason":"组织行为基本一致"}}

输入 pair: Q=抽头获利(facts), C=不能认定抽头获利(reason)
输出: {{"relation_primary":"conflict","field_risk":"field_mismatch","query_polarity":"affirmative","candidate_polarity":"negative","necessity_for_query":3,"confidence":0.94,"reason":"候选否定抽头获利"}}

输入 pair: Q=组织者(facts), C=参与者(facts)
输出: {{"relation_primary":"partial","field_risk":"none","query_polarity":"affirmative","candidate_polarity":"affirmative","necessity_for_query":3,"confidence":0.78,"reason":"角色不同仅部分相关"}}

输入 pair: Q=冒用批号且未经批准的假药(facts), C=构成生产销售假药罪(charges)
输出: {{"relation_primary":"support","field_risk":"cross_field_valid","query_polarity":"affirmative","candidate_polarity":"affirmative","necessity_for_query":3,"confidence":0.86,"reason":"事实可支撑罪名"}}

输入 pair: Q=敲诈勒索犯罪未遂(facts), C=敲诈勒索罪(charges)
输出: {{"relation_primary":"partial","field_risk":"cross_field_valid","query_polarity":"affirmative","candidate_polarity":"affirmative","necessity_for_query":3,"confidence":0.82,"reason":"罪名相关但形态不同"}}

输入 pair: Q=有能力履行而拒不履行判决(facts), C=判决生效后未履行(facts)
输出: {{"relation_primary":"partial","field_risk":"none","query_polarity":"affirmative","candidate_polarity":"affirmative","necessity_for_query":3,"confidence":0.8,"reason":"缺少有能力履行要件"}}

输入 pair: Q=非法占有目的(facts), C=证据不足不能证明非法占有目的(reason)
输出: {{"relation_primary":"conflict","field_risk":"field_mismatch","query_polarity":"affirmative","candidate_polarity":"negative","necessity_for_query":3,"confidence":0.9,"reason":"事实与否定说理冲突"}}

真实 pairs:
{pairs_json}

只输出 {{"items":[...]}}。每个 item 必须带原 pair_id。
"""


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"Invalid JSONL at {path}:{line_no}: {exc}") from exc
    return rows


def append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def existing_pair_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    ids: set[str] = set()
    for row in read_jsonl(path):
        pair_id = row.get("pair_id") or row.get("input", {}).get("pair_id")
        if pair_id and row.get("valid", True) is True:
            ids.add(str(pair_id))
    return ids


def factor_for_prompt(factor: dict[str, Any]) -> dict[str, Any]:
    return {
        "factor_type": factor.get("factor_type"),
        "canonical_text": factor.get("canonical_text"),
        "source_field": factor.get("source_field"),
        "importance": factor.get("importance"),
        "evidence_text": factor.get("evidence_text"),
    }


def prompt_pair(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "pair_id": row.get("pair_id"),
        "query_factor": factor_for_prompt(row.get("query_factor", {})),
        "candidate_factor": factor_for_prompt(row.get("candidate_factor", {})),
    }


def stored_pair(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "pair_id": row.get("pair_id"),
        "qid": row.get("qid"),
        "candidate_id": row.get("candidate_id"),
        "candidate_label": row.get("candidate_label"),
        "similarity": row.get("similarity"),
        "risk_groups": row.get("groups", []),
        "query_factor": row.get("query_factor", {}),
        "candidate_factor": row.get("candidate_factor", {}),
    }


def strip_code_fence(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def parse_model_json(text: str) -> Any:
    text = strip_code_fence(text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start : end + 1])
        start = text.find("[")
        end = text.rfind("]")
        if start >= 0 and end > start:
            return json.loads(text[start : end + 1])
        raise


def validate_annotation(item: dict[str, Any], expected_pair_id: str) -> list[str]:
    errors: list[str] = []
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
        if field not in item:
            errors.append(f"missing:{field}")
    if item.get("pair_id") != expected_pair_id:
        errors.append("pair_id_mismatch")
    if item.get("relation_primary") not in RELATION_PRIMARY:
        errors.append("bad_relation_primary")
    if item.get("field_risk") not in FIELD_RISK:
        errors.append("bad_field_risk")
    if item.get("query_polarity") not in POLARITIES:
        errors.append("bad_query_polarity")
    if item.get("candidate_polarity") not in POLARITIES:
        errors.append("bad_candidate_polarity")
    if item.get("necessity_for_query") not in {1, 2, 3}:
        errors.append("bad_necessity")
    try:
        conf = float(item.get("confidence"))
        if conf < 0 or conf > 1:
            errors.append("bad_confidence_range")
    except (TypeError, ValueError):
        errors.append("bad_confidence")
    if not str(item.get("reason", "")).strip():
        errors.append("blank_reason")
    return errors


def build_payload(
    *,
    model: str,
    pairs: list[dict[str, Any]],
    temperature: float,
    disable_thinking: bool,
) -> dict[str, Any]:
    pairs_json = json.dumps([prompt_pair(x) for x in pairs], ensure_ascii=False, separators=(",", ":"))
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_TEMPLATE.format(pairs_json=pairs_json)},
        ],
        "temperature": temperature,
        "response_format": {"type": "json_object"},
    }
    if disable_thinking:
        payload["enable_thinking"] = False
        payload["thinking_budget"] = 0
    return payload


def post_json(endpoint: str, api_key: str, payload: dict[str, Any], timeout: int) -> dict[str, Any]:
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as resp:
        body = resp.read().decode("utf-8")
        data = json.loads(body)
        data["_http_status"] = resp.status
        return data


def call_chat_completion(
    *,
    base_url: str,
    api_key: str,
    model: str,
    pairs: list[dict[str, Any]],
    timeout: int,
    temperature: float,
    disable_thinking: bool,
) -> dict[str, Any]:
    endpoint = base_url.rstrip("/") + "/chat/completions"
    payload = build_payload(model=model, pairs=pairs, temperature=temperature, disable_thinking=disable_thinking)
    started = time.time()
    try:
        data = post_json(endpoint, api_key, payload, timeout)
        data["_thinking_disabled_requested"] = disable_thinking
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        if disable_thinking and exc.code in {400, 422}:
            fallback_payload = build_payload(model=model, pairs=pairs, temperature=temperature, disable_thinking=False)
            data = post_json(endpoint, api_key, fallback_payload, timeout)
            data["_thinking_disabled_requested"] = False
            data["_thinking_disable_fallback"] = body[:500]
        else:
            raise RuntimeError(f"HTTP {exc.code}: {body[:1000]}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"URL error: {exc}") from exc
    data["_elapsed_sec"] = time.time() - started
    return data


def iter_batches(rows: list[dict[str, Any]], batch_size: int) -> list[list[dict[str, Any]]]:
    return [rows[i : i + batch_size] for i in range(0, len(rows), batch_size)]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--model", default="qwen3.5-35b-a3b")
    parser.add_argument("--base-url", default=os.environ.get("BAILIAN_BASE_URL", DEFAULT_BASE_URL))
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--disable-thinking", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    api_key = os.environ.get("BAILIAN_API_KEY", "")
    if not api_key and not args.dry_run:
        raise SystemExit("BAILIAN_API_KEY is not set. Refusing to run API calls without an environment key.")

    rows = read_jsonl(args.input)
    if args.limit > 0:
        rows = rows[: args.limit]

    done = existing_pair_ids(args.output)
    todo = [row for row in rows if str(row.get("pair_id")) not in done]

    report: dict[str, Any] = {
        "schema_version": "v2.1",
        "input": str(args.input),
        "output": str(args.output),
        "model": args.model,
        "base_url": args.base_url,
        "total_input_rows": len(rows),
        "already_done": len(done),
        "todo": len(todo),
        "batch_size": args.batch_size,
        "disable_thinking": args.disable_thinking,
        "dry_run": args.dry_run,
        "valid_rows": 0,
        "invalid_rows": 0,
        "batches": [],
        "relation_primary_counts": Counter(),
        "field_risk_counts": Counter(),
        "polarity_counts": Counter(),
        "usage": Counter(),
    }

    if args.dry_run:
        print(json.dumps(report, ensure_ascii=False, indent=2, default=dict))
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=dict), encoding="utf-8")
        return 0

    for batch_index, batch in enumerate(iter_batches(todo, args.batch_size), 1):
        batch_ids = [str(x.get("pair_id")) for x in batch]
        batch_info: dict[str, Any] = {"batch_index": batch_index, "pair_ids": batch_ids}
        try:
            response = call_chat_completion(
                base_url=args.base_url,
                api_key=api_key,
                model=args.model,
                pairs=batch,
                timeout=args.timeout,
                temperature=args.temperature,
                disable_thinking=args.disable_thinking,
            )
            content = response["choices"][0]["message"]["content"]
            parsed = parse_model_json(content)
            if isinstance(parsed, dict) and "items" in parsed:
                parsed = parsed["items"]
            if not isinstance(parsed, list):
                raise ValueError("model_output_not_list")
            if len(parsed) != len(batch):
                raise ValueError(f"array_length_mismatch:{len(parsed)}!={len(batch)}")

            out_rows: list[dict[str, Any]] = []
            batch_errors = []
            for source, ann in zip(batch, parsed):
                if not isinstance(ann, dict):
                    errors = ["annotation_not_object"]
                    ann = {"pair_id": source.get("pair_id")}
                else:
                    errors = validate_annotation(ann, str(source.get("pair_id")))
                valid = len(errors) == 0
                if valid:
                    report["valid_rows"] += 1
                    report["relation_primary_counts"][ann["relation_primary"]] += 1
                    report["field_risk_counts"][ann["field_risk"]] += 1
                    report["polarity_counts"][f"q:{ann['query_polarity']}"] += 1
                    report["polarity_counts"][f"c:{ann['candidate_polarity']}"] += 1
                else:
                    report["invalid_rows"] += 1
                    batch_errors.append({"pair_id": source.get("pair_id"), "errors": errors})

                out_rows.append(
                    {
                        "pair_id": source.get("pair_id"),
                        "input": stored_pair(source),
                        "annotation": ann,
                        "valid": valid,
                        "errors": errors,
                        "model": args.model,
                        "schema_version": "v2.1",
                        "elapsed_sec_batch": round(response.get("_elapsed_sec", 0), 3),
                    }
                )
            append_jsonl(args.output, out_rows)
            usage = response.get("usage") or {}
            for key, value in usage.items():
                if isinstance(value, int):
                    report["usage"][key] += value
            batch_info.update(
                {
                    "ok": True,
                    "elapsed_sec": round(response.get("_elapsed_sec", 0), 3),
                    "thinking_disabled_requested": response.get("_thinking_disabled_requested"),
                    "usage": usage,
                    "errors": batch_errors,
                }
            )
            print(json.dumps(batch_info, ensure_ascii=False), flush=True)
        except Exception as exc:  # noqa: BLE001 - report and preserve partial work
            batch_info.update({"ok": False, "error": str(exc)})
            report["batches"].append(batch_info)
            print(json.dumps(batch_info, ensure_ascii=False), flush=True)
            break
        report["batches"].append(batch_info)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=dict), encoding="utf-8")

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=dict), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, default=dict))
    return 0 if report["invalid_rows"] == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
