#!/usr/bin/env python3
"""
Extract case/factor sidecars from deduplicated LeCaRDv2 case-factor task JSONL.

This is the full-run adapter for CFD-Net v5.1:
- input: annotations/lecardv2_train_case_factor_tasks_2low2pos_v21.jsonl
- output: annotations/lecardv2_train_case_factors_qwen35b_v51.jsonl

It uses an OpenAI-compatible API endpoint, writes one JSONL sidecar per case,
supports cache/resume, and validates factors through cfdnet_v5_fielddistill.schema.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cfdnet_v5_fielddistill.schema import (  # noqa: E402
    FACTOR_TYPES,
    CaseSidecar,
    text_hash,
)


PROMPT_VERSION = "case-factor-extraction-v5.1-tasks-bailian-35b"
DEFAULT_BASE_URL = "https://llm-nk6ajttiorffwqcp.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
DEFAULT_MODEL = "qwen3.5-35b-a3b"

SYSTEM_PROMPT = "你是法律案例检索研究中的案件级证据整理助手。只输出 JSON，不输出 Markdown。"

USER_PROMPT = f"""
请只根据输入的单篇刑事案件文本，抽取最多 8 个对“类案检索/相似案例匹配”有用的原子要素。
不要判断该案件和任何查询是否相关；不要输出候选排名、检索分数或相关性标签。

factor_type 只能取：
{", ".join(FACTOR_TYPES)}

每个 factor 必须包含：
- factor_id：按原文顺序 f1, f2, ...
- factor_type
- canonical_text：简洁、可比较的规范化要素文本
- importance：0, 1, 2, 3
- source_field：fact, facts, claims, reason, result, charges, articles, mixed
- evidence_text：对应原文片段；不确定可为空字符串
- evidence_spans：可选诊断数组；如果不确定位置信息可为空数组

抽取优先级：
1. 罪名、法条、裁判结论中真正影响类案相似性的部分；
2. 主体身份/角色，例如组织者、参与者、主犯、从犯、国家工作人员等；
3. 核心行为方式，例如入户抢劫、抽头渔利、非法吸收公众存款、虚构事实骗取财物等；
4. 主观状态，例如非法占有目的、明知、故意、过失；
5. 关键情节/对象/数额/后果，例如数额巨大、造成死亡、多人参与、持刀、未遂/既遂；
6. 程序或救济因素只在会影响相似性时抽取，例如自首、退赔、认罪认罚。

要求：
- 不要抽太碎；同一法律事实可合并成一个可比较 factor。
- 不要只复制长句；canonical_text 应该短而准。
- 如果文本很长，优先抽“事实查明/法院认为/裁判结果”中最核心的 6-8 项。
- 如果文本中有否定、不能认定、证据不足等语义，可以体现在 canonical_text/evidence_text 中。

输出 JSON 结构固定为：
{{
  "factors": [
    {{
      "factor_id": "f1",
      "factor_type": "conduct",
      "canonical_text": "...",
      "importance": 3,
      "source_field": "facts",
      "evidence_text": "...",
      "evidence_spans": []
    }}
  ],
  "evidence_summary": "一句话概括本案用于类案检索的核心证据结构"
}}
"""


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise SystemExit(f"Invalid JSONL at {path}:{line_no}: {exc}") from exc
    return rows


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def stable_hash(value: Any) -> str:
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def cache_path(cache_dir: Path, payload: dict[str, Any], model: str) -> Path:
    key = stable_hash({"prompt_version": PROMPT_VERSION, "model": model, "payload": payload})
    return cache_dir / f"{key}.json"


def existing_ok_case_uids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    done: set[str] = set()
    for row in read_jsonl(path):
        if row.get("status") == "ok" and row.get("case_uid"):
            done.add(str(row["case_uid"]))
    return done


def build_payload(task: dict[str, Any], max_chars: int) -> dict[str, Any]:
    text = str(task.get("text", ""))
    return {
        "case_uid": task.get("case_uid"),
        "role": task.get("role"),
        "official_qid": task.get("official_qid"),
        "candidate_id": task.get("candidate_id"),
        "text_source": task.get("text_source"),
        "text_field": task.get("text_field"),
        "text_chars": task.get("text_chars"),
        "source_text": text[:max_chars],
    }


def complete_json(
    *,
    api_base: str,
    model: str,
    api_key: str,
    payload: dict[str, Any],
    timeout: int,
    max_tokens: int,
    disable_thinking: bool,
) -> tuple[dict[str, Any], str, dict[str, Any]]:
    body: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_PROMPT + "\n\n输入：\n" + json.dumps(payload, ensure_ascii=False)},
        ],
        "temperature": 0,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
    }
    if disable_thinking:
        body["enable_thinking"] = False
        body["thinking_budget"] = 0
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        api_base.rstrip("/") + "/chat/completions",
        data=data,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            raw = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        try:
            detail = exc.read().decode("utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            detail = ""
        raise RuntimeError(f"HTTP {exc.code}: {detail[:800]}") from exc
    envelope = json.loads(raw)
    content = envelope["choices"][0]["message"]["content"]
    return json.loads(content), content, envelope.get("usage", {})


def annotate_one(
    *,
    task: dict[str, Any],
    index: int,
    total: int,
    cache_dir: Path,
    api_base: str,
    model: str,
    api_key: str,
    timeout: int,
    retries: int,
    max_chars: int,
    max_tokens: int,
    disable_thinking: bool,
) -> dict[str, Any]:
    started = time.time()
    case_uid = str(task.get("case_uid"))
    source_text = str(task.get("text", ""))
    source_hash = text_hash(source_text)
    payload = build_payload(task, max_chars=max_chars)
    path = cache_path(cache_dir, payload, model)
    print(f"case {index}/{total} {case_uid}: extracting factors", flush=True)
    try:
        if path.exists():
            cached = json.loads(path.read_text("utf-8"))
            parsed = cached["parsed"]
            raw = cached["raw_content"]
            usage = cached.get("usage", {})
            cache_hit = True
        else:
            last_error = ""
            for attempt in range(1, retries + 1):
                try:
                    attempt_max_chars = max(2000, max_chars // (2 ** (attempt - 1)))
                    payload = build_payload(task, max_chars=attempt_max_chars)
                    path = cache_path(cache_dir, payload, model)
                    if path.exists():
                        cached = json.loads(path.read_text("utf-8"))
                        parsed = cached["parsed"]
                        raw = cached["raw_content"]
                        usage = cached.get("usage", {})
                        cache_hit = True
                        break
                    parsed, raw, usage = complete_json(
                        api_base=api_base,
                        model=model,
                        api_key=api_key,
                        payload=payload,
                        timeout=timeout,
                        max_tokens=max_tokens,
                        disable_thinking=disable_thinking,
                    )
                    path.write_text(
                        json.dumps({"parsed": parsed, "raw_content": raw, "usage": usage}, ensure_ascii=False, indent=2),
                        "utf-8",
                    )
                    cache_hit = False
                    break
                except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError, RuntimeError) as exc:
                    last_error = repr(exc)
                    time.sleep(min(30, attempt * 5))
            else:
                raise RuntimeError(last_error)
        sidecar = CaseSidecar.from_response(
            case_id=case_uid,
            source_hash=source_hash,
            prompt_version=PROMPT_VERSION,
            model=model,
            response=parsed,
            raw_response=raw,
        ).to_dict()
        sidecar.update(
            {
                "case_uid": case_uid,
                "role": task.get("role"),
                "official_qid": task.get("official_qid"),
                "candidate_id": task.get("candidate_id"),
                "text_chars": len(source_text),
                "text_source": task.get("text_source"),
                "text_field": task.get("text_field"),
                "elapsed_sec": round(time.time() - started, 3),
                "cache_hit": cache_hit,
                "usage": usage,
            }
        )
        return sidecar
    except Exception as exc:  # noqa: BLE001
        row = CaseSidecar.failed(
            case_id=case_uid,
            source_hash=source_hash,
            prompt_version=PROMPT_VERSION,
            model=model,
            error=repr(exc),
        ).to_dict()
        row.update(
            {
                "case_uid": case_uid,
                "role": task.get("role"),
                "official_qid": task.get("official_qid"),
                "candidate_id": task.get("candidate_id"),
                "text_chars": len(source_text),
                "text_source": task.get("text_source"),
                "text_field": task.get("text_field"),
                "elapsed_sec": round(time.time() - started, 3),
                "cache_hit": False,
                "usage": {},
            }
        )
        return row


def write_report(path: Path, *, output: Path, input_rows: int, remaining: int, processed_rows: int) -> None:
    rows = read_jsonl(output) if output.exists() else []
    status_counts: dict[str, int] = {}
    factor_counts: list[int] = []
    usage_total = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    cache_hits = 0
    for row in rows:
        status = str(row.get("status", "unknown"))
        status_counts[status] = status_counts.get(status, 0) + 1
        factor_counts.append(len(row.get("factors", []) or []))
        if row.get("cache_hit"):
            cache_hits += 1
        usage = row.get("usage") or {}
        for key in usage_total:
            try:
                usage_total[key] += int(usage.get(key, 0) or 0)
            except (TypeError, ValueError):
                pass
    report = {
        "input_rows": input_rows,
        "remaining_at_start": remaining,
        "processed_this_run": processed_rows,
        "output_rows_total": len(rows),
        "status_counts": status_counts,
        "cache_hits_total": cache_hits,
        "factor_count_stats": {
            "min": min(factor_counts) if factor_counts else None,
            "max": max(factor_counts) if factor_counts else None,
            "mean": round(sum(factor_counts) / len(factor_counts), 3) if factor_counts else None,
        },
        "usage_total_observed": usage_total,
        "output": str(output),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), "utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--cache-dir", default=str(ROOT / "caches" / "case_factor_qwen35b_v51"))
    parser.add_argument("--report", default=str(ROOT / "reports" / "case_factor_qwen35b_v51_report.json"))
    parser.add_argument("--api-base", default=DEFAULT_BASE_URL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--api-key", default=os.environ.get("BAILIAN_API_KEY") or os.environ.get("DASHSCOPE_API_KEY"))
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-chars", type=int, default=12000)
    parser.add_argument("--max-tokens", type=int, default=1800)
    parser.add_argument("--enable-thinking", action="store_true")
    args = parser.parse_args()

    if not args.api_key:
        raise RuntimeError("BAILIAN_API_KEY is required; do not hard-code keys in this script")

    tasks_path = Path(args.tasks)
    output_path = Path(args.output)
    report_path = Path(args.report)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    tasks = read_jsonl(tasks_path)
    done = existing_ok_case_uids(output_path)
    remaining_tasks = [task for task in tasks if str(task.get("case_uid")) not in done]
    if args.limit is not None:
        remaining_tasks = remaining_tasks[: args.limit]

    print(
        json.dumps(
            {
                "event": "start",
                "tasks": str(tasks_path),
                "output": str(output_path),
                "input_rows": len(tasks),
                "already_ok": len(done),
                "remaining_this_run": len(remaining_tasks),
                "model": args.model,
                "workers": args.workers,
                "prompt_version": PROMPT_VERSION,
                "disable_thinking": not args.enable_thinking,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    started = time.time()
    processed = 0
    ok_count = 0
    failed_count = 0
    workers = max(1, int(args.workers))
    if workers == 1:
        for index, task in enumerate(remaining_tasks, 1):
            row = annotate_one(
                task=task,
                index=index,
                total=len(remaining_tasks),
                cache_dir=cache_dir,
                api_base=args.api_base,
                model=args.model,
                api_key=args.api_key,
                timeout=args.timeout,
                retries=args.retries,
                max_chars=args.max_chars,
                max_tokens=args.max_tokens,
                disable_thinking=not args.enable_thinking,
            )
            append_jsonl(output_path, row)
            processed += 1
            ok_count += int(row.get("status") == "ok")
            failed_count += int(row.get("status") != "ok")
            if processed % 10 == 0 or row.get("status") != "ok":
                elapsed = max(1e-9, time.time() - started)
                rate = processed / elapsed
                eta_sec = (len(remaining_tasks) - processed) / rate if rate > 0 else None
                print(
                    json.dumps(
                        {
                            "event": "progress",
                            "processed": processed,
                            "total": len(remaining_tasks),
                            "ok": ok_count,
                            "failed": failed_count,
                            "rate_per_hour": round(rate * 3600, 2),
                            "eta_sec": round(eta_sec, 1) if eta_sec is not None else None,
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [
                executor.submit(
                    annotate_one,
                    task=task,
                    index=index,
                    total=len(remaining_tasks),
                    cache_dir=cache_dir,
                    api_base=args.api_base,
                    model=args.model,
                    api_key=args.api_key,
                    timeout=args.timeout,
                    retries=args.retries,
                    max_chars=args.max_chars,
                    max_tokens=args.max_tokens,
                    disable_thinking=not args.enable_thinking,
                )
                for index, task in enumerate(remaining_tasks, 1)
            ]
            for future in as_completed(futures):
                row = future.result()
                append_jsonl(output_path, row)
                processed += 1
                ok_count += int(row.get("status") == "ok")
                failed_count += int(row.get("status") != "ok")
                if processed % 10 == 0 or row.get("status") != "ok":
                    elapsed = max(1e-9, time.time() - started)
                    rate = processed / elapsed
                    eta_sec = (len(remaining_tasks) - processed) / rate if rate > 0 else None
                    print(
                        json.dumps(
                            {
                                "event": "progress",
                                "processed": processed,
                                "total": len(remaining_tasks),
                                "ok": ok_count,
                                "failed": failed_count,
                                "rate_per_hour": round(rate * 3600, 2),
                                "eta_sec": round(eta_sec, 1) if eta_sec is not None else None,
                            },
                            ensure_ascii=False,
                        ),
                        flush=True,
                    )

    write_report(
        report_path,
        output=output_path,
        input_rows=len(tasks),
        remaining=len(remaining_tasks),
        processed_rows=processed,
    )
    print(
        json.dumps(
            {
                "event": "done",
                "processed": processed,
                "ok": ok_count,
                "failed": failed_count,
                "elapsed_sec": round(time.time() - started, 1),
                "output": str(output_path),
                "report": str(report_path),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
