"""测本机 vLLM 的真实流式响应。只发送配套的虚构工单，不需要 PyTorch。"""
import argparse
import asyncio
import hashlib
import json
import math
import os
import platform
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training import lab


SCHEMA = {
    "type": "object",
    "required": ["category", "reply", "needs_human"],
    "properties": {
        "category": {"type": "string", "enum": list(lab.CATEGORIES)},
        "reply": {"type": "string"},
        "needs_human": {"type": "boolean"},
    },
    "additionalProperties": False,
}


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def body_for(args, row, serial):
    # 只复制输入。参考答案留在压测机，用于事后批改。
    if not args.fixed_prompts:
        row = dict(row, text=f"咨询编号 {serial}。{row['text']}")
    body = dict(model=args.model, messages=lab.messages(row), temperature=0,
                max_tokens=args.max_tokens, stream=True, stream_options={"include_usage": True})
    if args.schema:
        body[args.json_mode] = SCHEMA if args.json_mode == "guided_json" else {"json": SCHEMA}
    if args.no_thinking:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    return body


def grade(result, target):
    # 格式错误、提前截断、传输失败都保留在分母内。
    result.update(json_valid=False, shape_valid=False, category_correct=False,
                  human_correct=False, both_correct=False)
    if not result["ok"]:
        return
    try:
        answer = json.loads(result["answer"], object_pairs_hook=lab.unique_object,
                            parse_constant=reject_constant)
    except (ValueError, RecursionError):
        return
    result["json_valid"] = True
    if lab.valid_shape(answer):
        cat = answer["category"] == target["category"]
        human = answer["needs_human"] == target["needs_human"]
        result.update(shape_valid=True, category_correct=cat,
                      human_correct=human, both_correct=cat and human)


def reject_constant(_):
    raise ValueError("非标准 JSON 数值")


async def one(client, args, row, serial, origin):
    """收到 HTTP 200 还不够。检查 SSE 收尾、内容和模型报告的 token 数。"""
    body = body_for(args, row, serial)
    result = dict(serial=serial, case=row["id"], ok=False, error=None, status=None,
                  finish_reason=None, done=False, ttft_ms=None, model=None,
                  prompt_tokens=None, completion_tokens=None, cached_tokens=None)
    parts = []
    start = time.perf_counter()
    result["offset_ms"] = round((start - origin) * 1000, 3)
    try:
        async with asyncio.timeout(args.timeout):
            async with client.stream("POST", "/v1/chat/completions", json=body,
                                     headers={"X-Request-Id": f"course-{serial}"}) as response:
                result["status"] = response.status_code
                if response.status_code != 200:
                    raise RuntimeError(f"http_{response.status_code}")
                if not response.headers.get("content-type", "").startswith("text/event-stream"):
                    raise RuntimeError("not_sse")
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        result["done"] = True
                        break
                    chunk = json.loads(data)
                    if chunk.get("error"):
                        raise RuntimeError("server_stream_error")
                    if chunk.get("model"):
                        result["model"] = chunk["model"]
                        if result["model"] != args.model:
                            raise RuntimeError("unexpected_model")
                    usage = chunk.get("usage")
                    if usage:
                        for key in ("prompt_tokens", "completion_tokens"):
                            result[key] = usage.get(key)
                        details = usage.get("prompt_tokens_details") or {}
                        result["cached_tokens"] = details.get("cached_tokens")
                    for choice in chunk.get("choices", []):
                        piece = choice["delta"].get("content")
                        if piece:
                            if not isinstance(piece, str):
                                raise RuntimeError("non_text_delta")
                            if result["ttft_ms"] is None:
                                result["ttft_ms"] = round((time.perf_counter() - start) * 1000, 3)
                            parts.append(piece)
                        if choice.get("finish_reason"):
                            result["finish_reason"] = choice["finish_reason"]
        if not result["done"]:
            raise RuntimeError("missing_done")
        if result["model"] is None:
            raise RuntimeError("missing_model")
        if result["finish_reason"] != "stop":
            raise RuntimeError("finish_" + str(result["finish_reason"]))
        if not "".join(parts).strip():
            raise RuntimeError("empty_output")
        if not all(type(result[key]) is int and result[key] > 0
                   for key in ("prompt_tokens", "completion_tokens")):
            raise RuntimeError("missing_usage")
        result["ok"] = True
    except RuntimeError as exc:
        result["error"] = str(exc)
    except (httpx.HTTPError, TimeoutError, ValueError, TypeError, KeyError, AttributeError,
            RecursionError, OSError) as exc:
        result["error"] = type(exc).__name__
    result["e2e_ms"] = round((time.perf_counter() - start) * 1000, 3)
    result["answer"] = "".join(parts)
    grade(result, row["target"])
    return result


def quantiles(values):
    values = sorted(values)
    return {f"p{p}": values[math.ceil(len(values) * p / 100) - 1] if values else None
            for p in (50, 95, 99)}


def summarize(results, concurrency, seconds):
    good = [r for r in results if r["ok"]]
    tokens = sum(r["completion_tokens"] for r in good)
    return {
        "concurrency": concurrency, "planned": len(results), "ok": len(good),
        "failed": len(results) - len(good), "seconds": round(seconds, 6),
        "errors": dict(Counter(r["error"] for r in results if not r["ok"])),
        "rps": round(len(good) / seconds, 3),
        "completion_tokens": tokens,
        "prompt_tokens": sum(r["prompt_tokens"] for r in good),
        "output_tokens_per_s": round(tokens / seconds, 3),
        "ttft_ms": quantiles(r["ttft_ms"] for r in good),
        "e2e_ms": quantiles(r["e2e_ms"] for r in good),
        "all_e2e_ms": quantiles(r["e2e_ms"] for r in results),
        **{k: sum(r[k] for r in results) for k in
           ("json_valid", "shape_valid", "category_correct", "human_correct", "both_correct")},
    }


async def run_level(client, args, rows, level, offset):
    # 固定并发闭环。一个请求结束，再补一个。任务队列中的索引只会被取一次。
    jobs = iter(range(args.requests))
    results = [None] * args.requests
    started = now()
    origin = time.perf_counter()

    async def worker():
        for i in jobs:
            serial = f"{offset + i + 1:08d}"
            results[i] = await one(client, args, rows[i % len(rows)], serial, origin)

    await asyncio.gather(*(worker() for _ in range(level)))
    seconds = time.perf_counter() - origin
    return {"started_utc": started, "summary": summarize(results, level, seconds),
            "requests": results}


async def benchmark(args, headers):
    _, rows = lab.datasets()
    meta = {
        "format_version": 1, "started_utc": now(), "python": platform.python_version(),
        "client_os": platform.system(), "httpx": httpx.__version__, "model": args.model,
        "endpoint": f"http://127.0.0.1:{args.port}", "levels": args.levels,
        "requests_per_level": args.requests, "warmup": args.warmup, "timeout_s": args.timeout,
        "temperature": 0, "max_tokens": args.max_tokens, "fixed_prompts": args.fixed_prompts,
        "schema": args.schema, "json_mode": args.json_mode, "no_thinking": args.no_thinking, "auth": bool(headers),
        "script_sha256": digest(Path(__file__)), "lab_sha256": digest(Path(lab.__file__)),
        "holdout_sha256": digest(ROOT / "training" / "holdout.jsonl"),
        "cases": [r["id"] for r in rows], "load": "closed_loop", "quantile": "nearest_rank",
    }
    report = {"meta": meta, "warmup": [], "runs": []}
    pool = httpx.Limits(max_connections=max(args.levels), max_keepalive_connections=max(args.levels))
    async with httpx.AsyncClient(base_url=meta["endpoint"], headers=headers, limits=pool,
                                 trust_env=False, follow_redirects=False, timeout=args.timeout) as client:
        version = (await client.get("/version")).raise_for_status().json()["version"]
        models = (await client.get("/v1/models")).raise_for_status().json()["data"]
        if not version or args.model not in [m["id"] for m in models]:
            raise SystemExit("请先核对 /version 与 /v1/models，当前服务未返回所需版本或模型别名。")
        meta["vllm"] = version
        print(f"vLLM {version} | {args.model}", flush=True)
        origin = time.perf_counter()
        for i in range(args.warmup):
            check = await one(client, args, rows[i % len(rows)], f"W{i+1:07d}", origin)
            report["warmup"].append(check)
            if not check["ok"]:
                print(f"预热失败 {check['error']}，请查看逐请求记录。", flush=True)
                break
        else:
            for i, level in enumerate(args.levels):
                run = await run_level(client, args, rows, level, i * args.requests)
                report["runs"].append(run)
                print(json.dumps(run["summary"], ensure_ascii=False), flush=True)
    meta["ended_utc"] = now()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8", errors="backslashreplace") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    if not report["runs"] or any(r["summary"]["failed"] for r in report["runs"]):
        raise SystemExit(2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, help="从 /v1/models 选择实际服务的模型名")
    p.add_argument("--port", type=int, default=18080)
    p.add_argument("--api-key-env", help="保存本地服务令牌的环境变量名")
    p.add_argument("--levels", default="1,2,4,8")
    p.add_argument("--requests", type=int, default=24, help="每档总请求数")
    p.add_argument("--warmup", type=int, default=3, help="所有档位前共预热多少次")
    p.add_argument("--timeout", type=float, default=120, help="单次请求的总时限，单位秒")
    p.add_argument("--max-tokens", type=int, default=160)
    p.add_argument("--fixed-prompts", action="store_true", help="不在题目中插入流水号")
    p.add_argument("--schema", action="store_true", help="启用 vLLM JSON 约束")
    p.add_argument("--json-mode", choices=["structured_outputs","guided_json"],default="guided_json")
    p.add_argument("--no-thinking", action="store_true", help="仅用于支持 enable_thinking 的模板")
    p.add_argument("--out", required=True, type=Path, help="新 JSON 文件，不覆盖旧数据")
    args = p.parse_args()
    try:
        args.levels = [int(n) for n in args.levels.split(",")]
    except ValueError:
        p.error("--levels 用逗号分隔正整数，例如 1,2,4,8")
    if not (0 < args.port <= 65535 and 0 < args.timeout <= 1800 and args.model.strip()
            and 0 <= args.warmup <= 100 and 0 < args.max_tokens <= 4096
            and 1 <= len(args.levels) <= 32 and all(1 <= n <= min(128, args.requests) for n in args.levels)
            and 1 <= args.requests <= 10000 and args.requests * len(args.levels) <= 20000):
        p.error("请核对端口、模型、时限和负载。每档至少一轮并发，最多 128 并发、总计 20000 单。")
    if args.out.exists():
        p.error("输出文件已存在，请换一个文件名")
    headers = {}
    if args.api_key_env:
        key = os.getenv(args.api_key_env)
        if not key or not key.isascii() or not key.isprintable():
            p.error("请在指定的环境变量中配置有效的本地令牌")
        headers["Authorization"] = f"Bearer {key}"
    try:
        asyncio.run(benchmark(args, headers))
    except (httpx.HTTPError, ValueError, KeyError, TypeError, OSError) as exc:
        raise SystemExit(f"未完成压测，检查 vLLM 端口、鉴权、样本与输出路径。{type(exc).__name__}") from None


if __name__ == "__main__":
    main()
