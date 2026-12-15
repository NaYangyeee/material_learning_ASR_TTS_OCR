"""本机专用小型压测机。--rate 0 闭环，正值为固定到达率，满额丢弃并计数。"""
import argparse
import asyncio
from collections import Counter
import json
import math
import time
import uuid
import base64
import httpx
from client import payload, headers


MIX = ("text", "media", "text", "speak", "refund",
       "media", "conflict", "text", "media", "speak")


def matches(case, obj):
    """只检查本课样本约定的几个字段，绝不把它当成人工语义与听感评分。"""
    expected = "returns" if case == "refund" else "logistics"
    if obj["category"] != expected or obj["needs_human"] != (case in ("refund", "conflict")):
        return False
    if case in ("media", "speak", "conflict"):
        if "物流" not in str(obj.get("transcript", "")) or "DEMO-001" not in str(obj.get("evidence", "")):
            return False
    if case == "speak":
        try:
            raw = base64.b64decode(obj["audio_b64"], validate=True)
            return raw.startswith(b"RIFF") and raw[8:12] == b"WAVE"
        except (ValueError, TypeError):
            return False
    return obj.get("audio_b64") is None


def quantile(samples, q):
    return round(sorted(samples)[math.ceil(len(samples) * q) - 1], 2) if samples else None


async def bench(a):
    pattern = MIX if a.case == "mixed" else (a.case,)
    data = {c: json.dumps(payload(c), ensure_ascii=False).encode() for c in set(pattern)}
    url = f"http://127.0.0.1:{a.port}/v1/tickets"
    counts, latency, good, lag = Counter(), [], [], []
    passed, mismatches = Counter(), Counter()
    pool = httpx.Limits(max_connections=a.concurrency, max_keepalive_connections=a.concurrency)
    async with httpx.AsyncClient(limits=pool, timeout=a.timeout, trust_env=False) as client:
        async def once(i):
            case = pattern[i % len(pattern)]
            t = time.perf_counter()
            try:
                async with asyncio.timeout(a.timeout):
                    res = await client.post(url, headers=headers(uuid.uuid4().hex), content=data[case])
                status = str(res.status_code)
                if status == "200":
                    obj = res.json()
                    if not (isinstance(obj, dict) and obj.get("ticket_id") and obj.get("reply")
                            and obj.get("category") in ("returns", "logistics", "other")
                            and isinstance(obj.get("needs_human"), bool)
                            and (case != "speak" or obj.get("audio_b64"))):
                        status = "invalid_response"
            except (httpx.HTTPError, TimeoutError, ValueError) as e:
                status = type(e).__name__
            ms = (time.perf_counter() - t) * 1000
            counts[status] += 1
            latency.append(ms)
            if status == "200":
                good.append(ms)
                if not matches(case, obj):
                    mismatches[case] += 1
                elif ms <= a.slo_ms:
                    passed[case] += 1
        for i in range(a.warmup):
            await once(i)
        if counts and counts["200"] != a.warmup:
            raise SystemExit(f"预热失败，请检查网关、请求或上游。{dict(counts)}")
        counts.clear()
        passed.clear()
        mismatches.clear()
        latency.clear()
        good.clear()
        start = time.perf_counter()
        if a.rate == 0:
            jobs = iter(range(a.n))
            async def worker():
                for i in jobs:
                    await once(i)
            await asyncio.gather(*(worker() for _ in range(a.concurrency)))
        else:
            active = set()
            for i in range(a.n):
                at = start + i / a.rate
                await asyncio.sleep(max(0, at - time.perf_counter()))
                lag.append(max(0, (time.perf_counter()-at)*1000))
                finished = {t for t in active if t.done()}
                for task in finished:
                    task.result()
                active -= finished
                if len(active) >= a.concurrency:
                    counts["client_dropped"] += 1
                else:
                    active.add(asyncio.create_task(once(i)))
            await asyncio.gather(*active)
        elapsed = time.perf_counter() - start
    out = {
        "case": a.case, "mode": "fixed_rate" if a.rate else "closed",
        "target_rps": a.rate or None, "concurrency_cap": a.concurrency, "planned": a.n,
        "sent": len(latency), "counts": dict(counts), "seconds": round(elapsed, 4),
        "successful_rps": round(len(good) / elapsed, 2),
        "ok_per_planned_pct": round(100 * len(good) / a.n, 2),
        "slo_ms": a.slo_ms, "mismatch_by_case": dict(mismatches),
        "matched_in_time_by_case": dict(passed),
        "matched_in_time_pct": round(100 * sum(passed.values()) / a.n, 2),
        "ok_latency_ms": {f"p{q}": quantile(good, q/100) for q in (50, 95, 99)},
        "all_sent_p95_ms": quantile(latency, .95), "scheduler_p95_lag_ms": quantile(lag, .95)
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    if 100 * sum(passed.values()) / a.n < a.min_pass_pct:
        raise SystemExit(2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--case", choices=["text", "media", "speak", "refund", "conflict", "mixed"], default="text")
    p.add_argument("--slo-ms", type=float, default=3000, help="字段通过且在此时间内完成才计入 matched_in_time")
    p.add_argument("--min-pass-pct", type=float, default=0, help="及时且字段匹配的请求占计划量低于此百分比，退出码为 2")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--rate", type=float, default=0)
    p.add_argument("-n", type=int, default=100)
    p.add_argument("-c", "--concurrency", type=int, default=4)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--timeout", type=float, default=60)
    args = p.parse_args()
    if not (0 < args.slo_ms < float("inf") and 0 <= args.min_pass_pct <= 100):
        p.error("slo-ms 需为正数，min-pass-pct 取值 0..100")
    if not (1 <= args.n <= 100000 and 1 <= args.concurrency <= 256 and 0 <= args.warmup <= 100
            and 0 < args.timeout <= 650 and (args.rate == 0 or .1 <= args.rate <= 1000)):
        p.error("检查参数，n 1..100000，c 1..256，warmup 0..100，timeout (0,650]，rate 0 或 0.1..1000")
    asyncio.run(bench(args))
