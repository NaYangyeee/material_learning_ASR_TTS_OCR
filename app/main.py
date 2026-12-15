"""单进程教学网关。用 uvicorn app.main:app 启动。"""

import asyncio
import hashlib
import hmac
import os
import re
import time
from collections import Counter, OrderedDict
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import ValidationError
from starlette.requests import ClientDisconnect

from .agent import TicketIn, TicketOut, run_agent
from .media import BODY_LIMIT
from .providers import Providers


class Gateway:
    """仅在一个事件循环内使用。检查和占位之间没有 await。"""

    def __init__(self, client: httpx.AsyncClient):
        self.key = os.getenv("API_KEY", "")
        if os.getenv("BACKEND", "mock").strip().lower() == "real" and not self.key.strip():
            raise ValueError("real 模式要求设置 API_KEY")
        self.limit = int(os.getenv("MAX_INFLIGHT", "8"))
        self.timeout = float(os.getenv("REQUEST_TIMEOUT_S", "30"))
        if not 1 <= self.limit <= 256 or not 0 < self.timeout <= 600:
            raise ValueError("MAX_INFLIGHT 须为 1–256，REQUEST_TIMEOUT_S 须大于 0 且不超过 600")
        self.api = Providers(client)
        self.client = client
        self.inflight = 0
        self.pending: set[str] = set()
        self.done: OrderedDict[str, tuple[float, bytes, TicketOut]] = OrderedDict()
        self.hits = 0
        self.counts: Counter[int] = Counter()
        self.seconds = 0.0

    def authorize(self, supplied: str) -> None:
        if self.key and not hmac.compare_digest(self.key.encode(), supplied.encode()):
            raise HTTPException(401, "API 密钥无效")

    def reserve(self, key: str, digest: bytes) -> TicketOut | None:
        now = time.monotonic()
        while self.done and next(iter(self.done.values()))[0] <= now:
            self.done.popitem(last=False)
        if key in self.pending:
            raise HTTPException(409, "同一幂等键正在处理，请稍后重试", headers={"Retry-After": "1"})
        if key in self.done:
            _, previous, output = self.done[key]
            if previous != digest:
                raise HTTPException(409, "同一幂等键不能配合不同内容使用")
            self.hits += 1
            return output
        self.pending.add(key)
        return None

    def save(self, key: str, digest: bytes, output: TicketOut) -> None:
        self.done[key] = (time.monotonic() + 300, digest, output)
        if len(self.done) > 32:
            self.done.popitem(last=False)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 复用 HTTP 连接，避免每次推理都重新握手。不继承操作系统的代理地址。
    async with httpx.AsyncClient(trust_env=False, timeout=httpx.Timeout(60, connect=3)) as client:
        app.state.gateway = Gateway(client)
        yield


app = FastAPI(title="多模态售后工单练习", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def hide_invalid_input(request: Request, error: RequestValidationError):
    return JSONResponse({"detail": "请检查请求头和参数"}, status_code=422)


@app.get("/health/live")
async def live():
    return {"status": "ok"}


@app.get("/health/ready")
async def ready(request: Request):
    gateway = getattr(request.app.state, "gateway", None)
    if gateway is None or gateway.client.is_closed:
        raise HTTPException(503, "服务尚未就绪")
    return {"status": "ready"}


@app.get("/metrics", response_class=PlainTextResponse)
async def metrics(request: Request, x_api_key: str = Header("")):
    state: Gateway = request.app.state.gateway
    state.authorize(x_api_key)
    lines = [
        "# TYPE ticket_inflight gauge",
        f"ticket_inflight {state.inflight}",
        "# TYPE ticket_cache_hits_total counter",
        f"ticket_cache_hits_total {state.hits}",
        "# TYPE ticket_duration_seconds summary",
        f"ticket_duration_seconds_sum {state.seconds:.6f}",
        f"ticket_duration_seconds_count {sum(state.counts.values())}",
        "# TYPE ticket_requests_total counter",
    ]
    for status, count in sorted(state.counts.items()):
        lines.append(f'ticket_requests_total{{status="{status}"}} {count}')
    return PlainTextResponse("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")


async def receive_ticket(request: Request) -> TicketIn:
    mime = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if mime != "application/json" or request.headers.get("content-encoding", "identity") != "identity":
        raise HTTPException(415, "需要未压缩的 application/json")
    length = request.headers.get("content-length")
    if length is not None:
        if not re.fullmatch(r"[0-9]{1,20}", length):
            raise HTTPException(400, "Content-Length 格式错误")
        if int(length) > BODY_LIMIT:
            raise HTTPException(413, "请求超过 7 MiB")
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > BODY_LIMIT:
            raise HTTPException(413, "请求超过 7 MiB")
        body.extend(chunk)
    try:
        return TicketIn.model_validate_json(body)
    except ValidationError as exc:
        raise HTTPException(422, "请检查 JSON 字段和输入长度，至少提供一种输入") from exc


async def process(request: Request, state: Gateway, key: str) -> TicketOut:
    item = await receive_ticket(request)
    digest = hashlib.sha256(item.model_dump_json().encode()).digest()
    cached = state.reserve(key, digest)
    if cached is not None:
        return cached
    try:
        output = await run_agent(item, state.api)
        state.save(key, digest, output)
        return output
    finally:
        # 失败、取消、超时均释放占位，只有成功才保存结果。
        state.pending.discard(key)


# 手动读流才能在解析 JSON 前实施上限，同时为 /docs 提供表单结构。
BODY_DOC = {
    "requestBody": {
        "required": True,
        "content": {"application/json": {
            "schema": TicketIn.model_json_schema(),
            "example": {"text": "请帮我查一下物流", "speak": False},
        }},
    },
}


@app.post("/v1/tickets", openapi_extra=BODY_DOC)
async def tickets(
    request: Request,
    idempotency_key: str = Header(...),
    x_api_key: str = Header(""),
) -> TicketOut:
    state: Gateway = request.app.state.gateway
    start = time.monotonic()
    status = 500
    try:
        state.authorize(x_api_key)
        if not re.fullmatch(r"[a-zA-Z0-9._:-]{1,100}", idempotency_key):
            raise HTTPException(422, "幂等键只允许 1–100 位 ASCII 字母、数字或 . _ : -")
        if state.inflight >= state.limit:
            raise HTTPException(429, "当前请求过多", headers={"Retry-After": "1"})
        state.inflight += 1
        try:
            async with asyncio.timeout(state.timeout):
                output = await process(request, state, idempotency_key)
            status = 200
            return output
        finally:
            state.inflight -= 1
    except HTTPException as exc:
        status = exc.status_code
        raise
    except ClientDisconnect:
        status = 499
        raise HTTPException(status, "客户端已断开") from None
    except asyncio.CancelledError:
        status = 499
        raise
    except (TimeoutError, httpx.TimeoutException) as exc:
        status = 504
        raise HTTPException(status, "处理超时") from exc
    except (httpx.HTTPError, RuntimeError, ValueError) as exc:
        status = 502
        raise HTTPException(status, "模型服务不可用或返回格式异常") from exc
    finally:
        state.counts[status] += 1
        state.seconds += time.monotonic() - start
