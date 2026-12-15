"""小显存练习的三个 CPU 模型。只提供网关用到的接口子集，不能接收外部图片 URL。"""
import asyncio
import base64
import io
import logging
import struct
import time
import wave
from email.parser import BytesParser
from email.policy import default
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Literal

import cv2
import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from PIL import Image
from pydantic import BaseModel, Field
from rapidocr_onnxruntime import RapidOCR
from starlette.responses import JSONResponse
from windows_speech import synthesize

MiB = 1024 * 1024
cv2.setNumThreads(1)


class Slot:
    """一个模型一个工作线程。限制队列，在前端取消后也不并行复用引擎。"""

    def __init__(self, fn):
        self.fn = fn
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.metrics = dict(pending=0, completed=0, rejected=0, failed=0,
                            compute_seconds=0.0, wait_seconds=0.0)

    async def run(self, data):
        stat = self.metrics
        if stat["pending"] >= 12:
            stat["rejected"] += 1
            raise HTTPException(429, "CPU queue full", headers={"Retry-After": "1"})
        stat["pending"] += 1
        queued = time.monotonic()

        def work():
            start = time.monotonic()
            stat["wait_seconds"] += start - queued
            try:
                out = self.fn(data)
                stat["completed"] += 1
                return out
            except Exception:
                stat["failed"] += 1
                raise
            finally:
                stat["compute_seconds"] += time.monotonic() - start

        future = asyncio.get_running_loop().run_in_executor(self.pool, work)

        def release(done):
            stat["pending"] -= 1
            if not done.cancelled():
                done.exception()  # 如果请求方先断线，也取回后台线程的异常

        future.add_done_callback(release)
        try:
            return await asyncio.shield(future)
        except (ValueError, OSError, wave.Error, EOFError, struct.error, Image.DecompressionBombError):
            raise HTTPException(422, "Invalid media or empty model output") from None
        except Exception as exc:
            logging.error("Inference failed: %s", type(exc).__name__)
            raise HTTPException(500, "Inference failed") from None


class Engines:
    def __init__(self):
        self.asr = httpx.Client(base_url="http://127.0.0.1:18082", trust_env=False, timeout=28)
        self.asr.get("/health").raise_for_status()
        self.ocr = RapidOCR(intra_op_num_threads=1, inter_op_num_threads=1)
        self.speak("系统就绪。")  # 在接收流量前确认本机具备普通话语音

    def listen(self, raw):
        with wave.open(io.BytesIO(raw), "rb") as src:
            channels, width, hz, n, kind, _ = src.getparams()
            if not (channels in (1, 2) and width == 2 and 8000 <= hz <= 48000 and kind == "NONE"
                    and 0 < n <= 30 * hz and len(src.readframes(n)) == n * width * channels):
                raise ValueError("WAV")
        resp = self.asr.post("/wav", content=raw, headers={"Content-Type": "audio/wav"})
        resp.raise_for_status()
        text = resp.json()["text"].strip()
        if not text:
            raise ValueError("empty ASR")
        return text

    def read(self, url):
        prefix, sep, data = url.partition(",")
        if not sep or prefix not in ("data:image/png;base64", "data:image/jpeg;base64"):
            raise ValueError("data URL required")
        decoded = base64.b64decode(data, validate=True)
        if len(decoded) > 3 * MiB:
            raise ValueError("image too large")
        with Image.open(io.BytesIO(decoded), formats=["PNG", "JPEG"]) as im:
            if im.width * im.height > 8_000_000 or getattr(im, "is_animated", False):
                raise ValueError("image dimensions")
            im.load()
            im = im.convert("RGB")
            rows, _ = self.ocr(im)
        # 用换行保留识别框次序，明确保留缺字，禁止模型自行补全订单信息。
        text = "\n".join(t if score >= 0.8 else "[不清]" for box, t, score in rows or [])
        return text.strip() or "[无文字]"

    def speak(self, text):
        raw = synthesize(text)
        if len(raw) > 2 * MiB:
            raise ValueError("output size")
        with wave.open(io.BytesIO(raw), "rb") as src:
            c, width, hz, n, kind, _ = src.getparams()
            if not (c == 1 and width == 2 and 8000 <= hz <= 48000 and kind == "NONE"
                    and 0 < n <= 30 * hz and len(src.readframes(n)) == n * width):
                raise ValueError("synthesized WAV")
        return raw


@asynccontextmanager
async def lifespan(app):
    models = Engines()
    app.state.slots = {k: Slot(f) for k, f in [
        ("asr", models.listen), ("ocr", models.read), ("tts", models.speak)
    ]}
    yield
    for slot in app.state.slots.values():
        slot.pool.shutdown(wait=True, cancel_futures=True)
    models.asr.close()


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


@app.middleware("http")
async def limit(request: Request, call_next):
    # 仅供已限制媒体大小的网关使用，拒绝未知长度、分块或压缩请求。
    if request.method == "POST":
        size = request.headers.get("content-length", "")
        if not size.isascii() or not size.isdecimal() or len(size) > 10:
            return JSONResponse({"error": "Content-Length required"}, status_code=411)
        if int(size) > 5 * MiB:
            return JSONResponse({"error": "payload too large"}, status_code=413)
        if request.headers.get("content-encoding", "identity") != "identity":
            return JSONResponse({"error": "unsupported encoding"}, status_code=415)
    return await call_next(request)


@app.get("/health")
async def health():
    return {"status": "ready", "device": "cpu",
            "models": ["whisper-tiny", "rapidocr", "windows-speech"]}


@app.get("/stats")
async def stats():
    return {k: slot.metrics.copy() for k, slot in app.state.slots.items()}


@app.post("/v1/audio/transcriptions")
async def transcribe(request: Request):
    mime = request.headers.get("content-type", "")
    if not mime.startswith("multipart/form-data;") or len(mime) > 256:
        raise HTTPException(415, "multipart/form-data required")
    packet = b"Content-Type: " + mime.encode("latin1") + b"\r\n\r\n" + await request.body()
    data = BytesParser(policy=default).parsebytes(packet)
    parts = list(data.iter_parts())
    if len(parts) != 4 or any(p.is_multipart() for p in parts):
        raise HTTPException(422, "Invalid ASR form")
    fields = {p.get_param("name", header="content-disposition"): p.get_payload(decode=True)
              for p in parts}
    raw = fields.pop("file", None)
    if not raw or fields != {"model": b"whisper-tiny", "language": b"zh", "response_format": b"json"}:
        raise HTTPException(422, "Invalid ASR form")
    if len(raw) > 2 * MiB:
        raise HTTPException(413, "WAV too large")
    return {"text": await app.state.slots["asr"].run(raw)}


class ReadRequest(BaseModel):
    model: Literal["rapidocr"]
    messages: list[dict] = Field(min_length=1, max_length=4)


@app.post("/v1/chat/completions")
async def read_image(body: ReadRequest):
    images = []
    for msg in body.messages:
        content = msg.get("content")
        if msg.get("role") != "user" or not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict) and part.get("type") == "image_url":
                image = part.get("image_url")
                if isinstance(image, dict):
                    images.append(image.get("url"))
    if len(images) != 1 or not isinstance(images[0], str):
        raise HTTPException(422, "One embedded image required")
    text = await app.state.slots["ocr"].run(images[0])
    return {"model": body.model, "choices": [{"index": 0, "finish_reason": "stop",
            "message": {"role": "assistant", "content": text}}]}


class SpeechRequest(BaseModel):
    model: Literal["windows-speech"]
    input: str = Field(min_length=1, max_length=100)
    language: Literal["Chinese"] = "Chinese"
    voice: Literal["zh"] = "zh"
    response_format: Literal["wav"] = "wav"


@app.post("/v1/audio/speech")
async def speech(body: SpeechRequest):
    if not body.input.strip():
        raise HTTPException(422, "Empty speech request")
    wav = await app.state.slots["tts"].run(body.input)
    return Response(content=wav, media_type="audio/wav")
