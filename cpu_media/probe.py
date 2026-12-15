"""使用随包样本逐项验收 CPU 三路，不依赖 GPU、LLM 或 mock。"""
import argparse
import asyncio
import io
import os
from pathlib import Path
import time
import wave

import httpx

from app.media import check_wav
from app.providers import Providers


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "demos"
BASE = "http://127.0.0.1:18081"
SETTINGS = dict(BACKEND="real", ASR_MODEL="whisper-tiny", VLM_MODEL="rapidocr",
                TTS_MODEL="windows-speech", TTS_VOICE="zh")


async def main(dest=None):
    os.environ.update(SETTINGS)
    for name in ("ASR", "VLM", "TTS", "LLM"):
        os.environ.pop(name + "_API_KEY", None)
        os.environ[name + "_BASE_URL"] = BASE + "/v1"
    async with httpx.AsyncClient(timeout=45, trust_env=False) as client:
        api = Providers(client)
        status = (await client.get(BASE + "/health")).raise_for_status().json()
        print(status)
        wav = (DATA / "sample.wav").read_bytes()
        png = (DATA / "waybill.png").read_bytes()
        start = time.perf_counter()
        transcript = await api.transcribe(wav)
        print(f"ASR {time.perf_counter()-start:.3f} s · {transcript}")
        if "物流" not in transcript:
            raise SystemExit("ASR 关键词检查失败，请检查实际转写。")
        start = time.perf_counter()
        evidence = await api.read_image(png, "image/png")
        print(f"OCR {time.perf_counter()-start:.3f} s · {evidence!r}")
        if not all(token in evidence for token in ("DEMO-001", "SHOP-016", "上海仓")):
            raise SystemExit("OCR 字段缺失，请检查原图与输出。")
        start = time.perf_counter()
        reply = "请在订单详情里查看物流轨迹，以承运方的最新记录为准。"
        audio = await api.synthesize(reply)
        check_wav(audio)
        with wave.open(io.BytesIO(audio)) as f:
            duration = f.getnframes() / f.getframerate()
            print(f"TTS {time.perf_counter()-start:.3f} s · {f.getframerate()} Hz · {duration:.3f} s · {len(audio)} B")
            if duration < 1.0:
                raise SystemExit("样本音频异常短，请检查音色和文本。")
        if dest:
            with dest.open("xb") as stream:
                stream.write(audio)
        print((await client.get(BASE + "/stats")).raise_for_status().json())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, help="新建 WAV，不覆盖已有文件")
    asyncio.run(main(p.parse_args().out))
