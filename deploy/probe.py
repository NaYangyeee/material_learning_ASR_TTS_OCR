"""从 stack-lab 运行 python -m deploy.probe asr --small。只发包里的练习数据到回环地址。"""
import argparse
import asyncio
import os
import time
import wave
from io import BytesIO
from pathlib import Path

import httpx

from app.media import check_wav
from app.providers import Providers

HERE = Path(__file__).resolve().parent
DEMOS = HERE.parent / "demos"


def local_settings(small):
    """只读范例中的模型名，防止把测试样本发到环境变量指定的外部系统。"""
    file = HERE / ("small.env" if small else "real.env.example")
    settings = dict(line.split("=", 1) for line in file.read_text(encoding="utf-8").splitlines()
                    if line and not line.startswith("#"))
    os.environ["BACKEND"] = "real"
    for name, port in [("ASR", 8001), ("VLM", 8002), ("LLM", 8002), ("TTS", 8003)]:
        key = "VLM" if name == "LLM" else name
        os.environ[name + "_MODEL"] = settings[key + "_MODEL"]
        os.environ[name + "_BASE_URL"] = f"http://127.0.0.1:{port}/v1"
        os.environ.pop(name + "_API_KEY", None)
    os.environ["TTS_VOICE"] = "vivian"


async def main(args):
    local_settings(args.small)
    async with httpx.AsyncClient(trust_env=False, timeout=httpx.Timeout(120, connect=3)) as client:
        api = Providers(client)
        start = time.perf_counter()
        if args.stage == "asr":
            transcript = await api.transcribe((DEMOS / "sample.wav").read_bytes())
            print(transcript)
            if "物流" not in transcript:
                raise SystemExit("未识别出“物流”，请听原音并人工复核。")
        elif args.stage == "vlm":
            evidence = await api.read_image((DEMOS / "waybill.png").read_bytes(), "image/png")
            print(evidence)
            draft = await api.draft("请帮我查一下物流。", "", evidence)
            print(draft)
            if not all(x in evidence for x in ["DEMO-001", "SHOP-016", "上海仓"]):
                raise SystemExit("关键字段与练习运单不一致，请逐字核对。")
            if draft["category"] != "logistics" or draft["needs_human"]:
                raise SystemExit("分类或转人工结果偏离练习期望，请检查原始证据和提示词。")
        else:
            audio = await api.synthesize("请在订单详情里查看物流轨迹。")
            check_wav(audio)
            with wave.open(BytesIO(audio)) as wav:
                print(f"{wav.getframerate()} Hz，{wav.getnframes() / wav.getframerate():.2f} 秒")
            if args.out:
                with args.out.open("xb") as file:
                    file.write(audio)
                print("请试听", args.out)
        print(f"{args.stage} 请求总耗时 {time.perf_counter() - start:.2f} 秒，含本地校验")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["asr", "vlm", "tts"])
    parser.add_argument("--small", action="store_true")
    parser.add_argument("--out", type=Path, help="只保存新 WAV，不覆盖")
    opts = parser.parse_args()
    if opts.out and opts.stage != "tts":
        parser.error("--out 只用于 tts")
    try:
        asyncio.run(asyncio.wait_for(main(opts), timeout=240))
    except (httpx.HTTPError, ValueError, OSError, TimeoutError) as err:
        raise SystemExit(f"{type(err).__name__} · {err}。请核对容器健康状态与所选模型。") from None
