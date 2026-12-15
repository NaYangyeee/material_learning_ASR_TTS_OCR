"""只连本地网关，使用标准库。示例媒体均为虚构。"""
import argparse
import base64
import json
import os
from pathlib import Path
import urllib.request
import urllib.error
import uuid

ROOT = Path(__file__).resolve().parents[1]


def payload(case):
    value = {"text": {
        "text": "请帮我查一下物流。", "media": "我发了运单，请帮我查物流。",
        "speak": "请帮我查一下物流。", "refund": "请帮我办理退款。",
        "conflict": "运单号 DEMO-002，请帮我查物流。"
    }[case]}
    if case in ("media", "speak", "conflict"):
        for key, file in (("audio_b64", "sample.wav"), ("image_b64", "waybill.png")):
            value[key] = base64.b64encode((ROOT / "demos" / file).read_bytes()).decode("ascii")
    value["speak"] = case == "speak"
    return value


def headers(key):
    d = {"Content-Type": "application/json", "Idempotency-Key": key}
    if os.environ.get("API_KEY"):
        d["X-API-Key"] = os.environ["API_KEY"]
    return d


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("case", nargs="?", choices=["text", "media", "speak", "refund", "conflict"], default="text")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--key", default=uuid.uuid4().hex)
    parser.add_argument("--out", type=Path, help="另存 WAV，不会播放或覆盖文件")
    args = parser.parse_args()
    data = json.dumps(payload(args.case), ensure_ascii=False).encode()
    url = f"http://127.0.0.1:{args.port}/v1/tickets"
    req = urllib.request.Request(url, data, headers(args.key))
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=125) as res:
            answer = json.load(res)
    except urllib.error.HTTPError as exc:
        raise SystemExit(f"HTTP {exc.code} · {exc.read(512).decode('utf-8', errors='replace')}") from exc
    except urllib.error.URLError as exc:
        raise SystemExit(f"请确认网关在本机 {args.port} 端口运行。{exc.reason}") from exc
    speech = answer.pop("audio_b64", None)
    if speech:
        raw = base64.b64decode(speech, validate=True)
        answer["wav_bytes"] = len(raw)
        if args.out:
            with args.out.open("xb") as f:
                f.write(raw)
    print(json.dumps(answer, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
