"""离线推理。模型下载需单独进行。只使用可信的本地练习文件。"""
from pathlib import Path
import argparse
import time
import wave

HERE = Path(__file__).resolve().parent


def inspect(wav):
    with wave.open(str(wav)) as f:
        duration = f.getnframes() / f.getframerate()
        print(f"{f.getframerate()} Hz · {8*f.getsampwidth()} bit · {f.getnchannels()} ch · {duration:.3f} s")
        return duration


def listen(wav, model):
    from faster_whisper import WhisperModel
    duration = inspect(wav)
    if not duration:
        raise SystemExit("音频为空")
    if not (model / "model.bin").is_file() or not (model / "tokenizer.json").is_file():
        raise SystemExit("请先按 README 下载模型，或用 --model 指向完整的本地 CTranslate2 模型目录")
    engine = WhisperModel(str(model), device="cpu", compute_type="int8", cpu_threads=4, local_files_only=True)
    start = time.perf_counter()
    segments, _ = engine.transcribe(str(wav), language="zh", beam_size=5, temperature=0, condition_on_previous_text=False)
    # segments 是惰性迭代器，不遍历就没真正完成识别。
    rows = [(s.start, s.end, s.text) for s in segments]
    elapsed = time.perf_counter() - start
    for a, b, text in rows:
        print(f"[{a:.2f} → {b:.2f}] {text}")
    print(f"耗时 {elapsed:.3f} s，RTF = {elapsed/duration:.3f}，不含加载")


def read_image(img):
    from rapidocr_onnxruntime import RapidOCR
    engine = RapidOCR()
    start = time.perf_counter()
    rows, _ = engine(str(img))
    elapsed = time.perf_counter() - start
    for box, text, score in rows or []:
        print(f"{score:.3f}  {text}  左上角 {box[0]}")
    print(f"共 {len(rows or [])} 个文本框，耗时 {elapsed:.3f} s，不含加载")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["inspect", "ocr", "asr"])
    p.add_argument("--wav", type=Path, default=HERE / "sample.wav")
    p.add_argument("--image", type=Path, default=HERE / "waybill.png")
    p.add_argument("--model", type=Path, default=Path("models/tiny"))
    args = p.parse_args()
    if args.action == "asr":
        listen(args.wav, args.model)
    elif args.action == "ocr":
        read_image(args.image)
    else:
        inspect(args.wav)
