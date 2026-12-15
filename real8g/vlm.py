"""离线读取教学面单。fetch 只取经过哈希清单校验的权重和分词配置。"""
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib
import urllib.request
import time
import json
import os

REPO = "HuggingFaceTB/SmolVLM-256M-Instruct"
REV = "d039ab0d4b9311b617e8ffec1d06c8464364aeb3"
FILES = {
    "model.safetensors": (513028808, "74dea5904032e5ae99a2e0eef5179e6ac0f1dedc3ab0c7c2a5d4d387c843203e"),
    "added_tokens.json": (4739, "71dc811700b6aa9274d3697ee7d4fb2d5375e766"),
    "chat_template.json": (516, "510ce0da08797a605b226604f558662fbba02b7c"),
    "config.json": (7353, "1c09d62975f946e7e07f62ec4db3f16c9c701144"),
    "generation_config.json": (136, "14051e31eab5938a09976bf8c3e4769491f53a80"),
    "merges.txt": (466391, "69503b13f727ba3812b6803e97442a6de05ef5eb"),
    "preprocessor_config.json": (486, "893236748032d4bf033823d6a4a0d62b78b6bc0e"),
    "processor_config.json": (68, "b3b1deadd0e6e18c2070fdb0c29074892ea58ffe"),
    "special_tokens_map.json": (1069, "647565708c361dc42350b5c7b79c46a4ff153b18"),
    "tokenizer.json": (3548256, "a4005d1cf3170a31600a5c96f95768166cbc2b28"),
    "tokenizer_config.json": (28336, "232c583dd25339ca8d9b30ca71e6703e69ab26ae"),
    "vocab.json": (800662, "0ad5ecc2035b7031b88afb544ee95e2d49baa484")
}


def matches(path, size, digest):
    if not path.is_file() or path.stat().st_size != size:
        return False
    h = hashlib.sha256() if len(digest) == 64 else hashlib.sha1(f"blob {size}\0".encode())
    with path.open("rb") as stream:
        while block := stream.read(1048576):
            h.update(block)
    return h.hexdigest() == digest


def fetch(folder):
    folder.mkdir(parents=True, exist_ok=True)
    opener = urllib.request.build_opener()
    def chunk(job):
        name, start, end = job
        path = folder / f"{name}.{start}.part"
        n = end - start + 1
        if path.exists() and path.stat().st_size == n:
            return path
        hf = f"https://huggingface.co/{REPO}/resolve/{REV}/{name}"
        ms = f"https://www.modelscope.cn/models/{REPO}/resolve/master/{name}"
        urls = [ms, hf + "?download=true", hf, ms] if n < FILES[name][0] else [hf.replace("/resolve/", "/raw/"), ms, hf + "?download=true"]
        for url in urls:
            try:
                hdr = {"Range": f"bytes={start}-{end}"} if n < FILES[name][0] else {}
                with opener.open(urllib.request.Request(url, headers=hdr), timeout=35) as resp:
                    if hdr and resp.headers.get("Content-Range", "") != f"bytes {start}-{end}/{FILES[name][0]}":
                        raise ValueError("Unexpected Content-Range")
                    data = resp.read(n + 1)
                    if len(data) != n:
                        raise ValueError("Truncated file")
                path.write_bytes(data)
                print("OK", name, start, n, flush=True)
                return path
            except (OSError, ValueError) as e:
                print(name, start, type(e).__name__, getattr(e,"code",None), flush=True)
        raise RuntimeError(f"{name} chunk {start} unavailable")

    jobs = {}
    block = 8 * 1024 * 1024
    with ThreadPoolExecutor(max_workers=8) as pool:
        for name, (size, digest) in sorted(FILES.items(), key=lambda t: t[1][0]):
            target = folder / name
            if target.exists():
                if not matches(target, size, digest):
                    raise ValueError(f"已有文件摘要不符，请换目录 {name}")
                continue
            jobs[name] = [pool.submit(chunk, (name, i, min(i + block, size) - 1)) for i in range(0, size, block)]
        for name, futures in jobs.items():
            temp = folder / (name + ".partial")
            with temp.open("wb") as out:
                for future in futures:
                    out.write(future.result().read_bytes())
            if not matches(temp, *FILES[name]):
                raise ValueError(f"文件摘要不符 {name}，请换目录重试")
            temp.rename(folder / name)
            for future in futures:
                future.result().unlink()
            print("Verified", name, flush=True)


def infer(folder, image_path, dest):
    for name, info in FILES.items():
        if not matches(folder / name, *info):
            raise SystemExit(f"缺少指定版本或摘要不一致 {name}")
    import torch
    import transformers
    import PIL
    from PIL import Image
    from transformers import AutoProcessor, AutoModelForVision2Seq
    import platform
    if not torch.cuda.is_available():
        raise SystemExit("本实验要求可用的 NVIDIA GPU")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    processor = AutoProcessor.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    model = AutoModelForVision2Seq.from_pretrained(
        folder, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa").eval().to("cuda")
    torch.cuda.synchronize()
    loaded = time.perf_counter()
    pic = Image.open(image_path).convert("RGB")
    prompt = "Read the shipping label. Copy all the alphanumeric identifiers exactly as printed, including hyphens and leading zeros. Write the two identifiers on separate lines, top to bottom."
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    inputs = processor(text=text, images=[pic], return_tensors="pt").to("cuda")
    inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
    torch.cuda.synchronize()
    ready = time.perf_counter()
    with torch.inference_mode():
        ids = model.generate(**inputs, max_new_tokens=80, do_sample=False)
    torch.cuda.synchronize()
    stop = time.perf_counter()
    count = inputs["input_ids"].size(1)
    generated = ids[:, count:]
    answer = processor.batch_decode(generated, skip_special_tokens=True)[0]
    report = {
        "repo": REPO, "revision": REV, "weights_sha256": FILES["model.safetensors"][1],
        "python": platform.python_version(), "torch": torch.__version__,
        "transformers": transformers.__version__, "pillow": PIL.__version__,
        "gpu": torch.cuda.get_device_name(), "cuda": torch.version.cuda,
        "dtype": "bfloat16", "attention": "sdpa", "do_sample": False, "max_new_tokens": 80,
        "image": image_path.name, "image_size": list(pic.size),
        "image_sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
        "prompt": prompt, "input_tokens": count, "output_tokens": generated.shape[1],
        "answer": answer, "exact_ordered_ids": answer.strip().splitlines() == ["DEMO-001", "SHOP-016"],
        "model_load_s": round(loaded - start, 4), "preprocess_s": round(ready - loaded, 4),
        "first_generation_s": round(stop - ready, 4),
        "torch_peak_allocated_MiB": round(torch.cuda.max_memory_allocated()/2**20, 2),
        "torch_peak_reserved_MiB": round(torch.cuda.max_memory_reserved()/2**20, 2),
    }
    encoded = json.dumps(report, ensure_ascii=False, indent=2)
    print(encoded)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("x", encoding="utf-8", newline="\n") as out:
        out.write(encoded + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["fetch", "infer"])
    p.add_argument("--model", type=Path, default=Path("models/smolvlm"))
    p.add_argument("--image", type=Path, default=Path("demos/waybill.png"))
    p.add_argument("--out", type=Path, default=Path("runs/vlm.json"))
    args = p.parse_args()
    if args.action == "fetch":
        fetch(args.model)
    else:
        infer(args.model, args.image, args.out)

