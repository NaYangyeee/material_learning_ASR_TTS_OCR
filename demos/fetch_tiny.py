"""下载固定版本的公开 ASR 权重并校验，不发送本地媒体。"""
import argparse
from pathlib import Path
import hashlib
from urllib.request import urlopen

REV = "d90ca5fe260221311c53c58e660288d3deb8d356"
BASE = f"https://huggingface.co/Systran/faster-whisper-tiny/resolve/{REV}/"
FILES = {
    "config.json": (2249, "3baa18e2b321a2f489614607852a729fcd516480"),
    "tokenizer.json": (2203239, "7818adb6de9fa3064d3ff81226fdd675be1f6344"),
    "vocabulary.txt": (459861, "c9074644d9d1205686f16d411564729461324b75"),
    "model.bin": (75538270, "dcb76c6586fc06cbdac6dd21f14cfd129cc4cdd9dce19bf4ffa62e59cbe6e6d1"),
}


def verify(data, size, digest):
    if len(data) != size:
        return False
    # 仓库小文件使用 Git blob ID，LFS 权重使用 SHA-256。
    if len(digest) == 40:
        return hashlib.sha1(f"blob {size}\0".encode() + data).hexdigest() == digest
    return hashlib.sha256(data).hexdigest() == digest


def fetch(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name, (size, digest) in FILES.items():
        target = folder / name
        if target.exists():
            if target.stat().st_size != size or not verify(target.read_bytes(), size, digest):
                raise SystemExit(f"已有文件与指定版本不符，请换个目录：{target}")
        else:
            print(f"下载 {name} …", flush=True)
            suffix = "?download=true" if name == "model.bin" else ""
            with urlopen(BASE + name + suffix, timeout=120) as response:
                data = response.read(size+1)
            if not verify(data, size, digest):
                raise SystemExit(f"{name} 校验失败，没有保存。请检查网络或权重版本。")
            with target.open("xb") as f:
                f.write(data)
        print(f"已验证 {target}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("models/tiny"))
    fetch(p.parse_args().out)
