"""检查课程练习包是否完整。仅运行校验，不加载模型或上传数据。"""
from pathlib import Path
import hashlib
import sys

ROOT = Path(__file__).resolve().parent


def check():
    bad = 0
    lines = (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    for line in lines:
        expected, name = line.split("  ", 1)
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():
            print("文件缺失或路径不正确", name)
            bad += 1
        elif hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            print("文件已改变", name)
            bad += 1
    print(f"清单共 {len(lines)} 项，差异 {bad} 项。新增文件不参与比较。")
    return int(bad != 0)


if __name__ == "__main__":
    sys.exit(check())
