"""在一次性下载容器里执行。模型版本变更时先审核新快照，再更新此表并切换到新卷。"""
import argparse
import os
from pathlib import Path

REVISIONS = {
    "openai/whisper-large-v3-turbo": "41f01f3fe87f28c78e2fbf8b568835947dd65ed9",
    "Qwen/Qwen2.5-VL-7B-Instruct": "cc594898137f460bfe9f0759e9844b3ce807cfb5",
    "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice": "0c0e3051f131929182e2c023b9537f8b1c68adfe",
    "openai/whisper-small": "973afd24965f72e36ca33b3055d56a652f456b4d",
    "Qwen/Qwen2.5-VL-3B-Instruct-AWQ": "e7b623934290c5a4da0ee3c6e1e57bfb6b5abbf2",
    "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice": "85e237c12c027371202489a0ec509ded67b5e4b5",
}


def download(kind):
    from huggingface_hub import snapshot_download

    model = os.environ[kind.upper() + "_MODEL"]
    revision = REVISIONS[model]
    folder = Path("/weights") / model
    marker = folder / "REVISION"
    if marker.exists() and marker.read_text().strip() != revision:
        raise RuntimeError("此卷已有不同版本，请创建新卷")
    print(f"下载 {model} @ {revision}", flush=True)
    snapshot_download(
        model, revision=revision, local_dir=folder,
        allow_patterns=["*.safetensors", "*.json", "*.txt", "*.jinja", "LICENSE*"],
    )
    if not any(folder.glob("*.safetensors")) or not (folder / "config.json").is_file():
        raise RuntimeError("缺少权重或配置")
    if kind == "tts" and not (folder / "speech_tokenizer" / "model.safetensors").is_file():
        raise RuntimeError("缺少语音 tokenizer")
    marker.write_text(revision + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["asr", "vlm", "tts", "all"])
    stage = parser.parse_args().kind
    for name in (["asr", "vlm", "tts"] if stage == "all" else [stage]):
        download(name)
