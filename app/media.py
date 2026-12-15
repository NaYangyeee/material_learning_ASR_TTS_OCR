"""先限流量、再验内容。这里仅接受短音频和静态图片。"""

import base64
import binascii
import struct
import wave
from io import BytesIO

from fastapi import HTTPException
from PIL import Image

MIB = 1024 * 1024
BODY_LIMIT = 7 * MIB
AUDIO_LIMIT = 2 * MIB
IMAGE_LIMIT = 3 * MIB


def decode(value: str, limit: int) -> bytes:
    # Base64 每 3 字节转成 4 个字符。先限制编码长度，解码后再精确检查。
    if len(value) > 4 * ((limit + 2) // 3):
        raise HTTPException(413, "媒体文件太大")
    try:
        raw = base64.b64decode(value, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise HTTPException(422, "请传纯 Base64 字符串") from exc
    if len(raw) > limit:
        raise HTTPException(413, "媒体文件太大")
    return raw


def check_wav(data: bytes) -> None:
    """供入口和 TTS 出口共同调用，由调用方区分 422 与 502。"""
    if not isinstance(data, bytes) or len(data) > AUDIO_LIMIT:
        raise ValueError("WAV 格式或大小异常")
    try:
        with wave.open(BytesIO(data), "rb") as audio:
            channels, width, rate, frames, kind, _ = audio.getparams()
            if (channels not in (1, 2) or width != 2 or kind != "NONE"
                    or not 8000 <= rate <= 48000 or not 0 < frames <= 30 * rate):
                raise ValueError("音频参数异常")
            if len(audio.readframes(frames)) != frames * width * channels:
                raise ValueError("WAV 数据被截断")
    except (wave.Error, EOFError, struct.error, OSError) as exc:
        raise ValueError("WAV 容器损坏") from exc


def read_media(audio_b64: str | None, image_b64: str | None) -> tuple[bytes, bytes, str]:
    wav, image, mime = b"", b"", ""
    if audio_b64 is not None:
        wav = decode(audio_b64, AUDIO_LIMIT)
        try:
            check_wav(wav)
        except ValueError as exc:
            raise HTTPException(422, "仅收 30 秒内、8–48 kHz、16 位、单/双声道 PCM WAV") from exc
    if image_b64 is not None:
        image = decode(image_b64, IMAGE_LIMIT)
        try:
            with Image.open(BytesIO(image), formats=["JPEG", "PNG"]) as picture:
                if picture.width * picture.height > 8_000_000:
                    raise HTTPException(413, "图片超过 800 万像素")
                if getattr(picture, "is_animated", False):
                    raise HTTPException(422, "仅收静态图片")
                mime = "image/png" if picture.format == "PNG" else "image/jpeg"
                picture.load()  # 比只看文件头多做一步，实际尝试解码。
        except (OSError, SyntaxError, ValueError, OverflowError, struct.error,
                Image.DecompressionBombError) as exc:
            raise HTTPException(422, "请传有效的 PNG 或 JPEG 图片") from exc
    return wav, image, mime
