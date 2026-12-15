"""按 prepare → perceive → decide → respond 阅读，模型只有提建议的权限。"""

import asyncio
import base64
import re
import unicodedata
import uuid
from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .media import check_wav, read_media
from .providers import Providers


class TicketIn(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    text: str = Field(default="", max_length=2000)
    audio_b64: str | None = Field(default=None, min_length=1, description="PCM16 WAV，纯 Base64")
    image_b64: str | None = Field(default=None, min_length=1, description="PNG/JPEG，纯 Base64")
    speak: bool = False

    @model_validator(mode="after")
    def require_input(self):
        self.text = self.text.strip()
        if not (self.text or self.audio_b64 or self.image_b64):
            raise ValueError("至少需要文字、录音或图片中的一种")
        return self


class Draft(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    category: Literal["logistics", "returns", "other"]
    reply: str = Field(min_length=1, max_length=300)
    needs_human: bool


class TicketOut(Draft):
    ticket_id: str
    transcript: str
    evidence: str
    audio_b64: str | None


def checked_text(value: str) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > 4000:
        raise ValueError("感知识别结果异常")
    return value.strip()


async def perceive(api: Providers, wav: bytes, image: bytes, mime: str) -> tuple[str, str]:
    # 两个输入彼此独立，可并行处理。一个失败时，TaskGroup 会取消另一个。
    try:
        async with asyncio.TaskGroup() as group:
            asr = group.create_task(api.transcribe(wav)) if wav else None
            ocr = group.create_task(api.read_image(image, mime)) if image else None
    except ExceptionGroup as errors:
        if errors.subgroup((TimeoutError, httpx.TimeoutException)):
            raise TimeoutError("识别超时") from errors
        raise RuntimeError("识别失败") from errors
    return (
        checked_text(asr.result()) if asr else "",
        checked_text(ocr.result()) if ocr else "",
    )


# 只用于演示的保守分流规则。真实系统还要做数据分类、脱敏和人工抽检。
RETURNS = re.compile(r"退款|退费|退货|退钱|退换|退单|退.{0,8}差价|想退|换货|换码|赔偿|赔付|refund")
SENSITIVE = re.compile(r"密码|验证码|身份证|银行卡|转账|打款|支付|投诉|人工客服|password|otp")
HANDOFF = "这类问题需要人工客服核实。请通过官方客服入口联系人工，切勿提供密码或验证码。"
LOGISTICS_TIP = "请在订单详情里查看物流轨迹，以承运方的最新记录为准。"
WAYBILL = re.compile(
    r"(?:运单号|快递单号|物流单号)\s*(?:是|为|[:=#])?\s*"
    r"([A-Z0-9][A-Z0-9_-]{1,62}[A-Z0-9])(?![A-Z0-9_-])"
)


def risk(content: str) -> Draft | None:
    compact = re.sub(r"\s+", "", unicodedata.normalize("NFKC", content)).lower()
    if RETURNS.search(compact):
        return Draft(category="returns", reply=HANDOFF, needs_human=True)
    if SENSITIVE.search(compact):
        return Draft(category="other", reply=HANDOFF, needs_human=True)
    return None


def check_evidence(*sources: str) -> Draft | None:
    # 逐个来源识别，只认明确标注的运单号，避免把订单号也拿来比较。
    normalized = [unicodedata.normalize("NFKC", value).upper() for value in sources]
    numbers = {number for source in normalized for number in WAYBILL.findall(source)}
    if len(numbers) > 1:
        return Draft(category="logistics", needs_human=True,
                     reply="运单号不一致，请核对原始运单并联系人工客服。")
    if any("[不清]" in source or "[无文字]" in source for source in normalized):
        return Draft(category="other", needs_human=True,
                     reply="有信息无法辨认，请补充清晰原件或联系人工客服核实。")
    return None


async def decide(api: Providers, text: str, transcript: str, evidence: str) -> Draft:
    # 图片和录音里的内容也可能要求退款。先检查，命中就跳过语言模型。
    manual = risk("\n".join([text, transcript, evidence])) or check_evidence(text, transcript, evidence)
    if manual:
        return manual
    suggestion = Draft.model_validate(await api.draft(text, transcript, evidence))
    # 允许自动返回的只有普通物流建议。程序从不执行模型生成的工具名或代码。
    if suggestion.needs_human or suggestion.category != "logistics" or risk(suggestion.reply):
        return Draft(category=suggestion.category, reply=HANDOFF, needs_human=True)
    # 没有接订单系统，无法核实配送进度。普通答复只使用审核过的话术。
    return Draft(category="logistics", reply=LOGISTICS_TIP, needs_human=False)


async def run_agent(item: TicketIn, api: Providers) -> TicketOut:
    transcript, evidence = "", ""
    if item.audio_b64 or item.image_b64:
        wav, image, mime = await asyncio.to_thread(read_media, item.audio_b64, item.image_b64)
        transcript, evidence = await perceive(api, wav, image, mime)
    answer = await decide(api, item.text, transcript, evidence)
    spoken = None
    if item.speak:
        output = await api.synthesize(answer.reply)
        check_wav(output)
        spoken = base64.b64encode(output).decode("ascii")
    return TicketOut(
        ticket_id="tk_" + uuid.uuid4().hex,
        transcript=transcript,
        evidence=evidence,
        audio_b64=spoken,
        **answer.model_dump(),
    )
