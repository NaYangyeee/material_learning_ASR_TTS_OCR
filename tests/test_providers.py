"""只模拟 HTTP 上游，覆盖真实请求编码与响应检查。没有模型下载。"""

import json
import os
import unittest
from unittest.mock import patch

import httpx

from app.providers import Providers, _beep


def completion(text, reason="stop"):
    return httpx.Response(200, json={
        "choices": [{"message": {"content": text}, "finish_reason": reason}],
    })


class ProvidersTest(unittest.IsolatedAsyncioTestCase):
    async def api(self, handler, **options):
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler), trust_env=False)
        self.addAsyncCleanup(client.aclose)
        with patch.dict(os.environ, {"BACKEND": "real", **options}, clear=True):
            return Providers(client)

    async def test_end_to_end_contract(self):
        draft = {"category": "logistics", "reply": "请查看订单。", "needs_human": False}

        def handler(request):
            self.assertEqual(request.method, "POST")
            self.assertEqual(request.url.host, "127.0.0.1")
            port = request.url.port
            if port == 8001:
                self.assertEqual(request.url.path, "/v1/audio/transcriptions")
                self.assertIn("multipart/form-data", request.headers["content-type"])
                self.assertIn(b'filename="clip.wav"', request.content)
                self.assertIn(b'whisper-large-v3-turbo', request.content)
                self.assertIn(b'RIFF', request.content)
                return httpx.Response(200, json={"text": "查物流。"})
            body = json.loads(request.content)
            if port == 8003:
                self.assertEqual(request.url.path, "/v1/audio/speech")
                self.assertEqual(body["language"], "Chinese")
                self.assertEqual(body["input"], draft["reply"])
                self.assertEqual(body["response_format"], "wav")
                return httpx.Response(200, content=_beep())
            self.assertEqual(request.url.path, "/v1/chat/completions")
            content = body["messages"][1]["content"]
            if port == 8002:
                self.assertEqual(content[0]["image_url"]["url"], "data:image/png;base64,YWJj")
                self.assertEqual(request.headers["Authorization"], "Bearer vlm-secret")
                return completion("运单号：0001")
            self.assertEqual(port, 8019)
            self.assertNotIn("authorization", request.headers)
            self.assertEqual(body["model"], "new-lora")
            self.assertEqual(json.loads(content)["evidence"], "运单号：0001")
            self.assertFalse(body["structured_outputs"]["json"]["additionalProperties"])
            return completion(json.dumps(draft))

        api = await self.api(handler, LLM_BASE_URL="http://127.0.0.1:8019/v1",
                             LLM_MODEL="new-lora", VLM_API_KEY="vlm-secret")
        text = await api.transcribe(_beep())
        image = await api.read_image(b"abc", "image/png")
        self.assertEqual(text, "查物流。")
        self.assertEqual(await api.draft("", text, image), draft)
        self.assertEqual(await api.synthesize(draft["reply"]), _beep())

    async def test_rejects_invalid_draft_and_truncation(self):
        valid = '{"category":"other","reply":"好","needs_human":true}'
        for content, reason in (
            (valid, "length"), ("invalid", "stop"), (valid.replace("true", "1"), "stop"),
            (valid.replace("other", "admin"), "stop"), (valid[:-1] + ',"tool":"run"}', "stop"),
            (valid[:-1] + ',"reply":"重复"}', "stop"),
        ):
            with self.subTest(content=content, reason=reason):
                api = await self.api(lambda _: completion(content, reason))
                with self.assertRaises(ValueError):
                    await api.draft("你好", "", "")

    async def test_limits_and_errors(self):
        api = await self.api(lambda _: httpx.Response(200, content=b"x" * 131073))
        with self.assertRaisesRegex(ValueError, "响应过大"):
            await api.transcribe(_beep())
        api = await self.api(lambda _: httpx.Response(200, content=b"<html>error</html>"))
        with self.assertRaises(ValueError):
            await api.synthesize("测试")
        api = await self.api(lambda _: httpx.Response(302, headers={"Location": "/elsewhere"}))
        with self.assertRaises(httpx.HTTPStatusError):
            await api.synthesize("测试")
        with self.assertRaises(ValueError):
            await self.api(lambda _: None, VLM_BASE_URL="http://example.org/v1")
