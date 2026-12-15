"""在本机 8019 端口对照测试已部署的基座和适配器，仅使用标准库。"""
import argparse
import json
import os
from http.client import HTTPConnection, HTTPException
from pathlib import Path

from lab import CATEGORIES, datasets, messages
from run import BASE, GEN_TOKENS

SCHEMA = {
    "type": "object",
    "properties": {
        "category": {"type": "string", "enum": list(CATEGORIES)},
        "reply": {"type": "string"},
        "needs_human": {"type": "boolean"},
    },
    "required": ["category", "reply", "needs_human"],
    "additionalProperties": False,
}


def request_body(row, model, schema):
    data = {"model": model, "messages": messages(row), "temperature": 0, "max_tokens": GEN_TOKENS}
    if schema:
        data["structured_outputs"] = {"json": SCHEMA}
    return json.dumps(data, ensure_ascii=False).encode()


def ask(payload, headers):
    conn = HTTPConnection("127.0.0.1", 8019, timeout=60)
    try:
        conn.request("POST", "/v1/chat/completions", body=payload, headers=headers)
        result = conn.getresponse()
        if result.status != 200:
            raise ValueError(f"模型服务返回 HTTP {result.status}")
        raw = result.read(131073)
        if len(raw) > 131072:
            raise ValueError("模型服务响应过大")
        choice = json.loads(raw)["choices"][0]
        value = choice["message"]["content"]
        if choice["finish_reason"] != "stop" or not isinstance(value, str):
            raise ValueError("没有完整的文本回复")
        return value
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["base", "ticket-lora"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--schema", action="store_true", help="给 vLLM 增加 JSON 结构约束")
    parser.add_argument("--auth", action="store_true", help="从 LLM_API_KEY 读取本机服务令牌")
    args = parser.parse_args()
    headers = {"Content-Type": "application/json"}
    if args.auth:
        if not os.getenv("LLM_API_KEY"):
            parser.error("未设置 LLM_API_KEY")
        headers["Authorization"] = "Bearer " + os.environ["LLM_API_KEY"]
    model = BASE if args.model == "base" else args.model
    _, rows = datasets()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    failures = 0
    with args.out.open("x", encoding="utf-8") as stream:
        for row in rows:
            try:
                raw = ask(request_body(row, model, args.schema), headers)
            except (OSError, HTTPException, ValueError, KeyError, IndexError, TypeError) as exc:
                failures += 1
                print(row["id"], "服务请求失败或回复不完整，按无效预测计分", type(exc).__name__)
                raw = ""
            print(json.dumps({"id": row["id"], "raw": raw}, ensure_ascii=False), file=stream)
    if failures:
        raise SystemExit(f"{failures} 条请求失败，请检查服务和日志，当前结果包含服务故障。")


if __name__ == "__main__":
    main()
