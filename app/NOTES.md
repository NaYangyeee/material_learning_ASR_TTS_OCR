# 跟一张工单读懂网关

先从项目根目录启动服务，再打开 [交互文档](http://127.0.0.1:8000/docs)。在 `POST /v1/tickets` 里选择 **Try it out**，填入幂等键 `class-001` 和下面的 JSON，再点 **Execute**。配置过 `API_KEY` 时还要填 `X-API-Key`。

```json
{"text":"我的包裹到哪里了？","speak":false}
```

先看三个字段。分类 `category` 应为 `logistics`，`needs_human` 应为 `false`，`reply` 会建议查看订单详情。网关没有订单数据库权限，无法知道包裹的位置。这里的 `ticket_id` 只是本次结果的编号，`needs_human=true` 表示建议转人工，示例没有创建客服工单或发起退款。

## 把问题改一次，观察结果

| 操作 | 预期 | 代码位置 |
| --- | --- | --- |
| 同一把键再发一遍相同内容 | 重用同一个 `ticket_id`，跳过推理 | [main.py](main.py) 的 `reserve` |
| 同一把键改成“我想退款” | 409，防止把两个意图混为一谈 | [main.py](main.py) 的 `reserve` |
| 换一把键再发退款请求 | 200，`returns`，建议转人工，跳过 LLM | [agent.py](agent.py) 的 `risk` |
| 传一张有效图片，并写“运单号 DEMO-002” | mock 的图片结果为 DEMO-001，程序发现冲突，建议转人工 | [agent.py](agent.py) 的 `check_evidence` |
| 换一把键，把文字改为“订单号 SHOP-016”并保留图片 | 订单号和运单号是两类编号，程序不会误判两者冲突 | [测试用例](../tests/test_gateway.py) 的 `test_evidence_gate` |
| 设为 `"speak":true`，记得换键 | `audio_b64` 是 WAV 的 Base64。mock 只发提示音 | [providers.py](providers.py) 的 `synthesize` |

可用下面的 Python 片段试一次冲突。运行时的当前目录为项目根目录，服务在本机 8000 端口运行。

```python
import base64, os, uuid
from pathlib import Path
import httpx

image = base64.b64encode(Path("demos/waybill.png").read_bytes()).decode("ascii")
response = httpx.post(
    "http://127.0.0.1:8000/v1/tickets",
    headers={"Idempotency-Key": uuid.uuid4().hex, "X-API-Key": os.getenv("API_KEY", "")},
    json={"text": "快递单号 DEMO-002", "image_b64": image}, timeout=35, trust_env=False,
)
response.raise_for_status()
print(response.json()["reply"])
```

## 按调用顺序读源码

1. [main.py](main.py) 的 `tickets` 检查密钥和并发数。`receive_ticket` 一边读请求一边限制体积，避免无 `Content-Length` 的分块上传绕过限制。通过校验后，用规范化 JSON 算 SHA-256 摘要，对照幂等键判断是否需要处理。
2. [media.py](media.py) 解码并检查 WAV 和图像。图片解码通过 `asyncio.to_thread` 放到线程里，纯文本跳过这个步骤。
3. [agent.py](agent.py) 的 `perceive` 仅启动需要的感知任务。如果同时有图和声音，两个模型请求并行。任一失败，`TaskGroup` 取消另一个本地任务。远端模型仍可能继续运行。
4. `decide` 先查退款、验证码等风险词，再比对**明确标有运单号、快递单号或物流单号**的编号。它识别 3–64 位字母数字和内部的下划线、连字符，统一全半角及大小写，保留前导零。两个不同的运单号标为 `logistics`，出现 `[不清]` 或 `[无文字]` 标为 `other`，均建议转人工。规则命中就跳过 LLM。省略标签、缺字、方言或隐晦意图都可能漏检。
5. 其余内容交给模型提出分类、回复草稿和是否转人工的建议。程序校验全部字段，只允许低风险物流类自动回复。面向用户的文字取自程序模板，避免模型捏造送达时间或已完成的操作。评估 SFT 时应分别测模型草稿和最终回复。
6. 需要语音时，只把最终回复交给 TTS。合成失败时整次返回错误，客户端可以显式改成仅文本请求。更改请求内容请换幂等键。

## 配置和入参

| 启动时读取的变量 | 默认 | 意义 |
| --- | --- | --- |
| `BACKEND` | `mock` | 全离线走固定结果。设为 `real` 后按 [providers.py](providers.py) 中各路 `*_BASE_URL`、`*_MODEL`、`*_API_KEY` 和 `TTS_VOICE` 调用真实服务 |
| `API_KEY` | 空 | 入口共用密钥。real 模式必须提供，建议使用随机 ASCII 字符。与模型服务密钥分开 |
| `MAX_INFLIGHT` | 8 | 每进程允许 1–256 个在途请求，计入上传、解码和推理。在途限制与每秒请求数是两个指标 |
| `REQUEST_TIMEOUT_S` | 30 | 大于 0 且不超过 600 秒。覆盖读请求和 Agent 处理，按异步取消实现。连接超时单独为 3 秒，HTTP 客户端其余各阶段默认超时为 60 秒 |

- `Idempotency-Key` 必填，使用 1–100 位 ASCII 字母、数字或 `._:-`。业务上推荐每次新操作生成一个随机 UUID，同次重试复用原键。
- 请求为未压缩的 `application/json`，总计最多 7 MiB。三个输入至少提供一个，`text` 最多 2000 个字符，`speak` 只收布尔值。音频和图片字段传纯 Base64 字符串，不加 data URL 前缀。
- `audio_b64` 解码后最多 2 MiB，PCM16 WAV，8–48 kHz，单或双声道，时长不超过 30 秒。合成结果也遵守这两项上限。例如 48 kHz 双声道录 30 秒会超过字节上限。
- `image_b64` 解码后最多 3 MiB，静态 JPEG 或 PNG，最多 800 万像素。`transcript` 与 `evidence` 各最多 4000 字，草稿 `reply` 最多 300 字。

## 遇到错误先看 HTTP 状态

| 状态 | 原因与处理 |
| --- | --- |
| 400、401 | 长度头格式错误，或入口密钥不对。先修正请求 |
| 409 | 有 `Retry-After` 时同键仍在处理，稍后用原键重试。没有这个头表示内容冲突，应核对操作意图 |
| 413、415、422 | 依次检查体积、请求类型、字段与媒体格式 |
| 429 | 已到并发上限。遵守 `Retry-After`，加随机抖动，限制重试次数 |
| 502 | 模型调用失败或输出不符合协议。先查上游，避免盲目重试 |
| 504 | 等待超时。不能由此推断远端已停止计算 |

`GET /health/live` 检查进程能否响应。`GET /health/ready` 只检查本地 HTTP 客户端是否初始化且未关闭。接入真实模型后还需要单独做模型预热、端到端探测和依赖告警。

`GET /metrics` 和工单入口使用相同的密钥。只统计进入工单函数的调用，框架提前拒绝的缺失请求头等错误不计入。按状态码聚合 `ticket_requests_total`，另有 `ticket_inflight`、`ticket_cache_hits_total`、`ticket_duration_seconds_sum` 和 `ticket_duration_seconds_count`。计时从进入处理函数到返回结果对象，不含网络发回时间。总时长除以次数只能算平均值。要看 p95，请从客户端采样或加直方图。

## 扩容前要换掉什么

- 只有一个事件循环里，“检查再占位”才能靠中间没有 `await` 避免竞争。一次在途请求只保留一个键。失败或取消后释放，成功后进程内最多保留 32 份完整结果，5 分钟后不再命中，下一次检查时清理。重启或多副本会影响去重。上线前按租户和操作划分键空间，用共享存储原子占位、校验摘要并约束业务写入的唯一性。
- 入口共用密钥适于隔离环境练习，无法识别租户。真实数据还需要租户鉴权、最小权限、TLS、保留期限、日志脱敏和访问审计。识别内容在返回值和缓存中可能含个人信息。示例使用合成数据即可。
- 这里按请求个数限制并发。真实 GPU 容量还取决于音频时长、像素、上下文和输出 token。扩容前使用固定混合流量测每路模型，再做配额、有限队列和背压。超时无法强制中止已在执行的线程任务，入口层还须限制上传时间、连接数和请求体积。

回归命令为 `python -m unittest tests.test_gateway -v`。测试在内存里走完整 ASGI 请求，覆盖异常分支，无需下载模型。通过这些测试只能证明接口逻辑符合预期，真实识别质量和容量要另外测量。
