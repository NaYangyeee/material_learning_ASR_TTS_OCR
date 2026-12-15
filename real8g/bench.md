# 让一张显卡同时回答多位顾客

先按 [8 GB 实机复现](README.md) 启动真实 vLLM，再在项目根目录另开终端运行下列命令。脚本直连本机模型接口，测的是**文本推理**。语音识别、图片识别、朗读和 FastAPI 网关的耗时另见 [端到端混合请求报告](results/gw1/report.json)。

## 先知道自己正在测谁

压测机需要 Python 3.11 或 3.12 和 HTTPX 0.28.1，无需再加载模型。Windows PowerShell 中，沿用实机手册第 1 节已安装依赖的 `.venv-media`。如果你另开了终端，重新设置 `$py`。

```powershell
$py = (Resolve-Path .\.venv-media\Scripts\python.exe).Path
& $py -c "import httpx; print(httpx.get('http://127.0.0.1:18765/v1/models',trust_env=False).json())"
```

在 `data` 中找 `id`。本轮服务的基座名是 `base`，微调后的别名是 `ticket-lora`。**本轮宿主机端口为 18765，请显式传入 `--port 18765`。** 若服务器要求鉴权，请使用已设好令牌的环境变量，给压测命令追加 `--api-key-env LLM_API_KEY`。此时上面的无鉴权查询会被拒绝，直接用配置里的模型别名运行即可。

脚本只访问 `127.0.0.1`，不继承系统代理，不跟随重定向。它先检查 `/version` 和 `/v1/models`，随后向 `/v1/chat/completions` 发流式请求。不会连接其他服务，也没有模拟后端或自动回退路径。

## 复现实测的两个对照组

下面分别测基座和 LoRA。输出到新的本地目录，保留随仓库发布的原始结果。使用同一张卡和同一服务，等第一条完成再发第二条。若只想先确认请求能不能正常完成，可先用 `--levels 1 --requests 6 --warmup 0`，并另换一个输出文件名。

```powershell
foreach ($name in "base","ticket-lora") {
    & $py -u real8g/meter.py --csv "runs/bench-local/$name.csv" --port 18765 --model $name --levels 1,2,4,8 --requests 24 --warmup 3 --schema --out "runs/bench-local/$name.json"
    if ($LASTEXITCODE -ne 0) { throw "$name 压测失败，请检查报告和服务日志" }
}
```

实测用 [meter.py](meter.py) 调用 [bench.py](bench.py)，同时每约 500 毫秒采样一次 GPU 0。[基座 CSV](results/bench1/base.csv) 和 [LoRA CSV](results/bench1/ticket-lora.csv) 中每次采样的整卡已用显存均为 4672 MiB。采样看不到两次读数之间的瞬时变化，也包括引擎预留和其他进程。只测试接口时，可将 `real8g/meter.py --csv "runs/bench-local/$name.csv"` 换成 `real8g/bench.py`，其余参数不变。

每个模型先预热 3 单，正式计时 4 × 24 = 96 单。两组共 192 个计时请求和 6 个预热请求。每档最多同时在途 1、2、4、8 单。一个请求结束就补一个，直到本档计划发完。这叫闭环压测。服务变慢时发压速度会跟着下降。它适合观察并发增加后的延迟和吞吐，无法证明持续高到达率下队列会保持稳定。

- 默认单次总时限 120 秒，`--timeout` 可以改。温度固定为 0，最多生成 160 个 token。请将 `--max-tokens` 与待比版本设成同一个值。
- 默认取 [留出题](../training/holdout.jsonl)，每一档从第一条开始循环，使用 [训练时的消息模板](../training/lab.py)。在 `text` 前加流水号，减少整条请求完全重复的情况。模型不会看见参考答案。本次服务启动时用 `--no-enable-prefix-caching` 关闭前缀缓存。改用其他服务器时要记录该开关，重复提示可能命中缓存。
- `--fixed-prompts` 只在请求头和报告里区分序号，模型读到原题。若要比较微调前后的原题得分，两边都加这个参数。六道题各跑四遍仍然只有六个不同案例，不能当作 24 道独立测试题。
- **`--schema` 默认发送 `guided_json`，对应本机实测的 vLLM 0.10.2。** 省略 `--schema` 就自由生成。其他版本若要求 `structured_outputs.json`，改为 `--schema --json-mode structured_outputs`。比较基座和微调版时保持开关一致。若使用支持关闭思考的模板，可给两边都加 `--no-thinking`。本次没加这个参数。

## 实测发现了什么

以下是 RTX 5060 Laptop 8 GB 上的单次记录。时间单位为毫秒，速率以整档用时为分母。点开 [基座](results/bench1/base.json) 或 [LoRA](results/bench1/ticket-lora.json)，可以核对每个回答和计时。

| 模型 | 并发 | 完整响应 | 单/秒 | 输出 token/秒 | 首块 p50 | 总延迟 p95 |
|---|---:|---:|---:|---:|---:|---:|
| 基座 | 1 | 24/24 | 1.079 | 44.165 | 37.345 | 1250.578 |
| 基座 | 2 | 24/24 | 1.995 | 80.065 | 52.067 | 1157.046 |
| 基座 | 4 | 24/24 | 4.043 | 155.842 | 51.611 | 1147.715 |
| 基座 | 8 | 24/24 | 7.240 | 272.398 | 56.594 | 1280.898 |
| LoRA | 1 | 24/24 | 0.695 | 23.704 | 57.117 | 1672.690 |
| LoRA | 2 | 24/24 | 1.250 | 43.957 | 88.268 | 2114.708 |
| LoRA | 4 | 24/24 | 2.300 | 80.201 | 95.740 | 2356.706 |
| LoRA | 8 | 24/24 | 4.051 | 141.122 | 95.421 | 2326.842 |

**让学员先选一个数字报价，再追问它算到了哪一步。** LoRA 在并发 8 时每秒完成 4.051 条文本生成。这个数字没包含图片和声音。实际网关在并发 4 的混合请求中每秒完成 1.13 单，20 单中只有 9 单在三秒内通过样例字段检查。两组流量的工作内容和并发不同，不能直接相减求某一模型的耗时。

每档的 24 个响应中，基座和 LoRA 都只有 4 个同时判断对类别和人工标记。计时用的六道题反复出现，且带流水号。请用 [30 题质量对照](results/eval1/scores.json) 判断训练前后的效果。两组输出长度和实际调度不同，这次观测到的吞吐差距也不能直接当作所有 LoRA 部署的固定开销。

## 看一行汇总，再追到原始请求

```python
import json
from pathlib import Path

report = json.loads(Path("runs/bench-local/ticket-lora.json").read_text(encoding="utf-8"))
print(report["meta"])
for run in report["runs"]:
    s = run["summary"]
    print(s["concurrency"], s["ok"], s["planned"], s["rps"],
          s["ttft_ms"]["p50"], s["e2e_ms"]["p95"], s["output_tokens_per_s"])
    for r in run["requests"]:
        if not r["both_correct"]:
            print(r["serial"], r["case"], r["error"], r["answer"])
```

| 字段 | 课堂解释 |
|---|---|
| `meta` | 客户端和 vLLM 版本、模型名、加载参数、起止时间、脚本、题库及评分代码的 SHA-256。另行记录 GPU、驱动、镜像摘要、模型提交、适配器和服务端参数 |
| `warmup` | 预热的原始结果，不计入各档统计。预热只在所有档位前做一次 |
| `ok / planned` | 协议成功数 / 本档计划数。需 HTTP 200、SSE、模型名匹配、非空内容、`finish_reason=stop`、有效的输入输出 token 计数和 `[DONE]` |
| `ttft_ms` | 客户端开始发送到收到首个非空 `delta.content` 的时间。忽略单独的角色帧。这是可见文字首块延迟，受分块和网络影响 |
| `e2e_ms` | 从开始发送到处理完整回复的客户端耗时。含连接等待、服务端排队和生成时间 |
| `all_e2e_ms` | 还包含被拒绝、截断、超时等失败请求。前两项分位数只统计协议成功的请求 |
| `rps` | 协议成功数除以整档实际用时，包括等待最后一个请求结束的时间 |
| `output_tokens_per_s` | 协议成功回复的 `usage.completion_tokens` 总和除以整档用时。各并发请求一起贡献，不能当作单个用户的阅读速度 |
| `json_valid / shape_valid` | 解析为标准 JSON 的数量、通过三字段严格结构校验的数量。均保留失败样本在分母中 |
| `category_correct / human_correct / both_correct` | 类别判断正确、转人工判断正确、两项同时正确的数量。比较比例时都除以 `planned`。回复事实和语气仍需人工复核 |
| `runs[].requests[]` | 每单的序号、留出题编号、相对开始时间、HTTP 状态、错误种类、原始回答、结束原因、用量、延迟和判分。只有服务端返回相关字段时，才会记录缓存命中的 token 数 |

分位数按升序取第 `ceil(p × n)` 个值，从 1 开始。若 24 单都正常，p95 取第 23 项，p99 取第 24 项。样本很少，一次调度抖动就会改变结论。建议同一组参数重复三轮，交替测试基座和微调版，记录空闲显存、缓存策略和温度。压测中不要同时训练。

## 没有通过时怎样排查

1. **服务检查失败**　核对服务是否启动、端口、令牌和模型别名。检查未通过时不会生成一份貌似成功的报告。
2. **预热中止或正式请求有协议错误**　脚本保存原始记录，退出码为 2。查 `warmup` 或本档 `errors`。`finish_length` 表示达到输出上限，`missing_usage` 表示没有得到有效的服务端 token 计数。不要把被截断的半段回答算作成功。调整后另存一份报告。
3. **协议成功、分类错误**　脚本仍保留正常传输的延迟。退出码 0 仅说明传输与用量符合要求，质量要查 `shape_valid` 和 `both_correct`。先核对原文与标签，再比较训练和解码设置。
4. **并发增大但吞吐不再涨**　先看 p95、输出长度、队列、显存和 GPU 利用率。若吞吐变化很小而等待明显变长，较低并发可能更适合对话。要宣布容量上限，还需代表性混合流量、长稳和故障恢复记录。

报告保留模型原文，只应用于已授权的虚构课堂数据。发布前检查内容，避免上传真实工单或个人资料。
