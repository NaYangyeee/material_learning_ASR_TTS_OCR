# 从第一个真实请求到三路模型联调

**手边只有一张 8 GB 显卡，请先走 [已跑通的实机复现路线](../real8g/README.md)。** 本页后半部分保留独立的 vLLM 0.34.0 和 vLLM-Omni 部署练习。下面先说明两套环境的差异，避免把端口、模型名和参数混在一起。

## 8 GB 实测用的服务

| 运行位置 | 入口 | 实际工作 |
|---|---|---|
| GPU 容器 | `127.0.0.1:18765/v1` | vLLM 0.10.2，`base` 为 Qwen2.5-0.5B-Instruct，`ticket-lora` 为同一基座加载四轮训练后的适配器 |
| CPU 媒体服务 | `127.0.0.1:18081/v1` | Whisper tiny 转写，RapidOCR 抄录面单，Windows 中文语音输出 WAV |
| FastAPI 网关 | `real8g/gateway.py` 临时分配本机端口 | 设置 `BACKEND=real`、`LLM_JSON_MODE=guided_json`，运行五类探针和并发 1、4 的混合请求 |

这套服务中，`VLM_MODEL=rapidocr` 只表示复用原有读图接口。实际识别器是传统 OCR。GPU 一次只负责一个阶段，先训练，再释放训练进程占用的资源并启动 vLLM。

从 [训练产物记录](../real8g/results/fit1/) 到 [四组质量评估](../real8g/results/eval1/scores.json)，先确认加载了正确的适配器，再看 [文本压测数据](../real8g/results/bench1/) 和 [网关实测报告](../real8g/results/gw1/report.json)。LoRA 在并发 8 时每秒完成 4.051 个文本请求。加入媒体处理和网关规则的混合流量并发 4 时每秒完成 1.13 单，三秒内通过样例字段检查的只有 9/20。两种负载的计算内容和分母不同，容量要分别验证。

## 另选路线　vLLM 0.34.0 和 vLLM-Omni

本节和下方第 1–4 节均为**额外的部署参考**。先看 [网关入口](../QUICKSTART.md)。如果只验证独立模型接口，可按第 2 节在单卡上分阶段试用。双卡联调看第 3 节。两份配置已做 Compose 语法检查，客户端通过离线协议测试。这里的 GPU 镜像、视觉语言模型、Qwen3-TTS 和多卡吞吐尚未在本机实测。切换环境时请停掉实机版服务，使用独立终端，避免沿用旧的模型地址和 `LLM_JSON_MODE=guided_json`。

| 网关调用 | 宿主机入口 | 单卡逐项练习 | 双卡联调参考 |
| --- | --- | --- | --- |
| `transcribe` | 8001 · `POST /v1/audio/transcriptions` | Whisper small | Whisper large-v3-turbo，卡 1 |
| `read_image` | 8002 · `POST /v1/chat/completions` | Qwen2.5-VL-3B-Instruct-AWQ | Qwen2.5-VL-7B-Instruct，卡 0 |
| `draft` | 默认共用 8002，发纯文本消息 | 同一 VLM | 同一 VLM，可替换为[单独的 LoRA 模型](../training/README.md) |
| `synthesize` | 8003 · `POST /v1/audio/speech` | Qwen3-TTS-12Hz-0.6B-CustomVoice | 1.7B CustomVoice，卡 1 |

ASR 上传的是表单里的 WAV 文件，读图发的是内嵌 Base64 数据的图片，生成草稿只发三段文字，TTS 只接收最终允许朗读的回复。[适配器](../app/providers.py) 中 `_post` 复用连接，限制响应大小，拒绝重定向。本节 0.34.0 路径的 `draft` 使用 vLLM 的 [structured_outputs](https://docs.vllm.ai/en/v0.34.0/features/structured_outputs/) 约束 JSON 结构，应用再次验证字段和风险。合法的 JSON 也可能编错单号。

## 1. 先确定机器和版本

下列命令使用 **Linux Bash**，在 `stack-lab` 根目录执行，先激活装有网关依赖的 Python 3.11+ 虚拟环境。Windows 用户可用已配置 GPU 透传的 WSL2 或 Linux 服务器。不要把 Windows 虚拟环境直接拷到 Linux。请使用有兼容驱动和 NVIDIA Container Toolkit 的独立实验机。镜像、编译缓存和权重会占用大量磁盘，先检查配额。无 GPU 可继续做 [CPU 练习](../demos/cpu.py) 和离线测试。

```bash
nvidia-smi
docker compose version
docker system df
python -m unittest discover -s tests -p test_providers.py -v
# 下一行首次可能下载很大的镜像。检查容器里是否也能看到 GPU。
docker run --rm --gpus all --entrypoint nvidia-smi vllm/vllm-openai:v0.34.0
```

- 语音识别和图文服务使用 [vLLM 镜像](https://docs.vllm.ai/en/v0.34.0/deployment/docker/)。[Whisper 构建文件](whisper/Dockerfile) 单独安装 [转录需要的 audio 依赖](https://docs.vllm.ai/en/v0.34.0/serving/online_serving/speech_to_text/)。先核对 [支持的模型](https://docs.vllm.ai/en/v0.34.0/models/supported_models/)、[量化与显卡兼容表](https://docs.vllm.ai/en/v0.34.0/features/quantization/) 和 [GPU 分配规则](https://docs.docker.com/compose/how-tos/gpu-support/)。
- 中文合成使用独立的 [vLLM-Omni 镜像](https://docs.vllm.ai/projects/vllm-omni/en/v0.34.0/getting_started/installation/gpu/)。`--omni` 启动 [Qwen3-TTS 服务](https://docs.vllm.ai/projects/vllm-omni/en/v0.34.0/user_guide/examples/online_serving/text_to_speech/)，选 [Chinese、vivian、wav](https://docs.vllm.ai/projects/vllm-omni/en/v0.34.0/serving/speech_api/)。只用预置音色。其[默认两阶段配置](https://github.com/vllm-project/vllm-omni/blob/v0.34.0/vllm_omni/deploy/qwen3_tts.yaml) 启用了 `trust_remote_code`，务必检查镜像和模型来源。
- [fetch.py](fetch.py) 只取允许清单里的文件，权重与 tokenizer 按完整提交号下载到 Docker 命名卷。模型目录以只读方式挂载，推理时 `HF_HUB_OFFLINE=1`。镜像和权重需从 Docker Hub、Hugging Face 获取。受限网络可在审核环境预构建、下载并迁入内部仓库。下载失败要修复或重试，避免用不完整目录上线。

## 2. 单卡 8 GB，一次只跑一项

显存还要容纳视觉编码器、上下文缓存、CUDA 工作区和显示桌面。AWQ 压缩了部分模型权重，无法保证每款 8 GB 卡都能启动。下面先把上下文缩到 3072、视觉输入限制到约 40 万像素、同时处理的序列设为 1，仅验证短样本。`--enforce-eager` 便于减小图捕获开销，需另测它对吞吐的影响。

```bash
# 在同一个 Bash 会话中定义简写。建议先开干净的终端，避免旧模型名覆盖 env 文件。
small_models() {
  docker compose -f deploy/compose.vllm.yaml --env-file deploy/small.env "$@"
}
small_models --profile setup config --quiet
```

选一段执行。`--wait` 等待容器健康，若失败，先看 `small_models ps -a` 和 `small_models logs --tail 80 asr`，把服务名换成出错的那一项。**每段结束后确认 stop 成功，显存已回落再继续。不要直接执行没有服务名的 up。**

```bash
# A · 听语音。预期识别到“物流”，人工再对照整句话。
small_models run --rm fetch asr
small_models up -d --build --wait --wait-timeout 1200 asr
python -m deploy.probe asr --small
small_models stop asr
```

```bash
# B · 同一模型先看图，再分类。重点核对前导零。
small_models run --rm fetch vlm
small_models up -d --wait --wait-timeout 1200 vlm
python -m deploy.probe vlm --small
small_models stop vlm
```

```bash
# C · 只听合成，不必等待其他模型。文件名必须未被占用。
small_models run --rm fetch tts
small_models up -d --wait --wait-timeout 1200 tts
python -m deploy.probe tts --small --out voice-small.wav
small_models stop tts
```

[探针](probe.py) 只向本机发包，使用 [录音](../demos/sample.wav) 和 [模拟运单](../demos/waybill.png)。读图要逐字核对 `DEMO-001`、`SHOP-016`、上海仓，还要看是否把订单与运单放反。TTS 文件通过 WAV 检查后再试听“请在订单详情里查看物流轨迹”，留意漏字、吞字和尾音。假如小模型仍然显存不足，先做单项 CPU 实验，移到兼容的更大 GPU 上验收相同接口。切换到双卡方案前执行 `small_models down`，保留模型卷。

## 3. 双卡联调，先验证模型再启动网关

假设有两张空闲的大显存 NVIDIA 卡，例如各 48 GB 的测试服务器。这是便于演示的起点，具体容量取决于模型、量化、输入长度和负载。在 [real.env.example](real.env.example) 中，卡 0 单独运行 VLM。卡 1 放 TTS 和 ASR，TTS 的两个阶段按上游默认各预留约 0.3，ASR 起点为 0.25。**这些比率不构成资源隔离。** 先后启动，避免另一个引擎初始化时改变显存测量。压测若相互拖慢，先使用独立 GPU 或主机，避免重复扩大并发。

```bash
full_models() {
  docker compose -f deploy/compose.vllm.yaml --env-file deploy/real.env.example "$@"
}
full_models --profile setup config --quiet
full_models run --rm fetch all
full_models build asr

full_models up -d --wait --wait-timeout 1200 vlm
python -m deploy.probe vlm
full_models up -d --wait --wait-timeout 1200 tts
python -m deploy.probe tts --out voice-full.wav
full_models up -d --wait --wait-timeout 1200 asr
python -m deploy.probe asr
full_models ps
nvidia-smi
```

每步均成功再继续。上面的 `--env-file` 只为 Compose 提供变量，宿主机上的 Python 进程还需要单独设置。以下命令使用同一 Bash 终端，先退出占用 8000 的 mock 网关。模型端口绑定本机且无鉴权，仅适用于单用户隔离实验机。共享主机或跨机部署要为上游单独加身份校验、TLS 与网络访问控制。容器中的 `127.0.0.1` 指向该容器自身。

```bash
# 先审阅随包配置，仅在信任该文件时用 Bash 加载。
set -a
source deploy/real.env.example
set +a
export API_KEY="$(python -c 'import secrets; print(secrets.token_hex(32))')"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 &
gateway_pid=$!
# 等看到 Application startup complete 后执行下面各项。
curl -fsS http://127.0.0.1:8000/health/ready
python scripts/client.py text
python scripts/client.py refund
python scripts/client.py media
python scripts/client.py speak --out ticket-real.wav
```

`text` 只调用文本模型，`refund` 应触发人工规则，`media` 检查并行识别，`speak` 再加合成。模型草稿可在 `deploy.probe vlm` 中查看，网关对普通物流问题只返回经过审核的固定话术。网关 `/health/ready` 只表示自身初始化成功，不能代替三项模型探针。`speak=true` 遇到合成失败，当前网关整单报错。要改成文字降级时应增加显式状态与测试，不能静默播放模拟音。接入独立的 SFT 模型时，启动网关前设置 `LLM_BASE_URL` 和 `LLM_MODEL`，按需设独立 `LLM_API_KEY`，保留 `VLM_MODEL` 负责识图。

## 4. 刻意找出瓶颈，再决定扩哪一层

```bash
# 只压自己的隔离测试实例。小样本仅用于排查问题。
python scripts/load.py --case text  -n 20 -c 1 --timeout 75
python scripts/load.py --case media -n 20 -c 2 --timeout 75
python scripts/load.py --case speak -n 20 -c 2 --timeout 75
curl -fsS http://127.0.0.1:8002/metrics | head -n 25
```

把三组的成功吞吐、成功率、P95、429、502、504 和显存峰值列成表。`media` 每单通常调用 VLM 两次，共用队列包括读图和草稿。若读图拖垮纯文本，先把语言模型独立出来。若 `speak` 才变慢，单测 TTS 的音频时长与合成耗时，再考虑单独扩容。20 次重复请求仅用来定位问题。正式验收要混合多种长度、口音、分辨率和业务类型，测冷启动、热缓存、不同到达率及长时间运行。

| 症状 | 先查什么 |
| --- | --- |
| 模型容器起不来 | 看 `full_models logs --tail 80 vlm` 或对应服务。检查 CUDA、权重完整性、设备号、量化支持和剩余显存。 |
| 网关 502 | 单独运行三个探针。排查模型别名、上下文超限、输出被截断、JSON 异常或 WAV 超过 30 秒。 |
| 网关 504 或 429 | 查看排队与执行耗时。实验网关同时最多 2 单，60 秒总预算。检查是否正在预热，避免连续重试放大拥堵。 |
| 返回 200 但关键字段错 | 人工核对原文、版面和文字顺序。小字经过缩图可能消失，试单独裁出目标区域或传统 OCR 后交叉校验。 |

[观测指标](https://docs.vllm.ai/en/v0.34.0/usage/metrics/) 随版本和引擎变化，以实际 `/metrics` 暴露结果为准。发布时应把镜像固定到审核后的 digest，上传本地构建的 ASR 镜像到内部仓库再锁定摘要，保存依赖清单、源码版本、设备与驱动、模型提交号、渲染后的配置和压测样本摘要。示例标签和可选 audio 依赖尚未锁到每个二进制文件，无法保证两次重新构建逐字节相同。先用相同输入比较质量和性能，版本回退时整组切换。

```bash
# 只清理本次会话启动的实例，保留下载的模型卷。
kill -TERM "$gateway_pid"
unset API_KEY
full_models down
```
