# 单卡电脑上，把听、读、说放到 CPU

把 GPU 留给独立的 vLLM 文本模型。这里的三个服务**对每次新调用都执行实际推理**。录音交给 Linux 容器里的 Whisper，图片交给 Windows 的 RapidOCR，最后一句由 Windows 自带的普通话桌面音色朗读。没有模型或设备时请求会失败，服务不会改用预录材料。

```text
宿主机 FastAPI 网关
  ├─ 文本决策  →  127.0.0.1:18765  →  vLLM 0.10.2，GPU 上的基座或 LoRA
  └─ 媒体接口  →  127.0.0.1:18081  →  Windows，单个 Uvicorn 进程
                      ├─ ASR  →  127.0.0.1:18082  →  Linux Docker 中的 Whisper tiny INT8
                      ├─ OCR  →  RapidOCR 中的 PP-OCRv4 检测与识别模型
                      └─ TTS  →  Windows System.Speech 中文桌面音色
```

`VLM_BASE_URL` 是网关预留的读图地址。此处装入传统 OCR，只从嵌入图片中提取文本，无法回答“图里的人在做什么”等视觉推理问题。真正的视觉语言模型参见 [GPU 部署指南](../deploy/VLLM.md)。

**范围**　命令均在项目根目录、Windows PowerShell 下运行。需要 Windows x64、CPython 3.12、可用的 Docker Desktop Linux 引擎，以及 Windows PowerShell 5.1 的中文普通话桌面音色。服务只供本机练习，模型端点没有网络鉴权，绝不能直接暴露到公网。启动时请确认 18081、18082 未被占用。

## 1　检查环境并准备文件

```powershell
docker version
py -3.12 -V
powershell.exe -NoProfile -Command 'Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; $s.GetInstalledVoices() | ForEach-Object { $_.VoiceInfo | Select-Object Name,Culture }; $s.Dispose()'
```

确认上一步有 `zh-CN` 桌面音色，本机实际使用 Microsoft Huihui Desktop。只有浏览器在线语音不能代替本地桌面音色。若 Windows 将 `python` 指向 Microsoft Store，以下 `py -3.12` 也可以替换为 `& "实际的 python.exe 路径"`。

```powershell
py -3.12 -m venv .venv-media
$py = (Resolve-Path .\.venv-media\Scripts\python.exe).Path
& $py -m pip install --only-binary=:all: -r cpu_media/requirements.txt
& $py -m pip check
& $py demos/fetch_tiny.py
docker build -f demos/Dockerfile.asr -t mm-tutor-asr:local .
```

首次安装需要联网。已下载的 tiny 权重会再次校验。`requirements.txt` 复用项目根目录的网关版本清单。实测复用了两个已有 Python 环境中的包，给出的单环境安装清单按实测导入版本整理。CPU 服务无需安装 PyTorch 或下载 GPU 镜像。

## 2　启动 Linux ASR 容器

```powershell
$tiny = (Resolve-Path "models/tiny").Path
$script = (Resolve-Path "cpu_media/asr_cpu.py").Path
docker run -d --rm --name course-8g-asr --read-only --cap-drop ALL --security-opt no-new-privileges --cpus 1 --memory 1g -e HF_HUB_OFFLINE=1 -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 --tmpfs /tmp:rw,noexec,nosuid,size=32m -p 127.0.0.1:18082:8082 --mount "type=bind,source=$tiny,target=/model,readonly" --mount "type=bind,source=$script,target=/demo/asr_cpu.py,readonly" --entrypoint python mm-tutor-asr:local /demo/asr_cpu.py
Start-Sleep -Seconds 5
curl.exe --noproxy "*" -fsS http://127.0.0.1:18082/health
```

等待看到 `{"engine":"whisper-tiny"}`。首次读盘可能更慢，可以再次查看健康端点。容器未启动时查看 `docker ps`，未退出前用 `docker logs --tail 30 course-8g-asr` 诊断。自动删除的容器若已退出，改成前台运行同一命令观察启动日志。

容器内的 [asr_cpu.py](asr_cpu.py) 只收短 PCM16 WAV。模型常驻内存，限制为 1 个 CPU 线程。原始 PCM 检查和逐段转写均在请求路径上。`/wav` 是桥接内部协议，客户端应使用下一步的 `/v1/audio/transcriptions`。

## 3　启动本机媒体服务并逐项验收

保持上述 PowerShell 窗口，运行以下命令。

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:PYTHONUTF8 = "1"
& $py -m uvicorn server:app --app-dir cpu_media --host 127.0.0.1 --port 18081 --workers 1 --limit-concurrency 32 --no-access-log --no-proxy-headers
```

新开一个终端回到项目根目录。`/health` 表示启动时已加载 OCR、验证 ASR 连接并完成一次系统朗读。模型进程可能在稍后失效，仍需主动跑真实探针。

```powershell
$py = (Resolve-Path .\.venv-media\Scripts\python.exe).Path
$env:PYTHONUTF8 = "1"
curl.exe --noproxy "*" -fsS http://127.0.0.1:18081/health
& $py -m cpu_media.probe --out reply-cpu.wav
curl.exe --noproxy "*" -fsS http://127.0.0.1:18081/stats
```

`--out` 只创建新文件，不会播放或覆盖。复跑时换文件名，也可不加此参数。检查原图与文字是否对应，再试听“请在订单详情里查看物流轨迹，以承运方的最新记录为准。”。

### 本机第一轮探针

| 路径 | 观测值 | 手工校验重点 |
|---|---|---|
| ASR | 1.014 秒，返回“請幫我查一下物流” | 与简体原句有两处字形和一处标点差别 |
| OCR | 2.172 秒，7 个文字框 | 依次为模拟运单、运单号、DEMO-001、订单号、SHOP-016、发货仓、上海仓 |
| TTS | 2.014 秒，音频 6.722 秒，22050 Hz、16 bit、单声道、296482 字节 | WAV 解码通过，人工另评数字与听感 |

三项是 [probe.py](probe.py) 通过项目的真实 HTTP 适配器逐个发送测试样本的**单次**测量。没有启动计时，TTS 包含每次创建系统合成器的成本。三路合计不能当作网关延迟，网关可以并行发起听和读。这个探针也不包含 LLM 的计算。`/stats` 中各项为从进程启动起累计的秒数和请求数，`compute_seconds` 包含线程执行期间的本地 HTTP 或子进程耗时，`wait_seconds` 是等待该线程的耗时。检查一批实验时要先后取两次快照，再做差值。

## 4　接入本机 vLLM，完成一轮真实压测

先按 [8 GB 单卡复现指南](../real8g/README.md) 启动实测版本 **vLLM 0.10.2**。保留第 3 节的媒体服务窗口，在运行探针的终端验证文本服务。检查模型列表里有 `ticket-lora`，并核对版本。

```powershell
curl.exe --noproxy "*" -fsS http://127.0.0.1:18765/version
curl.exe --noproxy "*" -fsS http://127.0.0.1:18765/v1/models
& $py real8g/gateway.py --out runs/gw --requests 20
```

已激活媒体环境时也可直接执行 `python real8g/gateway.py --out runs/gw --requests 20`。首次运行需要全新或空的结果目录，复跑请改成 `runs/gw-02` 等新名称。

[一键联调脚本](../real8g/gateway.py) 会启动临时网关，自动生成入口密钥，检查真实模型，再依次试发纯文本、语音图片、带朗读、退款和单号冲突五种工单。随后分别用并发 1 和 4 测混合请求，每档 20 单。退款和冲突可能由程序提前交给人工，不能把 45 次网关请求都算作 LLM 推理。查看 `runs/gw/report.json` 的探针、各档成功率、p95、3 秒内字段匹配率和媒体统计，试听 `runs/gw/reply.wav`。脚本完成后只关闭临时网关，媒体和 vLLM 由启动它们的终端分别关闭。

脚本默认使用 `LLM_BASE_URL=http://127.0.0.1:18765/v1`、`LLM_MODEL=ticket-lora` 及 `LLM_JSON_MODE=guided_json`。其中最后一项决定网关发给 0.10.2 的结构化输出字段。它只适用于当前本机隔离实验，脚本不会向模型服务发送访问令牌。如要对比同一服务内的基座，先确认 `/v1/models` 还列出 `base`，再加 `--model base` 并换一个空输出目录。

### 扩展练习　常驻网关或其他版本的 vLLM

只做上面的一键联调可跳过本节。若希望手工发请求，在准备启动网关的终端中读取 [真实环境变量示例](real.env.example)。脚本只将列出的键值设到本终端，不执行文件里的任意命令。

```powershell
$py = (Resolve-Path .\.venv-media\Scripts\python.exe).Path
Get-Content -Encoding UTF8 cpu_media/real.env.example | ForEach-Object {
    if ($_ -match '^([A-Z_]+)=(.+)$') {
        [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2], 'Process')
    }
}
$env:API_KEY = (& $py -c "import secrets;print(secrets.token_hex(32))")
$env:MAX_INFLIGHT = "4"
$env:REQUEST_TIMEOUT_S = "60"
```

此环境文件已经包含上面三项实测参数。如果另行按 [LoRA 教程](../training/README.md) 第 4 关启动 vLLM 0.34.0 示例，请把地址改为 `http://127.0.0.1:8019/v1`，模型名仍为 `ticket-lora`，并把 `LLM_JSON_MODE` 改为 `structured_outputs`。不要混用两个版本的参数。如果文本服务要求鉴权，另外设置 `LLM_API_KEY`。漏配文本服务地址时，网关会把纯文本发给 OCR，无法得到有效草稿。

```powershell
if (-not $env:LLM_BASE_URL -or -not $env:LLM_MODEL) { throw "请先设置已验证的文本模型地址与名称" }
& $py -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log
```

另一个客户端终端需要通过受控方式使用相同的 `API_KEY`。使用 [项目客户端](../scripts/client.py) 和 [压测脚本](../scripts/load.py) 分别运行 `media`、`speak`、`mixed` 场景。仅有输入、输出的用户编号不应进日志。模型地址仅限可信环境中的实际服务。若另一份启动脚本已经加载环境并启动网关，不要重复占用同一个端口。

## 5　排查与退出

- **宿主机的 PyAV 被应用控制阻止。** 实验没有关闭 Windows 的应用控制，而是在已有的 Linux 镜像中运行 [faster-whisper](https://github.com/SYSTRAN/faster-whisper)。模型目录只读，Whisper 使用离线文件。
- **尝试补装另一套离线合成器时，文件未通过校验。** 下载在中途被截断，pip 拒绝安装不匹配的轮子。保留完整性检查，改用 [Windows System.Speech](https://learn.microsoft.com/zh-cn/dotnet/api/system.speech.synthesis.speechsynthesizer) 的普通话桌面语音。实际验收与启动代码不依赖这套未安装的合成器。
- **TTS 变慢。** [windows_speech.py](windows_speech.py) 每次新建本地进程，将文本通过标准输入传递，只取内存中的 WAV。它适合复现，进程启动有额外成本。后续可改成常驻的受控语音进程，并重新测量首音和整句时间。
- **图片太小或单号不清。** [RapidOCR 1.4.4](https://pypi.org/project/rapidocr-onnxruntime/1.4.4/) 对返回框分数低于 0.8 的字串标记“[不清]”。检测器完全遗漏的字不会自动变成该标记，仍需保留字段检查。代码按返回顺序拼接框，复杂表格应加版面还原。
- **出现 429 或 502。** 媒体服务每路 1 个专用工作线程，每路最多容纳 12 个尚未完成的任务。超限时媒体接口会拒绝请求。网关把上游非成功响应统一映射为 502，应同时看两边的指标，区分入口拒绝、上游拒绝和协议错误。`asyncio.shield` 保留已入队任务到结束，断线后后台工作仍可能执行。

练习结束，先停止客户端流量，再在网关与 CPU 服务窗口各按 Ctrl+C，最后执行 `docker stop course-8g-asr`。容器有 `--rm`，停止后会自动清理，目录里的模型文件仍可复用。
