# 从一张工单到生产服务

> **8 GB 真实训练与压测请先看 [单卡实验](real8g/README.md)。** 下文保留基础接口及其他方案的独立练习。实机数据仅来自单卡实验，不使用默认模拟后端。

解压后从本目录运行命令。双击同目录的 **多模态Agent实战课.html** 阅读 12 课离线教程，点击第 12 课看 4 周带教计划。本工程用同一张模拟面单和中文录音，串起感知、决策、后训练、推理服务和交付验收。案例和训练数据均为虚构。

第一次解压后，可用 `python check_install.py` 校验包内文件是否与 `SHA256SUMS` 一致。此命令只使用 Python 标准库。它帮助识别缺失或已改动的文件，无法证明发布者身份。修改练习代码后出现差异是正常的。

## 1　只花五分钟，先看一条请求

如果电脑装有 Python 3.12 和 Docker Desktop / Docker Engine + Compose，先启动模拟服务。首次构建要联网，运行不需要 GPU。Windows 上 `python` 如果指向应用商店，改用已安装的 `py -3.12`。没有 Docker 可以改走第 2 节。

```bash
docker compose up -d --build --wait
python scripts/client.py media --key ticket-001
python scripts/client.py media --key ticket-001
python scripts/client.py refund --key ticket-001
python scripts/client.py refund --key ticket-002
python scripts/client.py conflict
python scripts/client.py speak --out beep.wav
```

预期前两次同编号。第三次故意同键换内容，返回 HTTP 409 并以非零退出码结束，逐行继续。第四次建议转人工。第五次文本和图中单号不同，触发冲突保护。最后一次只保存短提示音，不覆盖已有文件。用 [本机接口文档](http://127.0.0.1:8000/docs) 也能发送消息，填 `Idempotency-Key` 和正文即可。

- **mock 是默认方式。** 有效语音统一返回“请帮我查一下物流。”，有效图片统一返回“运单号：DEMO-001”。分类用规则，音频返回 0.2 秒提示音。换任意图片都会得到同样的识别内容。
- **CPU 实验在第 3 节。** 可单独跑真实语音识别、OCR 和中文系统语音。网关不会自动调用它们。
- **real 是真实推理方式。** 按 [模型部署手册](deploy/VLLM.md) 配置三项本地模型服务和宿主机网关。普通物流只回审核过的模板。`needs_human` 只是标记。网关不会创建真实工单、查询客户数据或执行退款。
- 容器默认仅映射 `127.0.0.1:8000`。若端口被占用，在 PowerShell 设置 `$env:GATEWAY_PORT="18000"` 再运行 Compose，客户端和压测命令都加 `--port 18000`。不要在企业共享网络直接开放示例。
- 结束时从本目录执行 `docker compose down`。在宿主机跑 Uvicorn 则在那个终端按 Ctrl+C。

## 2　创建网关开发环境

即便网关跑在 Docker，压测端仍需 `httpx`，建议使用下面的开发环境。网关需要 Python 3.11+，这里固定 3.12，训练另建环境。避免多个项目互相覆盖 PyTorch、推理库和 HTTP 依赖。

**Windows PowerShell** 无需修改脚本策略，直接运行虚拟环境里的解释器。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
# 只在还没有启动网关时执行下一行
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

**Linux / WSL2** 使用独立的 Linux 环境。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
python -m pip check
python -m unittest discover -s tests -v
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

另开一个终端进入同目录。下文的 `python` 代表相应环境的解释器。Windows 运行压测时可替换为 `.\.venv\Scripts\python.exe`。网关环境配置、状态码、上传限制和幂等说明见 [app/NOTES.md](app/NOTES.md)。若本机已设 `API_KEY`，客户端和网关要使用同一值。不要把密钥提交到代码库。

## 3　分清哪些实验真的在跑模型

### 3.1　用耳朵和眼睛建立标准答案

播放 [sample.wav](demos/sample.wav)，原句为“请帮我查一下物流。”。[waybill.png](demos/waybill.png) 的运单号是 `DEMO-001`，订单号是 `SHOP-016`，发货仓是上海仓。不要据此推断当前位置。运行 `python demos/cpu.py inspect` 检查录音格式。

### 3.2　ASR 用 CPU 容器，建议直接走此路径

从根目录执行以下 PowerShell 命令。`fetch_tiny.py` 从 [Systran 的 tiny 模型目录](https://huggingface.co/Systran/faster-whisper-tiny/tree/d90ca5fe260221311c53c58e660288d3deb8d356) 取 4 个文件，约 78 MB。校验小文件的 Git blob ID 和权重的 SHA-256。网络中断时可重试，已有文件摘要不符时用新目录并同步修改挂载位置。

```powershell
python demos/fetch_tiny.py
docker build -f demos/Dockerfile.asr -t course-asr .
docker run --rm --network none --mount "type=bind,source=${PWD}/models/tiny,target=/model,readonly" course-asr
```

Bash 可使用相同命令。把新录音放在工程目录并取名 `my.wav`，需要时给容器增加一个只读挂载。只使用获准的测试音频。

```powershell
docker run --rm --network none --mount "type=bind,source=${PWD}/models/tiny,target=/model,readonly" --mount "type=bind,source=${PWD}/my.wav,target=/input.wav,readonly" course-asr --wav /input.wav
```

在本次验证的 Windows 环境，应用控制策略拦截了宿主机上 PyAV 的 DLL。上面的 Linux CPU 容器已完成实际转写，未修改系统策略。

### 3.3　OCR 在本机跑，先用随包的模拟面单

```powershell
py -3.12 -m venv .venv-cpu
.\.venv-cpu\Scripts\python.exe -m pip install -r demos/windows-py312.lock
.\.venv-cpu\Scripts\python.exe demos/cpu.py ocr
```

Windows 版本清单来自本机实验。RapidOCR 本机输出 7 个文字框，详见 [验证记录](VERIFICATION.md)。其他平台可单独建环境，安装 `demos/requirements.txt`，再运行 `python demos/cpu.py ocr`。如 OpenCV 缺少本机图形库，请使用满足其依赖的桌面或 Linux 环境。已下载 tiny 权重且 PyAV 可加载时，`python demos/cpu.py asr` 也可独立转写。

### 3.4　TTS 用本地中文系统语音

在安装中文普通话桌面语音、允许执行本地脚本的 Windows PowerShell 5.1 环境运行下列命令。若系统禁止脚本，用离线课第 4 课的交互朗读或逐行示例，不需要更改系统策略。练习仅写文件，不自动播放。

```powershell
.\demos\voice.ps1 -Text "您的运单尾号是，零，零，一。" -OutFile reply-local.wav
```

### 3.5　Agent 与持久化实验

```bash
python demos/tool_agent.py
python reliability/demo.py
```

第一条用虚构数据训练自己识别模型建议和工具权限。第二条使用四个独立进程及两个临时 SQLite 数据库，验证重复提交、事件重发和消费去重。详见 [可靠性实验](reliability/README.md)。它们独立运行，接入真实业务之前要补租户鉴权、持久库、审计与恢复流程。

## 4　从手写答案走向 LoRA 和模型服务

```bash
python training/lab.py check
python training/lab.py demo
python training/checks.py
```

这三条只需标准库。训练数据检查通过不代表模型变好了。按 [后训练实验](training/README.md) 在独立环境运行基线、检查计分位置、训练、导出和四组对照。实验学习的是文本分类与草稿，不能用该适配器替换视觉、识别或合成模型。

按 [vLLM 与 vLLM-Omni 部署](deploy/VLLM.md) 在 GPU 机器上进行真实验证。8 GB 单卡先试分项探针，双卡方案是联调参考。以下两条只检查配置，不下载模型。

```bash
docker compose -f deploy/compose.vllm.yaml --env-file deploy/small.env --profile setup config --quiet
docker compose -f deploy/compose.vllm.yaml --env-file deploy/real.env.example --profile setup config --quiet
```

## 5　练习压测和自动验收

先启动本机网关。Windows PowerShell 在工程根目录执行下列命令。Linux 在网关环境里将开头的解释器路径替换为 `python`。

```powershell
.\.venv\Scripts\python.exe scripts/load.py --case media -n 120 -c 4
.\.venv\Scripts\python.exe scripts/load.py --case media -n 120 -c 24
.\.venv\Scripts\python.exe scripts/load.py --case mixed -n 50 -c 3 --warmup 10 --rate 20 --slo-ms 3000 --min-pass-pct 99
```

- `-c` 是客户端在途上限。省略 `--rate` 时保持固定并发，给正数时按目标每秒请求数发起，客户端满额时记 `client_dropped`。预热另算，已发出请求的延迟从发出开始计。`scheduler_p95_lag_ms` 是发压时钟滞后。
- `mixed` 每 10 次固定 3 条文本、3 条图文语音、2 条附语音输出、1 条退款、1 条单号冲突。每次使用新幂等键。样图和录音重复，正式验收请换成经授权、脱敏、有代表性的不同样本，并同步更新预期。
- `counts`、`ok_latency_ms` 和 `successful_rps` 反映响应与基本结构。`matched_in_time_pct` 以所有计划请求为分母，要求分类和人工标记正确，媒体请求还要命中“物流”和“DEMO-001”，需要朗读时检查 WAV 头。另需在 `--slo-ms` 内完成。低于 `--min-pass-pct` 时退出码为 2。这个指标无法评价听感、完整事实和工具权限。
- 限制网关并发的环境变量是 `MAX_INFLIGHT`。只在自己的隔离 mock 环境尝试调到 1，重建服务后再发 8 并发。比较客户端和 `/metrics` 看到的 429 数量。先确认没有真实客户流量。

## 6　发布前最后看一遍

[VERIFICATION.md](VERIFICATION.md) 记录了真实测试与尚未验证的部分。当前代码是带边界条件的教学基线，未经生产准入。不要公开暴露模型端口，切勿将实际客户录音、密钥、截图或完整转写写入普通日志。完整上线还需验证独立身份、权限、数据保留、多副本协调、真实模型和负载、长时间稳定性、成本以及回滚。
