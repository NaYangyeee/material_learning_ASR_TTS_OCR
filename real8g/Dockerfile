FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64
ARG DEB_MIRROR=https://deb.debian.org
ARG INDEX=https://pypi.org/simple
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 UV_HTTP_TIMEOUT=300 UV_HTTP_RETRIES=5 UV_CONCURRENT_DOWNLOADS=6 \
    UV_LINK_MODE=copy UV_NO_PROGRESS=1 PYTHONUNBUFFERED=1 HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1 \
    NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility
RUN sed -i "s@http://deb.debian.org@$DEB_MIRROR@g" /etc/apt/sources.list.d/debian.sources && \
    apt-get -o Acquire::Retries=3 update && \
    apt-get install -y --no-install-recommends g++ libnuma1 libgomp1 && \
    python -m pip install --no-cache-dir --index-url "$INDEX" --retries 5 uv==0.9.8
COPY stack.in /opt/stack.in
RUN --mount=type=cache,target=/root/.cache/uv,id=course-q05-v1 \
    uv pip install --system --only-binary :all: --index-url "$INDEX" -r /opt/stack.in && \
    python -m pip check
WORKDIR /course
CMD ["python","-c","import torch,vllm,peft; print(torch.__version__, torch.cuda.is_available(), vllm.__version__, peft.__version__)"]
