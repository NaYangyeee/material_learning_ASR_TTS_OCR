FROM vllm/vllm-openai:v0.34.0
# 官方转录接口要求 audio 可选依赖。构建期就验证导入，以免首次请求才失败。
RUN uv pip install --system --only-binary=:all: "vllm[audio]==0.34.0" \
    && python3 -c "import av, scipy, soundfile, soxr"
