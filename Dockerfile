FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64 AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /srv
COPY requirements.lock .
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements.lock && python -m pip check
COPY app/ ./app/
USER 10001:10001

FROM base AS test
COPY tests/ ./tests/
RUN python -m unittest discover -s tests -v

FROM base AS gateway
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-access-log", "--no-proxy-headers", "--timeout-graceful-shutdown", "35"]
