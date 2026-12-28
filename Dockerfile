# Multi-flavor Dockerfile:
#   CPU (default, mock + API): docker build -t wake-sleep-agent:cpu .
#   GPU (CUDA + PEFT/QLoRA):   docker build --build-arg FLAVOR=gpu -t wake-sleep-agent:gpu .

ARG FLAVOR=cpu
ARG BASE_CPU_IMAGE=python:3.11-slim
ARG BASE_GPU_IMAGE=nvidia/cuda:12.4.1-runtime-ubuntu22.04

FROM ${BASE_CPU_IMAGE} AS base-cpu
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    WS_HOME=/var/lib/wake-sleep \
    WS_MODELS=/var/lib/wake-sleep/models

FROM ${BASE_GPU_IMAGE} AS base-gpu
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    WS_HOME=/var/lib/wake-sleep \
    WS_MODELS=/var/lib/wake-sleep/models
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 python3-pip git && \
    ln -sf /usr/bin/python3.11 /usr/bin/python && \
    rm -rf /var/lib/apt/lists/*

FROM base-${FLAVOR} AS final
ARG FLAVOR

WORKDIR /app
RUN groupadd --system app && useradd --system --gid app --create-home app && \
    mkdir -p /var/lib/wake-sleep /app/data /app/outputs && \
    chown app:app /var/lib/wake-sleep /app/data /app/outputs

COPY pyproject.toml constraints.txt README.md ./
COPY configs/ configs/
COPY src/ src/
COPY scripts/ scripts/
COPY evals/regression_v1.jsonl evals/regression_v1.jsonl
COPY third_party/MemoryAgentBench/utils/*.py third_party/MemoryAgentBench/utils/

RUN if [ "$FLAVOR" = "gpu" ]; then \
      python -m pip install --no-cache-dir -e ".[service,train,benchmark-data]" -c constraints.txt; \
    else \
      python -m pip install --no-cache-dir -e ".[service]" -c constraints.txt; \
    fi

USER app
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=3)"

CMD ["python", "-m", "uvicorn", "src.api.server:app", "--host", "0.0.0.0", "--port", "8080"]
