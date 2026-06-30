# Dockerfile for unlimited-ocr-server
# 多阶段构建：第一阶段安装 flash-attn 等编译依赖，第二阶段瘦身

FROM nvidia/cuda:12.1.1-cudnn8-devel-ubuntu22.04 AS builder

# 避免交互式提示
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1

# 安装 Python 和编译工具
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 python3-pip python3-venv \
    git wget curl \
    && rm -rf /var/lib/apt/lists/*

# 创建虚拟环境
RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# 升级 pip
RUN pip install --upgrade pip wheel setuptools

# 先装 PyTorch（利用 Docker 缓存层）
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 复制 requirements 单独装（缓存优化）
WORKDIR /app
COPY requirements.txt requirements-no-flash.txt ./
RUN pip install -r requirements.txt || pip install -r requirements-no-flash.txt

# 复制代码
COPY server/ ./server/
COPY client_example.py download_model.py ./
COPY .gitignore README.md LICENSE ./


# ============== 运行阶段 ==============
FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV TRANSFORMERS_OFFLINE=1
ENV UNLIMITED_OCR_MODEL_DIR=/app/models/unlimited-ocr

# 只装运行时需要的系统包
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# 从 builder 复制 venv
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

WORKDIR /app

# 复制应用代码
COPY --from=builder /app/server ./server
COPY --from=builder /app/client_example.py /app/download_model.py ./
COPY --from=builder /app/.gitignore /app/README.md /app/LICENSE ./

# 暴露端口
EXPOSE 8000

# 健康检查
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# 启动命令
CMD ["python", "server/unlimited_ocr_server.py", "--host", "0.0.0.0", "--port", "8000"]
