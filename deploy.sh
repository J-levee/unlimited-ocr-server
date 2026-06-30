#!/usr/bin/env python3
"""
deploy.sh - 一键部署脚本

在干净的 Linux 服务器上运行：
    bash deploy.sh

会做：
  1. 检查 Python/CUDA 环境
  2. 创建 venv
  3. 安装依赖
  4. 下载模型
  5. 启动服务（前台）
"""
set -e

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

log_info() { echo -e "${GREEN}[INFO]${NC} $1"; }
log_warn() { echo -e "${YELLOW}[WARN]${NC} $1"; }
log_err() { echo -e "${RED}[ERROR]${NC} $1"; }

# 1. 环境检查
log_info "检查环境..."

if ! command -v python3 &> /dev/null; then
    log_err "Python3 未安装，请先安装 Python 3.10+"
    exit 1
fi

PYTHON_VERSION=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
log_info "Python 版本: $PYTHON_VERSION"

if ! command -v nvidia-smi &> /dev/null; then
    log_warn "未检测到 nvidia-smi，CPU 推理会非常慢"
fi

# 2. 创建虚拟环境
if [ ! -d "venv" ]; then
    log_info "创建虚拟环境..."
    python3 -m venv venv
fi

source venv/bin/activate

# 3. 升级 pip
log_info "升级 pip..."
pip install --upgrade pip wheel setuptools -q

# 4. 安装 PyTorch（CUDA 12.1）
log_info "安装 PyTorch..."
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121 -q

# 5. 安装依赖（先尝试 flash-attn，失败则 fallback）
log_info "安装依赖..."
if ! pip install -r requirements.txt 2>&1 | tee /tmp/pip-install.log; then
    log_warn "flash-attn 安装失败，使用 requirements-no-flash.txt"
    pip install -r requirements-no-flash.txt
fi

# 6. 下载模型
if [ ! -d "models/unlimited-ocr" ] || [ -z "$(ls -A models/unlimited-ocr 2>/dev/null)" ]; then
    log_info "下载模型（首次约 6.3GB，10-30 分钟）..."
    python download_model.py --mirror  # 国内用镜像
else
    log_info "模型已存在，跳过下载"
fi

# 7. 启动服务
log_info "启动服务..."
log_info "  URL: http://localhost:8000"
log_info "  健康检查: http://localhost:8000/health"
log_info "  按 Ctrl+C 停止"

# 启用离线模式（模型已下载好）
export TRANSFORMERS_OFFLINE=1

python server/unlimited_ocr_server.py
