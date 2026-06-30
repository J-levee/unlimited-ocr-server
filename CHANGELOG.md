# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-06-30

### Added
- FastAPI 服务端 `server/unlimited_ocr_server.py`
- OpenAI 兼容 `/v1/chat/completions` 端点
- 批量 OCR `/v1/ocr/multi` 端点
- 健康检查 `/health` 端点
- 模型列表 `/v1/models` 端点（OpenAI 兼容）
- 客户端调用示例 `client_example.py`
- OpenAI Python SDK 调用示例
- 生产级批量 OCR 处理器（asyncio + 断点续传）
- curl 调用示例
- 模型下载脚本 `download_model.py`（支持国内镜像）
- Docker + docker-compose 部署支持
- Nginx 反向代理配置
- 一键部署脚本 `deploy.sh`
- 完整 README（含踩坑指南）
- MIT License

### Tested
- A100 40GB：单图推理 4.2s，模型加载 51.4s
- 单图：4 行文字 100% 准确识别
- 批量 4 张：14.8s（比单图循环快 1.5 倍）

### Notes
- 显存占用：~6.2GB（bf16 精度）
- 磁盘占用：~10GB（模型 6.3GB + 依赖 3.5GB）
- 最低硬件：8GB 显存 GPU（推荐 12GB+）
