#!/usr/bin/env python3
"""
unlimited_ocr_server.py - FastAPI 服务端

提供两个端点：
  - POST /v1/chat/completions  (OpenAI 兼容)
  - POST /v1/ocr/multi        (批量 OCR)
  - GET  /health              (健康检查)
  - GET  /v1/models           (模型列表)

启动：
  python unlimited_ocr_server.py
  python unlimited_ocr_server.py --model-dir /path/to/model --port 8000

环境变量：
  UNLIMITED_OCR_MODEL_DIR  - 模型路径
  TRANSFORMERS_OFFLINE=1   - 离线模式（模型已下载好后启用）
"""
import os
import sys
import time
import base64
import logging
import argparse
import tempfile
from pathlib import Path
from typing import List, Optional, Union
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("ocr-server")

# 全局模型变量
MODEL = None
TOKENIZER = None
MODEL_DIR = None
START_TIME = None


# ============== Pydantic 模型 ==============

class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "unlimited-ocr"
    messages: List[ChatMessage]
    image: Optional[str] = None  # 文件路径/URL/base64
    temperature: float = 0.0
    max_tokens: int = 4096
    stream: bool = False


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: list
    usage: dict


class MultiOCRRequest(BaseModel):
    images: List[str] = Field(..., description="图片路径/URL/base64 列表")
    prompt: str = "请准确识别图片中的所有文字，保持原始排版"


# ============== 模型加载 ==============

def load_model(model_dir: str):
    """加载 Unlimited-OCR 模型"""
    global MODEL, TOKENIZER, MODEL_DIR

    from transformers import AutoModel, AutoTokenizer

    model_path = Path(model_dir).resolve()
    if not model_path.exists():
        raise FileNotFoundError(
            f"模型目录不存在: {model_path}\n"
            f"请先运行: python download_model.py"
        )

    offline = os.environ.get("TRANSFORMERS_OFFLINE", "0") == "1"
    log.info(f"加载模型: {model_path} (offline={offline})")

    t0 = time.time()
    try:
        TOKENIZER = AutoTokenizer.from_pretrained(
            str(model_path),
            trust_remote_code=True,
            local_files_only=offline,
            use_fast=False,
        )
        MODEL = AutoModel.from_pretrained(
            str(model_path),
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            device_map="cuda:0",
            local_files_only=offline,
        )
        MODEL = MODEL.eval()
    except Exception as e:
        log.error(f"模型加载失败: {e}")
        raise

    elapsed = time.time() - t0
    vram = torch.cuda.memory_allocated() / 1024**3 if torch.cuda.is_available() else 0
    log.info(f"模型加载完成 ({elapsed:.1f}s), VRAM: {vram:.2f}GB")
    MODEL_DIR = str(model_path)


def ocr_one(image_path: str, prompt: str = "请准确识别图片中的所有文字", **kwargs) -> dict:
    """单图推理"""
    if MODEL is None:
        raise RuntimeError("模型未加载")

    defaults = dict(
        output_path=tempfile.mkdtemp(prefix="ocr_"),
        eval_mode=True,
        base_size=1024,
        image_size=640,
        crop_mode=True,
        max_length=4096,
        temperature=0.0,
    )
    defaults.update(kwargs)

    t0 = time.time()
    with torch.no_grad():
        result = MODEL.infer(
            tokenizer=TOKENIZER,
            prompt=prompt,
            image_file=image_path,
            **defaults,
        )
    elapsed = time.time() - t0

    # result 可能是字符串或 list
    text = result[0] if isinstance(result, list) else result
    return {"text": text, "elapsed": elapsed}


def resolve_image(image: str) -> str:
    """
    解析 image 字段，支持：
      - 本地文件路径
      - http(s) URL（下载到临时文件）
      - base64 data URI (data:image/png;base64,xxx)
    """
    if not image:
        raise ValueError("image 字段不能为空")

    if image.startswith(("http://", "https://")):
        import requests
        r = requests.get(image, timeout=30)
        r.raise_for_status()
        suffix = Path(image).suffix or ".png"
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        tmp.write(r.content)
        tmp.close()
        return tmp.name

    if image.startswith("data:"):
        # base64 data URI
        header, b64 = image.split(",", 1)
        ext = ".png"
        if "image/jpeg" in header:
            ext = ".jpg"
        elif "image/webp" in header:
            ext = ".webp"
        data = base64.b64decode(b64)
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=ext)
        tmp.write(data)
        tmp.close()
        return tmp.name

    # 本地路径
    p = Path(image)
    if not p.is_absolute():
        p = Path.cwd() / p
    if not p.exists():
        raise FileNotFoundError(f"图片不存在: {p}")
    return str(p)


# ============== FastAPI 应用 ==============

@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期：启动时加载模型，关闭时清理"""
    global START_TIME
    START_TIME = time.time()
    model_dir = os.environ.get("UNLIMITED_OCR_MODEL_DIR", "./models/unlimited-ocr")
    load_model(model_dir)
    log.info(f"服务就绪: http://0.0.0.0:8000")
    log.info(f"健康检查: http://localhost:8000/health")
    yield
    log.info("服务关闭")


app = FastAPI(
    title="Unlimited-OCR Server",
    version="1.0.0",
    description="百度 Unlimited-OCR 模型的 FastAPI 服务封装",
    lifespan=lifespan,
)


@app.get("/health")
async def health():
    """健康检查 + 显存信息"""
    if MODEL is None:
        return JSONResponse({"status": "loading"}, status_code=503)

    info = {
        "status": "ok",
        "model_loaded": True,
        "model_dir": MODEL_DIR,
        "uptime_seconds": time.time() - START_TIME,
    }
    if torch.cuda.is_available():
        info["vram_used_gb"] = round(torch.cuda.memory_allocated() / 1024**3, 2)
        info["vram_reserved_gb"] = round(torch.cuda.memory_reserved() / 1024**3, 2)
        info["vram_total_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2)

    return info


@app.get("/v1/models")
async def list_models():
    """OpenAI 兼容的模型列表"""
    return {
        "object": "list",
        "data": [{
            "id": "unlimited-ocr",
            "object": "model",
            "created": int(time.time()),
            "owned_by": "baidu",
        }],
    }


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatCompletionRequest):
    """OpenAI 兼容的 chat completions"""
    if MODEL is None:
        raise HTTPException(503, "模型未就绪，请稍后重试")

    if not req.image:
        raise HTTPException(400, "缺少 image 字段")

    try:
        img_path = resolve_image(req.image)
    except Exception as e:
        raise HTTPException(400, f"图片解析失败: {e}")

    # 取最后一条 user message 作为 prompt
    prompt = ""
    for msg in req.messages:
        if msg.role == "user":
            prompt = msg.content
    if not prompt:
        prompt = "请准确识别图片中的所有文字"

    try:
        result = ocr_one(img_path, prompt=prompt, temperature=req.temperature, max_length=req.max_tokens)
    except Exception as e:
        log.exception("推理失败")
        raise HTTPException(500, f"推理失败: {e}")
    finally:
        # 清理临时文件
        if img_path.startswith(tempfile.gettempdir()):
            try:
                os.unlink(img_path)
            except OSError:
                pass

    return {
        "id": f"chatcmpl-{int(time.time() * 1000)}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": req.model,
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": result["text"],
            },
            "finish_reason": "stop",
        }],
        "usage": {
            "prompt_tokens": 0,
            "completion_tokens": len(result["text"]),
            "total_tokens": len(result["text"]),
        },
        "_elapsed_seconds": result["elapsed"],
    }


@app.post("/v1/ocr/multi")
async def ocr_multi(req: MultiOCRRequest):
    """批量 OCR"""
    if MODEL is None:
        raise HTTPException(503, "模型未就绪")

    if not req.images:
        raise HTTPException(400, "images 列表不能为空")

    if len(req.images) > 32:
        raise HTTPException(400, "一次最多 32 张图，请分批调用")

    results = []
    t0 = time.time()

    for i, img in enumerate(req.images):
        try:
            img_path = resolve_image(img)
            r = ocr_one(img_path, prompt=req.prompt)
            results.append({
                "index": i,
                "image": img,
                "text": r["text"],
                "elapsed": round(r["elapsed"], 2),
                "status": "ok",
            })
            if img_path.startswith(tempfile.gettempdir()):
                try:
                    os.unlink(img_path)
                except OSError:
                    pass
        except Exception as e:
            results.append({
                "index": i,
                "image": img,
                "error": str(e),
                "status": "error",
            })

    return {
        "results": results,
        "total": len(req.images),
        "success": sum(1 for r in results if r["status"] == "ok"),
        "total_elapsed": round(time.time() - t0, 2),
    }


# ============== 入口 ==============

def parse_args():
    parser = argparse.ArgumentParser(description="Unlimited-OCR FastAPI Server")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="监听地址")
    parser.add_argument("--port", type=int, default=8000, help="监听端口")
    parser.add_argument("--model-dir", type=str, default=None, help="模型路径（也可设环境变量 UNLIMITED_OCR_MODEL_DIR）")
    parser.add_argument("--workers", type=int, default=1, help="worker 数（OCR 是 GPU bound，建议 1）")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.model_dir:
        os.environ["UNLIMITED_OCR_MODEL_DIR"] = args.model_dir

    import uvicorn
    uvicorn.run(
        "unlimited_ocr_server:app",
        host=args.host,
        port=args.port,
        workers=args.workers,
        log_level="info",
    )


if __name__ == "__main__":
    main()
