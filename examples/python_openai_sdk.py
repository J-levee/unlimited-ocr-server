#!/usr/bin/env python3
"""
python_openai_sdk.py - 用 OpenAI 官方 SDK 调用 unlimited-ocr-server

优势：自动重试、流式响应、类型提示等
"""
from openai import OpenAI

# 初始化客户端（base_url 指向 unlimited-ocr-server）
client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="dummy",  # unlimited-ocr-server 不校验 API key
)


# ============== 示例 1: 单图识别 ==============
def ocr_single_image(image_path: str):
    """单图 OCR"""
    resp = client.chat.completions.create(
        model="unlimited-ocr",
        messages=[{"role": "user", "content": "请准确识别图片中的所有文字"}],
        extra_body={"image": image_path},  # unlimited-ocr-server 扩展字段
    )
    print(f"识别结果:\n{resp.choices[0].message.content}")
    return resp.choices[0].message.content


# ============== 示例 2: 自定义 prompt ==============
def ocr_with_prompt(image_path: str, prompt: str):
    """自定义 prompt"""
    resp = client.chat.completions.create(
        model="unlimited-ocr",
        messages=[{"role": "user", "content": prompt}],
        extra_body={"image": image_path},
    )
    return resp.choices[0].message.content


# ============== 示例 3: HTTP URL 图片 ==============
def ocr_from_url(image_url: str):
    """从 URL 识别图片"""
    resp = client.chat.completions.create(
        model="unlimited-ocr",
        messages=[{"role": "user", "content": "识别图中文字"}],
        extra_body={"image": image_url},  # 直接传 URL，服务端会下载
    )
    return resp.choices[0].message.content


# ============== 示例 4: base64 图片 ==============
import base64
from pathlib import Path


def ocr_from_base64(image_path: str):
    """从 base64 编码识别图片"""
    data = Path(image_path).read_bytes()
    b64 = base64.b64encode(data).decode()
    data_uri = f"data:image/png;base64,{b64}"

    resp = client.chat.completions.create(
        model="unlimited-ocr",
        messages=[{"role": "user", "content": "识别图中文字"}],
        extra_body={"image": data_uri},
    )
    return resp.choices[0].message.content


# ============== 示例 5: 异步并发调用 ==============
import asyncio
from openai import AsyncOpenAI


async def ocr_concurrent(image_paths: list):
    """并发识别多张图"""
    aclient = AsyncOpenAI(
        base_url="http://localhost:8000/v1",
        api_key="dummy",
    )

    async def ocr_one(path):
        resp = await aclient.chat.completions.create(
            model="unlimited-ocr",
            messages=[{"role": "user", "content": "识别图中文字"}],
            extra_body={"image": str(path)},
        )
        return path, resp.choices[0].message.content

    tasks = [ocr_one(p) for p in image_paths]
    return await asyncio.gather(*tasks)


# ============== 主函数 ==============
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("用法: python python_openai_sdk.py <image_path>")
        sys.exit(1)

    image_path = sys.argv[1]
    print(f"=== 单图识别: {image_path} ===\n")
    text = ocr_single_image(image_path)
    print(f"\n结果:\n{text}")
