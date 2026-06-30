#!/usr/bin/env python3
"""
client_example.py - 客户端调用示例

用法：
    python client_example.py --image test.png
    python client_example.py --image test.png --prompt "识别图中数学公式"
    python client_example.py --image-dir ./images --batch
"""
import argparse
import json
import sys
import time
from pathlib import Path

import requests


DEFAULT_BASE_URL = "http://localhost:8000"


def call_chat_completion(base_url: str, image: str, prompt: str = "请准确识别图片中的所有文字"):
    """OpenAI 兼容接口调用"""
    url = f"{base_url}/v1/chat/completions"
    payload = {
        "model": "unlimited-ocr",
        "messages": [{"role": "user", "content": prompt}],
        "image": image,
        "temperature": 0.0,
        "max_tokens": 4096,
    }

    t0 = time.time()
    r = requests.post(url, json=payload, timeout=300)
    elapsed = time.time() - t0

    if r.status_code != 200:
        print(f"[ERROR] {r.status_code}: {r.text}")
        return None

    data = r.json()
    text = data["choices"][0]["message"]["content"]
    return {"text": text, "total_elapsed": elapsed, "server_elapsed": data.get("_elapsed_seconds")}


def call_multi_ocr(base_url: str, images: list, prompt: str = "请准确识别图片中的所有文字"):
    """批量 OCR 调用"""
    url = f"{base_url}/v1/ocr/multi"
    payload = {"images": images, "prompt": prompt}

    t0 = time.time()
    r = requests.post(url, json=payload, timeout=600)
    elapsed = time.time() - t0

    if r.status_code != 200:
        print(f"[ERROR] {r.status_code}: {r.text}")
        return None

    data = r.json()
    return {"results": data["results"], "total_elapsed": elapsed, "server_elapsed": data["total_elapsed"]}


def health_check(base_url: str):
    """健康检查"""
    r = requests.get(f"{base_url}/health", timeout=5)
    return r.json() if r.status_code == 200 else None


def main():
    parser = argparse.ArgumentParser(description="Unlimited-OCR 客户端示例")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help=f"服务地址（默认 {DEFAULT_BASE_URL}）")
    parser.add_argument("--image", help="单张图片路径")
    parser.add_argument("--image-dir", help="目录批量处理（与 --batch 配合）")
    parser.add_argument("--batch", action="store_true", help="批量模式（用 /v1/ocr/multi 端点）")
    parser.add_argument("--prompt", default="请准确识别图片中的所有文字，保持原始排版", help="识别指令")
    parser.add_argument("--output", help="输出到 JSON 文件")
    parser.add_argument("--health", action="store_true", help="只查健康状态")
    args = parser.parse_args()

    # 健康检查
    if args.health or not any([args.image, args.image_dir]):
        print("=== 健康检查 ===")
        h = health_check(args.base_url)
        if h:
            print(json.dumps(h, indent=2, ensure_ascii=False))
        else:
            print("[ERROR] 服务不可达")
        return

    # 单图模式
    if args.image:
        print(f"=== 单图识别: {args.image} ===")
        result = call_chat_completion(args.base_url, args.image, args.prompt)
        if result:
            print(f"\n总耗时: {result['total_elapsed']:.2f}s (服务端: {result['server_elapsed']:.2f}s)")
            print(f"\n识别结果:\n{'-' * 60}")
            print(result["text"])
            print("-" * 60)
            if args.output:
                Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"\n已保存到: {args.output}")
        return

    # 批量模式
    if args.image_dir:
        img_dir = Path(args.image_dir)
        if not img_dir.is_dir():
            print(f"[ERROR] 目录不存在: {img_dir}")
            sys.exit(1)

        images = sorted([str(p) for p in img_dir.glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".pdf"}])
        if not images:
            print(f"[ERROR] 目录 {img_dir} 中没有图片")
            sys.exit(1)

        print(f"=== 批量识别: {len(images)} 张图 ===")
        if args.batch:
            result = call_multi_ocr(args.base_url, images, args.prompt)
            if result:
                print(f"\n总耗时: {result['total_elapsed']:.2f}s (服务端: {result['server_elapsed']:.2f}s)")
                for r in result["results"]:
                    print(f"\n[{r['index']}] {r['image']} ({r['elapsed']}s) - {r['status']}")
                    if r["status"] == "ok":
                        print(f"  {r['text'][:200]}{'...' if len(r['text']) > 200 else ''}")
                    else:
                        print(f"  ERROR: {r['error']}")
                if args.output:
                    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
                    print(f"\n已保存到: {args.output}")
        else:
            # 循环单图调用（兼容性更好）
            for img in images:
                print(f"\n--- {img} ---")
                r = call_chat_completion(args.base_url, img, args.prompt)
                if r:
                    print(f"[{r['total_elapsed']:.2f}s] {r['text'][:200]}{'...' if len(r['text']) > 200 else ''}")


if __name__ == "__main__":
    main()
