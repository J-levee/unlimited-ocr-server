#!/usr/bin/env python3
"""
batch_ocr.py - 生产级批量 OCR 处理器

特性：
  - 并发调用（asyncio）
  - 自动重试
  - 断点续传（已处理的图片跳过）
  - 进度条
  - 结果保存为 JSONL
"""
import asyncio
import aiohttp
import json
import argparse
import time
from pathlib import Path
from tqdm.asyncio import tqdm_asyncio
from tqdm import tqdm


BASE_URL = "http://localhost:8000"
CONCURRENCY = 4
RETRY = 3
TIMEOUT = 300


async def ocr_one(session: aiohttp.ClientSession, image_path: str, prompt: str, semaphore: asyncio.Semaphore) -> dict:
    """单图 OCR（带重试）"""
    async with semaphore:
        for attempt in range(RETRY):
            try:
                payload = {
                    "model": "unlimited-ocr",
                    "messages": [{"role": "user", "content": prompt}],
                    "image": str(image_path),
                    "temperature": 0.0,
                }
                async with session.post(
                    f"{BASE_URL}/v1/chat/completions",
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=TIMEOUT),
                ) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        return {
                            "image": str(image_path),
                            "text": data["choices"][0]["message"]["content"],
                            "elapsed": data.get("_elapsed_seconds", 0),
                            "status": "ok",
                        }
                    else:
                        err = await resp.text()
                        if attempt == RETRY - 1:
                            return {"image": str(image_path), "error": f"HTTP {resp.status}: {err[:200]}", "status": "error"}
                        await asyncio.sleep(2 ** attempt)
            except (asyncio.TimeoutError, aiohttp.ClientError) as e:
                if attempt == RETRY - 1:
                    return {"image": str(image_path), "error": str(e)[:200], "status": "error"}
                await asyncio.sleep(2 ** attempt)


async def batch_ocr(image_dir: Path, output_file: Path, prompt: str, concurrency: int, resume: bool):
    """批量 OCR 入口"""
    # 列出图片
    images = sorted([p for p in image_dir.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".pdf"}])
    if not images:
        print(f"[ERROR] {image_dir} 中没有图片")
        return

    print(f"[INFO] 待处理: {len(images)} 张图")
    print(f"[INFO] 并发数: {concurrency}")
    print(f"[INFO] 输出: {output_file}")

    # 断点续传：读取已完成的图片
    done = set()
    if resume and output_file.exists():
        with output_file.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    if r.get("status") == "ok":
                        done.add(r["image"])
                except json.JSONDecodeError:
                    pass
        print(f"[INFO] 已完成: {len(done)} 张（断点续传）")

    # 过滤剩余
    pending = [p for p in images if str(p) not in done]
    if not pending:
        print("[INFO] 全部完成")
        return
    print(f"[INFO] 待处理: {len(pending)} 张")

    # 并发处理
    semaphore = asyncio.Semaphore(concurrency)
    async with aiohttp.ClientSession() as session:
        tasks = [ocr_one(session, img, prompt, semaphore) for img in pending]
        results = []
        with tqdm(total=len(tasks), desc="OCR 处理") as pbar:
            for coro in asyncio.as_completed(tasks):
                r = await coro
                results.append(r)
                # 实时写入（防止崩溃丢失）
                with output_file.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                pbar.update(1)

    # 汇总
    success = sum(1 for r in results if r["status"] == "ok")
    failed = len(results) - success
    total_time = sum(r.get("elapsed", 0) for r in results if r["status"] == "ok")
    print(f"\n[INFO] 完成: 成功 {success}, 失败 {failed}, 总推理耗时 {total_time:.1f}s")


def main():
    parser = argparse.ArgumentParser(description="批量 OCR 处理器")
    parser.add_argument("--image-dir", required=True, help="图片目录（递归）")
    parser.add_argument("--output", default="ocr_results.jsonl", help="输出 JSONL 文件")
    parser.add_argument("--prompt", default="请准确识别图片中的所有文字", help="识别 prompt")
    parser.add_argument("--concurrency", type=int, default=CONCURRENCY, help="并发数（建议 2-4）")
    parser.add_argument("--no-resume", action="store_true", help="禁用断点续传")
    args = parser.parse_args()

    asyncio.run(batch_ocr(
        image_dir=Path(args.image_dir),
        output_file=Path(args.output),
        prompt=args.prompt,
        concurrency=args.concurrency,
        resume=not args.no_resume,
    ))


if __name__ == "__main__":
    main()
