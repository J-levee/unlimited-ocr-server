#!/usr/bin/env python3
"""
百度 Unlimited-OCR 模型下载脚本

支持 3 个下载源（按推荐度排序）：
  1. HuggingFace (海外/ECS)        默认: baidu/Unlimited-OCR
  2. HF 镜像 (国内最稳)            --mirror
  3. ModelScope (国内备选)          --source modelscope

用法：
    python download_model.py                    # 默认 HuggingFace
    python download_model.py --mirror           # hf-mirror.com 国内镜像
    python download_model.py --source modelscope # ModelScope（国内备选）
    python download_model.py --output /data/models  # 自定义输出路径
"""
import os
import sys
import argparse
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Download Unlimited-OCR model")
    parser.add_argument(
        "--output",
        type=str,
        default="./models/unlimited-ocr",
        help="模型保存路径（默认 ./models/unlimited-ocr）",
    )
    parser.add_argument(
        "--mirror",
        action="store_true",
        help="使用 hf-mirror.com 国内镜像（HuggingFace 仓库）",
    )
    parser.add_argument(
        "--source",
        type=str,
        choices=["hf", "modelscope"],
        default="hf",
        help="下载源：hf (HuggingFace) | modelscope (国内备选)",
    )
    parser.add_argument(
        "--repo",
        type=str,
        default="baidu/Unlimited-OCR",
        help="仓库 ID（HuggingFace 用 baidu/Unlimited-OCR，ModelScope 用 PaddlePaddle/Unlimited-OCR）",
    )
    return parser.parse_args()


def download_from_hf(output_path: Path, repo_id: str):
    """从 HuggingFace 下载（含镜像支持）"""
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("[ERROR] 请先安装依赖: pip install huggingface-hub")
        sys.exit(1)

    return snapshot_download(
        repo_id=repo_id,
        local_dir=str(output_path),
        allow_patterns=REQUIRED_FILES,
        local_dir_use_symlinks=False,  # 避免 Windows symlink 问题
        resume_download=True,  # 断点续传
    )


def download_from_modelscope(output_path: Path, repo_id: str):
    """从 ModelScope 下载（国内备选）"""
    try:
        from modelscope import snapshot_download
    except ImportError:
        print("[ERROR] 请先安装依赖: pip install modelscope")
        sys.exit(1)

    return snapshot_download(
        repo_id=repo_id,
        local_dir=str(output_path),
        allow_patterns=REQUIRED_FILES,
    )


# 必须下载的文件
REQUIRED_FILES = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "modeling_deepseekv2.py",
    "modeling_unlimitedocr.py",
    "configuration_deepseek_v2.py",
    "deepencoder.py",
    "conversation.py",
    "model.safetensors.index.json",
    "model-00001-of-000001.safetensors",  # 6.3GB 主体
]


def main():
    args = parse_args()

    # 配置镜像
    if args.mirror:
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        print("[INFO] 使用国内镜像 hf-mirror.com")

    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 选源
    if args.source == "modelscope":
        repo_id = "PaddlePaddle/Unlimited-OCR"
        source_name = "ModelScope (国内备选)"
    elif args.mirror:
        repo_id = args.repo
        source_name = "HuggingFace 镜像 (hf-mirror.com)"
    else:
        repo_id = args.repo
        source_name = "HuggingFace (海外)"

    print(f"[INFO] 下载源:   {source_name}")
    print(f"[INFO] 仓库:     {repo_id}")
    print(f"[INFO] 保存路径: {output_path}")
    print(f"[INFO] 模型大小: ~6.3GB，预计 10-30 分钟（取决于网速）")
    print()

    # 实际下载
    try:
        if args.source == "modelscope":
            download_from_modelscope(output_path, repo_id)
        else:
            download_from_hf(output_path, repo_id)
    except Exception as e:
        print(f"\n[ERROR] 下载失败: {e}")
        print("\n[提示] 可能的解决方案:")
        print("  1. 检查网络: curl https://huggingface.co")
        print("  2. 使用国内镜像: python download_model.py --mirror")
        print("  3. 改用 ModelScope: python download_model.py --source modelscope")
        print("  4. 手动下载:")
        print("     HuggingFace: https://huggingface.co/baidu/Unlimited-OCR")
        print("     ModelScope:  https://modelscope.cn/models/PaddlePaddle/Unlimited-OCR")
        print(f"     把以下文件放到 {output_path}:")
        for f in REQUIRED_FILES:
            print(f"     - {f}")
        sys.exit(1)

    # 验证关键文件
    print("\n[INFO] 验证模型文件...")
    missing = []
    for f in REQUIRED_FILES:
        if not (output_path / f).exists():
            missing.append(f)

    if missing:
        print(f"[ERROR] 以下文件缺失:")
        for f in missing:
            print(f"  - {f}")
        sys.exit(1)

    # 统计大小
    total_size = sum(f.stat().st_size for f in output_path.rglob("*") if f.is_file())
    print(f"\n[OK] 模型下载完成！")
    print(f"  路径: {output_path}")
    print(f"  大小: {total_size / 1024**3:.2f} GB")
    print(f"  文件: {len(list(output_path.rglob('*')))} 个")
    print()
    print(f"[下一步] 启动服务:")
    print(f"  python server/unlimited_ocr_server.py")


if __name__ == "__main__":
    main()
