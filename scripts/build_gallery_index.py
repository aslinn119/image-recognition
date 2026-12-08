"""A模块的建库与索引加载入口，在任意工作目录均可调用。"""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from image_retrieval.config import load_config
from image_retrieval.build_index import build_index, save_index, load_index, check_index_config


def main(argv=None):
    parser = argparse.ArgumentParser(description="构建或检查A模块图库索引")
    parser.add_argument("--config", type=Path, help="配置JSON，默认configs/default.json")
    parser.add_argument("--gallery", help="图库路径，默认使用配置paths.gallery")
    parser.add_argument("--output", help="索引目录，默认使用配置paths.cache/index")
    parser.add_argument("--load-only", action="store_true", help="只加载检查现有索引，不重新建库")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    output = args.output or str(Path(config["paths"]["cache"]) / "index")
    if args.load_only:
        index = load_index(output)
    else:
        index = build_index(args.gallery or config["paths"]["gallery"], config)
        save_index(index, output)
        index = load_index(output)
    check_index_config(index, config)
    print(f"检查完成：{len(index.entries)}张有效图片，词频矩阵{index.counts.shape}")


if __name__ == "__main__":
    main()
