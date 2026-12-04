"""开发期命令行入口：当前只进行框架检查。"""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path

from .config import PROJECT_ROOT, load_config, resolve_project_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="图像检索项目框架检查；算法尚待实现")
    parser.add_argument("--check", action="store_true", help="检查配置、目录与模块导入")
    parser.add_argument("--config", type=Path, default=None, help="指定配置JSON")
    args = parser.parse_args(argv)
    if not args.check:
        parser.print_help()
        return 0
    try:
        config = load_config(args.config)
        missing = [value for value in config["paths"].values() if not resolve_project_path(value).is_dir()]
        for name in ("contracts", "features", "vocabulary", "build_index", "retrieval", "verification", "evaluate", "app"):
            importlib.import_module(f"image_retrieval.{name}")
        if missing:
            raise ValueError("缺少目录：" + ", ".join(missing))
    except (OSError, ValueError, ImportError) as exc:
        parser.exit(1, f"框架检查失败：{exc}\n")
    print(f"项目位置：{PROJECT_ROOT}")
    print("框架检查通过：配置可读取，目录存在，模块可导入。")
    print("注意：尚未检查算法、界面或评测功能，待实现接口会明确报错。")
    return 0
