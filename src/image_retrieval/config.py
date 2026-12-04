"""公共配置读取：不依赖当前工作目录，不实现算法。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    config_path = Path(path) if path is not None else PROJECT_ROOT / "configs/default.json"
    with config_path.open(encoding="utf-8") as handle:
        config = json.load(handle)
    if config.get("schema_version") != 1:
        raise ValueError("配置schema_version必须为1")
    required = {"gallery", "queries", "annotations", "cache", "results"}
    if not required.issubset(config.get("paths", {})):
        raise ValueError("配置paths缺少必要的项目目录")
    for name in required:
        value = config["paths"][name]
        if not isinstance(value, str) or not value or Path(value).is_absolute():
            raise ValueError(f"paths.{name}必须为非空相对路径")
        resolved = (PROJECT_ROOT / value).resolve()
        if not resolved.is_relative_to(PROJECT_ROOT):
            raise ValueError(f"paths.{name}不能指向项目目录之外")
    return config


def resolve_project_path(relative_path: str) -> Path:
    """以项目根目录解析数据路径。"""
    path = Path(relative_path)
    resolved = (PROJECT_ROOT / path).resolve()
    if path.is_absolute() or not resolved.is_relative_to(PROJECT_ROOT):
        raise ValueError("请提供项目内的相对路径")
    return resolved
