"""B负责主界面；A与C提供建库和可视化功能供集成。"""

from __future__ import annotations

from typing import Any


def run_app(config: dict[str, Any]) -> None:
    """界面方案确定后更新依赖、运行入口与README。"""
    raise NotImplementedError("B待实现：界面、建库加载、查询与结果展示")
