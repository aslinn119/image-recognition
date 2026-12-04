"""C负责公共评测；A与B分别提交自己的实验配置和结果。"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def evaluate(query_manifest: str | Path, relevance_file: str | Path,
             index_dir: str | Path, config: dict[str, Any],
             output_dir: str | Path) -> dict[str, Any]:
    """输出逐查询CSV、汇总指标、配置、环境和失败记录。"""
    raise NotImplementedError("C待实现：评测，不得填入虚构实验数据")
