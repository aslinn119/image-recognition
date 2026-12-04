"""A负责：批量建库、索引持久化和加载校验。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .contracts import GalleryIndex


def build_index(gallery_dir: str | Path, config: dict[str, Any]) -> GalleryIndex:
    raise NotImplementedError("A待实现：离线建库")


def save_index(index: GalleryIndex, output_dir: str | Path) -> None:
    raise NotImplementedError("A待实现：索引保存")


def load_index(index_dir: str | Path) -> GalleryIndex:
    raise NotImplementedError("A待实现：索引加载与配置一致性检查")
