"""A负责：图像读取、预处理、SIFT特征与特征缓存。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .contracts import FeatureSet


def extract_features(image_path: str | Path, config: dict[str, Any]) -> FeatureSet:
    """返回处理图坐标系关键点；坏图与无特征图使用明确status。"""
    raise NotImplementedError("A待实现：图像特征提取，见docs/TASKS.md")


def save_features(features: FeatureSet, output_path: str | Path) -> None:
    """保存数组、尺寸、缩放比例、状态及特征配置。"""
    raise NotImplementedError("A待实现：特征缓存保存")


def load_features(cache_path: str | Path) -> FeatureSet:
    raise NotImplementedError("A待实现：特征缓存加载")
