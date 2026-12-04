"""C负责：特征匹配、几何验证、候选重排和匹配图。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .contracts import FeatureSet, GalleryIndex, SearchResult


def verify_and_rerank(query_features: FeatureSet, initial: SearchResult,
                      index: GalleryIndex, config: dict[str, Any]) -> SearchResult:
    """保留初排分数；补充验证字段与final_rank；失败候选有明确状态。"""
    raise NotImplementedError("C待实现：几何验证与重排")


def save_match_visualization(query_features: FeatureSet, gallery_features: FeatureSet,
                             output_path: str | Path, config: dict[str, Any]) -> None:
    """在对应的图像坐标系绘制匹配与内点，避免缩放坐标混用。"""
    raise NotImplementedError("C待实现：匹配可视化")
