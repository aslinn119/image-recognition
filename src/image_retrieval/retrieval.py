"""B负责：TF-IDF、查询编码、候选排序与查询耗时。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .contracts import GalleryIndex, RetrievalModel, SearchResult


def build_retrieval_model(index: GalleryIndex, config: dict[str, Any]) -> RetrievalModel:
    """仅由图库计算IDF，并记录TF、平滑和归一化公式。"""
    raise NotImplementedError("B待实现：TF-IDF检索模型")


def search(query_path: str | Path, index: GalleryIndex, model: RetrievalModel,
           config: dict[str, Any]) -> SearchResult:
    """复用A的提取与编码函数；返回候选列表和分阶段耗时。"""
    raise NotImplementedError("B待实现：查询与初排")


def save_retrieval_model(model: RetrievalModel, output_dir: str | Path) -> None:
    raise NotImplementedError("B待实现：检索模型保存")


def load_retrieval_model(model_dir: str | Path) -> RetrievalModel:
    raise NotImplementedError("B待实现：检索模型加载及索引一致性校验")
