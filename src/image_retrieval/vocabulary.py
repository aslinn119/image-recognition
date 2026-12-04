"""A负责：描述子抽样、K-means词典和原始词频编码。"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .contracts import FeatureSet

if TYPE_CHECKING:
    import numpy as np


def train_vocabulary(features: list[FeatureSet], config: dict[str, Any]) -> np.ndarray:
    """仅使用图库描述子；固定种子；输出(K, 128)词典。"""
    raise NotImplementedError("A待实现：视觉词典训练")


def encode_counts(descriptors: np.ndarray, vocabulary: np.ndarray) -> np.ndarray:
    """输出长度K的原始词频；TF-IDF由B实现。"""
    raise NotImplementedError("A待实现：描述子量化与词频统计")
