"""公共数据契约；调整字段前同步A、B、C并更新docs/INTERFACES.md。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    import numpy as np


@dataclass
class FeatureSet:
    """关键点属于processed_size坐标系；尺寸均为(width, height)。"""

    image_id: str
    relative_path: str
    keypoints: np.ndarray  # float32, (N, 2), x/y
    descriptors: np.ndarray  # float32, (N, 128) for SIFT
    original_size: tuple[int, int]
    processed_size: tuple[int, int]
    scale_x: float  # processed_width / original_width
    scale_y: float  # processed_height / original_height
    status: Literal["ok", "no_features", "read_error"]
    message: str = ""
    extraction_config: dict[str, Any] = field(default_factory=dict)


@dataclass
class GalleryEntry:
    image_id: str
    relative_path: str
    status: str
    num_features: int


@dataclass
class GalleryIndex:
    """A输出原始词频；不包含B计算的TF-IDF。"""

    vocabulary: np.ndarray  # float32, (K, 128)
    counts: np.ndarray  # nonnegative integer, (G, K)
    entries: list[GalleryEntry]  # 与counts行顺序严格一致
    metadata: dict[str, Any]  # config, schema_version, cache mapping


@dataclass
class RetrievalModel:
    """B建立并保存检索权重，不能从评测查询集计算IDF。"""

    idf: np.ndarray  # (K,)
    gallery_vectors: np.ndarray  # (G, K), normalized TF-IDF
    metadata: dict[str, Any]
    inverted: Any = None


@dataclass
class Candidate:
    image_id: str
    relative_path: str
    initial_score: float
    initial_rank: int  # 从1开始
    matches: int = 0
    inliers: int = 0
    inlier_ratio: float = 0.0
    verified: bool = False
    verification_status: str = "not_run"
    final_rank: int | None = None


@dataclass
class SearchResult:
    candidates: list[Candidate]
    timings_ms: dict[str, float] = field(default_factory=dict)
    message: str = ""
    query_status: Literal["ok", "no_features", "read_error", "not_run"] = "not_run"
