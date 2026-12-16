"""B负责：TF-IDF、查询编码、候选排序与查询耗时。"""

from __future__ import annotations

from hashlib import sha256
import json
from os import replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import Any

import numpy as np

from .config import PROJECT_ROOT, resolve_project_path
from .contracts import Candidate, FeatureSet, GalleryIndex, RetrievalModel, SearchResult
from .features import extract_features
from .inverted import InvertedIndex
from .vocabulary import encode_counts


def _normalize(vec):
    # L2 归一化，零向量保持为零。
    norm = np.sqrt(np.sum(vec ** 2, axis=-1, keepdims=True))
    return np.divide(vec, norm, out=np.zeros_like(vec), where=norm > 0)


def _index_key(index: GalleryIndex) -> str:
    info = {
        "vocabulary_shape": index.vocabulary.shape,
        "counts_shape": index.counts.shape,
        "entries": [(e.image_id, e.relative_path) for e in index.entries],
        "config": index.metadata.get("config"),
    }
    key = sha256(json.dumps(info, sort_keys=True).encode("utf-8"))
    key.update(np.asarray(index.vocabulary, dtype="<f4").tobytes())
    key.update(np.asarray(index.counts, dtype="<i8").tobytes())
    return key.hexdigest()


def _check_model(index: GalleryIndex, model: RetrievalModel) -> None:
    if (model.gallery_vectors.shape != index.counts.shape
            or model.idf.shape != (index.counts.shape[1],)
            or model.metadata.get("index_key") != _index_key(index)):
        raise ValueError("检索模型与图库索引不一致，请重新加载索引")


def build_retrieval_model(index: GalleryIndex, config: dict[str, Any]) -> RetrievalModel:
    db_tf = np.asarray(index.counts)
    if db_tf.shape != (len(index.entries), len(index.vocabulary)):
        raise ValueError("图库词频矩阵与词典或清单不一致")

    # TF 用原始计数，最后做 L2；IDF 用自然对数，分子分母各加 1。
    df = np.count_nonzero(db_tf > 0, axis=0)
    idf = np.log((len(db_tf) + 1) / (df + 1)) + 1
    mat = _normalize(db_tf * idf)
    meta = {
        "schema_version": 1,
        "index_key": _index_key(index),
        "config": config,
        "tf": "count",
        "idf": "ln((N + 1) / (df + 1)) + 1",
        "norm": "l2",
    }
    model = RetrievalModel(idf, mat, meta)
    if config["retrieval"].get("backend") == "inverted":
        model.inverted = InvertedIndex.build(mat)
    return model


def score_gallery(model, query_vector, backend="dense"):
    """Compute cosine scores for normalized TF-IDF, including zero-score images."""
    if backend == "dense":
        scores = model.gallery_vectors @ query_vector
    elif backend == "inverted":
        if model.inverted is None:  # loaded models only persist the dense matrix
            model.inverted = InvertedIndex.build(model.gallery_vectors)
        scores = model.inverted.score(query_vector)
    else:
        raise ValueError(f"Unknown retrieval backend: {backend}")
    return np.clip(scores, 0, 1)


def rank_scores(scores, entries):
    return sorted(range(len(scores)), key=lambda i: (-scores[i], entries[i].image_id))


def search(query_path: str | Path, index: GalleryIndex, model: RetrievalModel,
           config: dict[str, Any]) -> SearchResult:
    res, _ = _search_with_features(query_path, index, model, config)
    return res


def _search_with_features(query_path: str | Path, index: GalleryIndex,
                          model: RetrievalModel,
                          config: dict[str, Any], *, gray_transform=None, full_ids=None) -> tuple[SearchResult, FeatureSet | None]:
    if not index.entries:
        return SearchResult([], message="图库索引为空"), None
    _check_model(index, model)

    cfg = index.metadata.get("config") or model.metadata["config"]
    path = (PROJECT_ROOT / query_path).resolve()
    if not path.is_relative_to(PROJECT_ROOT) or not path.is_file():
        return SearchResult([], message="查询图片不存在或路径不在项目目录内", query_status="read_error"), None

    start = perf_counter()
    if gray_transform is None:
        feat = extract_features(path, cfg)
    else:
        from .features import _extract_features
        feat = _extract_features(path, cfg, gray_transform)
    t_feat = perf_counter()
    times = {"feature_ms": (t_feat - start) * 1000}
    if feat.status != "ok":
        msg = "查询图片无法读取" if feat.status == "read_error" else "查询图片没有可用特征"
        times["total_ms"] = times["feature_ms"]
        return SearchResult([], times, msg, query_status=feat.status), feat

    tf = encode_counts(feat.descriptors, index.vocabulary)
    q_vec = _normalize(tf * model.idf)
    t_encode = perf_counter()
    times["encode_ms"] = (t_encode - t_feat) * 1000

    res = []
    if q_vec.any():
        # 两边都已 L2 归一化，点积就是余弦相似度。
        sim = score_gallery(model, q_vec, config["retrieval"].get("backend", "dense"))
        idx = rank_scores(sim, index.entries)
        res = _take_candidates(idx, sim, index, feat, path, config["retrieval"]["candidate_count"])
    end = perf_counter()
    times["rank_ms"] = (end - t_encode) * 1000
    times["total_ms"] = (end - start) * 1000
    if full_ids is not None and res:
        # Full self-exclusion is evaluation-only. Keep the UI candidate limit intact.
        full_ids.extend(c.image_id for c in _take_candidates(
            idx, sim, index, feat, path, len(idx)))
    msg = "" if res else "没有可返回的候选图片"
    return SearchResult(res, times, msg, query_status="ok"), feat


def _take_candidates(idx, sim, index, feat, query, n):
    res = []
    size = query.stat().st_size
    data = None
    for i in idx:
        if len(res) >= n:
            break
        entry = index.entries[i]
        path = resolve_project_path(entry.relative_path)
        if entry.image_id == feat.image_id or path == query:
            continue
        # 上传会改路径，仍需排除字节相同的图库原图。
        if path.is_file() and path.stat().st_size == size:
            if data is None:
                data = query.read_bytes()
            if path.read_bytes() == data:
                continue
        rank = len(res) + 1
        res.append(Candidate(entry.image_id, entry.relative_path, float(sim[i]),
                             rank, final_rank=rank))
    return res


def save_retrieval_model(model: RetrievalModel, output_dir: str | Path) -> None:
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path, suffix=".npz", delete=False) as file:
        tmp = Path(file.name)
    try:
        np.savez_compressed(tmp, idf=model.idf, gallery_vectors=model.gallery_vectors,
                            metadata=json.dumps(model.metadata, ensure_ascii=False))
        replace(tmp, path / "retrieval.npz")
    finally:
        tmp.unlink(missing_ok=True)


def load_retrieval_model(model_dir: str | Path) -> RetrievalModel:
    with np.load(Path(model_dir) / "retrieval.npz", allow_pickle=False) as data:
        idf = data["idf"]
        mat = data["gallery_vectors"]
        meta = json.loads(data["metadata"].item())
    if (meta.get("schema_version") != 1 or not meta.get("index_key")
            or idf.ndim != 1 or mat.ndim != 2 or mat.shape[1] != idf.size):
        raise ValueError("检索模型格式无效")
    return RetrievalModel(idf, mat, meta)
