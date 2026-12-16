"""C负责：特征匹配、几何验证、候选重排和匹配图。"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from dataclasses import replace
from functools import lru_cache
from time import perf_counter
from zipfile import BadZipFile

from .config import resolve_project_path
from .contracts import FeatureSet, GalleryIndex, SearchResult


def _load_gallery_features(path, signature):
    """复用已解压特征。文件标识、大小或修改时间变化时使用新缓存键。"""
    from .features import load_features
    return load_features(path)


_read_cached_features = lru_cache(maxsize=40)(_load_gallery_features)
_read_formal_features = lru_cache(maxsize=120)(_load_gallery_features)


def _match(query, gallery, settings):
    """返回状态、通过比值检验的匹配、符合单应模型的内点。"""
    import cv2
    import numpy as np
    if settings["model"] != "homography":
        raise ValueError("仅支持 homography 模型")
    if query.status != "ok" or gallery.status != "ok":
        return "invalid_features", [], []
    if query.extraction_config != gallery.extraction_config:
        return "feature_config_mismatch", [], []
    if len(gallery.descriptors) < 2:
        return "insufficient_matches", [], []
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(query.descriptors, gallery.descriptors, k=2)
    matches = [m for m, n in pairs if m.distance < settings["ratio_threshold"] * n.distance]
    if settings.get("mutual_nearest", False) and matches:
        gallery_ids = sorted({m.trainIdx for m in matches})
        reverse = cv2.BFMatcher(cv2.NORM_L2).match(gallery.descriptors[gallery_ids], query.descriptors)
        nearest = {gallery_ids[m.queryIdx]: m.trainIdx for m in reverse}
        matches = [m for m in matches if nearest.get(m.trainIdx) == m.queryIdx]
    if len(matches) < 4:
        return "insufficient_matches", matches, []
    src = np.float32([query.keypoints[m.queryIdx] for m in matches])
    dst = np.float32([gallery.keypoints[m.trainIdx] for m in matches])
    model, mask = cv2.findHomography(src, dst, cv2.RANSAC, settings["ransac_reprojection_threshold"])
    if model is None or mask is None or not np.isfinite(model).all():
        return "model_failed", matches, []
    inliers = [m for m, keep in zip(matches, mask.ravel()) if keep]
    enough = (len(inliers) >= settings["min_inliers"] and
              len(inliers) / len(matches) >= settings.get("min_inlier_ratio", 0.4))
    return ("verified" if enough else "insufficient_inliers"), matches, inliers


def _deep_prefix(ordered, verify_batch, needed):
    """Verify disjoint batches and return the reordered prefix only."""
    checked = []
    for limit in (20, 50, *range(100, 401, 50)):
        checked.extend(verify_batch(ordered[len(checked):limit]))
        if len(checked) == len(ordered):
            break
        best = max((c.inliers for c, _ in checked if c.verified), default=0)
        reliable = sum(c.verified and (limit <= 100 or distinct >= 8)
                       for c, distinct in checked)
        if reliable >= needed and best >= (16 if limit <= 100 else 32):
            break

    def priority(pair):
        c, distinct = pair
        if not c.verified:
            return (2, 0, c.initial_rank)
        return (int(distinct < 8), -c.inliers, c.initial_rank)

    return [c for c, _ in sorted(checked, key=priority)]


def verify_and_rerank(query_features: FeatureSet, initial: SearchResult,
                      index: GalleryIndex, config: dict[str, Any]) -> SearchResult:
    """保留初排分数；补充验证字段与final_rank；失败候选有明确状态。"""
    from .features import load_features
    start = perf_counter()
    settings = config["verification"]
    cache = index.metadata.get("feature_cache", {})
    read_cached = _read_formal_features if settings.get("formal_gallery_cache") else _read_cached_features

    deep = settings["enabled"] and settings.get("deep_search", False)
    def verify_one(original):
        item = replace(original, matches=0, inliers=0, inlier_ratio=0.0, verified=False,
                       verification_status="disabled", final_rank=original.initial_rank)
        if not settings["enabled"]:
            return item, 0
        if query_features.status != "ok":
            item.verification_status = "query_" + query_features.status
            return item, 0
        if item.image_id not in cache:
            item.verification_status = "cache_missing"
            return item, 0
        try:
            path = resolve_project_path(cache[item.image_id])
            if settings.get("reuse_gallery_features", False):
                info = path.stat()
                gallery = read_cached(path, (info.st_ino, info.st_mtime_ns, info.st_size))
            else:
                gallery = load_features(path)
        except (OSError, ValueError, KeyError, EOFError, BadZipFile):
            item.verification_status = "cache_error"
            return item, 0
        if gallery.image_id != item.image_id or gallery.relative_path != item.relative_path:
            item.verification_status = "cache_mismatch"
            return item, 0
        status, matches, inliers = _match(query_features, gallery, settings)
        item.verification_status = status
        item.matches, item.inliers = len(matches), len(inliers)
        item.inlier_ratio = item.inliers / item.matches if item.matches else 0.0
        item.verified = status == "verified"
        distinct = len({m.trainIdx for m in inliers}) if deep and item.verified else 0
        return item, distinct

    ordered = sorted(initial.candidates, key=lambda c: c.initial_rank)
    workers = settings.get("workers", 1)
    def verify_batch(batch):
        if workers <= 1 or not settings["enabled"]:
            return list(map(verify_one, batch))
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=min(workers, 8)) as pool:
            return list(pool.map(verify_one, batch))

    if deep:
        candidates = _deep_prefix(ordered, verify_batch, config["retrieval"]["display_top_k"])
    else:
        first = settings.get("first_pass", len(ordered)) if settings["enabled"] else len(ordered)
        candidates = [c for c, _ in verify_batch(ordered[:first])]
        if first < len(ordered):
            needed = config["retrieval"]["display_top_k"]
            if sum(item.verified for item in candidates) < needed:
                candidates.extend(c for c, _ in verify_batch(ordered[first:]))
        if settings["enabled"]:
            candidates.sort(key=lambda c: (not c.verified, -c.inliers if c.verified else 0, c.initial_rank))
    if settings["enabled"]:
        for rank, item in enumerate(candidates, 1):
            item.final_rank = rank
    timing = dict(initial.timings_ms)
    timing["verification_ms"] = (perf_counter() - start) * 1000
    return replace(initial, candidates=candidates, timings_ms=timing)


def _spread_matches(inliers, query, limit=60):
    """优先展示各区域距离最小的内点，再逐轮补齐。仅影响绘图。"""
    from itertools import zip_longest

    width, height = query.processed_size
    cells = {}
    for match in sorted(inliers, key=lambda m: m.distance):
        x, y = query.keypoints[match.queryIdx]
        cell = (int(8 * x / width), int(8 * y / height))
        cells.setdefault(cell, []).append(match)
    chosen = []
    for layer in zip_longest(*cells.values()):
        for match in layer:
            if match is not None:
                chosen.append(match)
                if len(chosen) == limit:
                    return chosen
    return chosen


def draw_match_visualization(query_features: FeatureSet, gallery_features: FeatureSet,
                             config: dict[str, Any], query_image=None):
    """在处理图坐标系连线。界面可直接传入已解码的 BGR 查询图。"""
    import cv2
    from .features import read_image
    def drawing_inputs(features, image=None):
        if image is None:
            image = read_image(resolve_project_path(features.relative_path))
        if image is None or min(features.processed_size) <= 0:
            raise ValueError(f"无法绘制图片 {features.relative_path}")
        image = cv2.resize(image, features.processed_size, interpolation=cv2.INTER_AREA)
        points = [cv2.KeyPoint(float(x), float(y), 1) for x, y in features.keypoints]
        return image, points

    _, _, inliers = _match(query_features, gallery_features, config["verification"])
    first, a = drawing_inputs(query_features, query_image)
    second, b = drawing_inputs(gallery_features)
    return cv2.drawMatches(first, a, second, b, _spread_matches(inliers, query_features), None,
                             matchColor=(50, 220, 50), flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)


def save_match_visualization(query_features: FeatureSet, gallery_features: FeatureSet,
                             output_path: str | Path, config: dict[str, Any]) -> None:
    import cv2
    canvas = draw_match_visualization(query_features, gallery_features, config)
    path = Path(output_path)
    if not path.is_absolute():
        path = resolve_project_path(str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix, canvas)
    if not ok:
        raise OSError(f"无法编码匹配图 {path}")
    path.write_bytes(encoded.tobytes())
