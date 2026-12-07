
"""A负责：批量建库、索引持久化和加载校验。"""

from __future__ import annotations

import csv
import hashlib
import json
import time
import zipfile
from dataclasses import replace

from pathlib import Path
from typing import Any

import cv2

from .contracts import GalleryIndex, GalleryEntry, FeatureSet

from .features import (
    extract_features,
    save_features,
    load_features
)


# ==================== 基础配置 ====================

# 项目根目录
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# 支持扫描的图片格式
IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png",
    ".bmp", ".webp", ".tif", ".tiff"
}

# 特征缓存算法版本
# 如果以后修改了特征提取逻辑，需要更新此版本
FEATURE_CACHE_VERSION = 1


# ==================== 图库扫描 ====================

def resolve_path(path: str | Path) -> Path:
    """将相对路径转换为以项目根目录为基准的绝对路径。"""

    path = Path(path)

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    return path.resolve()


def scan_gallery(gallery_dir: str | Path) -> list[Path]:
    """递归扫描图库，返回按固定顺序排列的图片路径。"""

    gallery_dir = resolve_path(gallery_dir)

    # 检查图库是否存在
    if not gallery_dir.is_dir():
        raise FileNotFoundError(
            f"图库目录不存在: {gallery_dir}"
        )

    image_paths = []

    # 递归查找所有支持的图片
    for path in gallery_dir.rglob("*"):

        if (
            path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        ):
            image_paths.append(path)

    # 按图片ID排序，保证每次扫描顺序一致
    image_paths.sort(key=get_image_id)

    return image_paths


def get_image_id(image_path: str | Path) -> str:
    """使用规范化的项目相对路径作为图片ID。"""

    image_path = resolve_path(image_path)

    return image_path.relative_to(
        PROJECT_ROOT
    ).as_posix()


# ==================== 缓存路径与摘要 ====================

def get_cache_path(
    image_path: str | Path,
    cache_dir: str | Path
) -> Path:
    """根据图片ID生成稳定的缓存文件名。"""

    image_id = get_image_id(image_path)

    # 计算路径的SHA-256摘要
    cache_id = hashlib.sha256(
        image_id.encode("utf-8")
    ).hexdigest()

    cache_dir = resolve_path(cache_dir)

    return cache_dir / f"{cache_id}.npz"


def get_file_hash(image_path: str | Path) -> str:
    """计算图片文件内容的SHA-256摘要。"""

    image_path = resolve_path(image_path)

    sha256 = hashlib.sha256()

    # 分块读取文件，避免占用过多内存
    with image_path.open("rb") as f:

        while True:

            chunk = f.read(1024 * 1024)

            if not chunk:
                break

            sha256.update(chunk)

    return sha256.hexdigest()


def get_extraction_config(
    config: dict[str, Any]
) -> dict[str, Any]:
    """获取实际使用的特征提取参数。"""

    feature_config = config["features"]

    # 与features.py中的实际参数保持一致
    return {
        "method": feature_config["method"],
        "max_image_side": feature_config["max_image_side"],
        "max_features": feature_config["max_features"],
        "nOctaveLayers": 3,
        "contrastThreshold": 0.04,
        "edgeThreshold": 10,
        "sigma": 1.6
    }


def get_cache_metadata(
    image_path: str | Path,
    config: dict[str, Any]
) -> dict[str, Any]:
    """生成用于判断缓存是否有效的元数据。"""

    return {
        "image_id": get_image_id(image_path),

        # 判断原始图片内容是否发生变化
        "file_hash": get_file_hash(image_path),

        # 判断特征参数是否发生变化
        "extraction_config": get_extraction_config(config),

        # 判断提取算法版本是否变化
        "cache_version": FEATURE_CACHE_VERSION,

        # OpenCV版本发生变化时重新提取
        "opencv_version": cv2.__version__
    }


def save_cache_metadata(
    metadata: dict[str, Any],
    metadata_path: Path
) -> None:
    """保存缓存对应的元数据。"""

    metadata_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    with metadata_path.open(
        "w", encoding="utf-8"
    ) as f:

        json.dump(
            metadata,
            f,
            ensure_ascii=False,
            indent=4
        )


# ==================== 缓存有效性检查 ====================

def load_valid_cache(
    cache_path: Path,
    metadata_path: Path,
    current_metadata: dict[str, Any]
) -> FeatureSet | None:
    """检查缓存是否有效，有效则直接加载。"""

    # 特征文件或元数据不存在
    if (
        not cache_path.is_file()
        or not metadata_path.is_file()
    ):
        return None

    try:

        # 读取上一次保存的缓存元数据
        with metadata_path.open(
            "r", encoding="utf-8"
        ) as f:

            old_metadata = json.load(f)

        # 图片内容、参数或版本发生变化
        if old_metadata != current_metadata:
            return None

        # 加载实际的特征缓存
        features = load_features(cache_path)

        # 检查缓存是否与当前图片对应
        if features.image_id != current_metadata["image_id"]:
            return None

        if features.relative_path != current_metadata["image_id"]:
            return None

        # 检查缓存内部的特征参数
        if (
            features.extraction_config
            != current_metadata["extraction_config"]
        ):
            return None

        # 读取失败的图片不复用缓存
        if features.status == "read_error":
            return None

        return features

    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        EOFError,
        zipfile.BadZipFile
    ):

        # 缓存损坏时重新提取，不中断整个建库过程
        return None


# ==================== 单张图片的缓存管理 ====================

def extract_or_load(
    image_path: str | Path,
    config: dict[str, Any],
    cache_dir: str | Path
) -> tuple[FeatureSet, bool, Path]:
    """优先加载有效缓存，否则重新提取特征。

    返回：
        features: 图片特征对象
        cache_hit: 是否成功复用已有缓存
        cache_path: 对应缓存文件路径
    """

    image_path = resolve_path(image_path)

    # 获取当前图片对应的缓存路径
    cache_path = get_cache_path(
        image_path, cache_dir
    )

    # 每份特征缓存对应一份JSON元数据
    metadata_path = cache_path.with_suffix(".json")

    try:

        # 获取当前图片内容和参数信息
        current_metadata = get_cache_metadata(
            image_path, config
        )

    except OSError:

        # 文件无法读取时交给特征提取函数处理
        features = extract_features(
            image_path, config
        )

        return features, False, cache_path

    # 检查是否可以直接复用已有缓存
    features = load_valid_cache(
        cache_path,
        metadata_path,
        current_metadata
    )

    if features is not None:
        return features, True, cache_path

    # 缓存不存在或已失效，重新提取特征
    features = extract_features(
        image_path, config
    )

    # 正常图片和无特征图片均可保存缓存
    # 读取失败的图片不写入新的缓存
    if features.status != "read_error":

        # 防止提取特征期间图片发生变化
        try:
            current_hash = get_file_hash(image_path)
        except OSError:
            current_hash = None

        if current_hash != current_metadata["file_hash"]:
            # 特征提取期间图片被修改或删除，此次结果不能进入有效清单，
            # 也不能让后续模块通过旧映射读取过期特征。
            metadata_path.unlink(missing_ok=True)
            cache_path.unlink(missing_ok=True)
            features = replace(
                features,
                keypoints=features.keypoints[:0],
                descriptors=features.descriptors[:0],
                original_size=(0, 0), processed_size=(0, 0),
                scale_x=1.0, scale_y=1.0,
                status="read_error",
                message="图片在特征提取期间发生变化或无法读取，请重试"
            )
            return features, False, cache_path

        # 保存前检查实际使用的参数是否一致
        if (
            features.extraction_config
            != current_metadata["extraction_config"]
        ):
            raise ValueError("特征参数与缓存配置不一致")

        # 先删除旧元数据，避免保存中途失败后误用旧缓存
        metadata_path.unlink(missing_ok=True)

        # 保存特征数组
        save_features(
            features, cache_path
        )

        # 保存对应的内容摘要和配置信息
        save_cache_metadata(
            current_metadata, metadata_path
        )

    else:

        # 如果当前图片读取失败，清除对应的旧缓存
        metadata_path.unlink(missing_ok=True)
        cache_path.unlink(missing_ok=True)

    return features, False, cache_path


# ==================== 批量特征提取 ====================

def batch_extract_features(
    gallery_dir: str | Path,
    config: dict[str, Any],
    cache_dir: str | Path | None = None
) -> tuple[
    list[FeatureSet],
    list[GalleryEntry],
    list[dict[str, Any]],
    dict[str, str]
]:
    """批量处理图库，自动提取或加载特征。

    返回：
        valid_features: 有效图片的特征列表
        entries: 有效图片清单
        build_logs: 所有图片的处理记录
        feature_cache: 图片ID到缓存路径的映射
    """

    # 默认使用公共配置中的缓存目录
    if cache_dir is None:

        cache_dir = (
            Path(config["paths"]["cache"]) / "features"
        )

    cache_dir = resolve_path(cache_dir)

    cache_dir.mkdir(
        parents=True, exist_ok=True
    )

    # 扫描整个图库
    image_paths = scan_gallery(gallery_dir)

    # 只保存有效图片，供后续训练视觉词典
    valid_features = []

    # 有效图片清单，与特征列表顺序一致
    entries = []

    # 保存所有图片的处理结果，包括失败图片
    build_logs = []

    # 供C查找对应图片的特征缓存
    feature_cache = {}

    total = len(image_paths)

    print(f"\n扫描到 {total} 张图片")

    for i, image_path in enumerate(
        image_paths, start=1
    ):

        start = time.perf_counter()

        # 提取特征或者加载缓存
        features, cache_hit, cache_path = extract_or_load(
            image_path,
            config,
            cache_dir
        )

        elapsed_ms = (
            time.perf_counter() - start
        ) * 1000

        num_features = len(features.keypoints)

        # 区分重新提取和缓存加载
        source = "cache" if cache_hit else "extract"

        # 记录所有图片的处理结果
        build_logs.append({
            "image_id": features.image_id,
            "relative_path": features.relative_path,
            "status": features.status,
            "num_features": num_features,
            "source": source,
            "elapsed_ms": round(elapsed_ms, 3),
            "message": features.message
        })

        # 只有有效图片进入正式检索数据
        if features.status == "ok":

            valid_features.append(features)

            entries.append(
                GalleryEntry(
                    image_id=features.image_id,
                    relative_path=features.relative_path,
                    status=features.status,
                    num_features=num_features
                )
            )

            # 保存真实存在的缓存路径，使用项目相对路径
            if (
                cache_path.is_file()
                and cache_path.with_suffix(".json").is_file()
            ):
                feature_cache[features.image_id] = (
                    cache_path.relative_to(
                        PROJECT_ROOT
                    ).as_posix()
                )

        print(
            f"[{i}/{total}] "
            f"{features.relative_path} | "
            f"{features.status} | "
            f"features={num_features} | "
            f"{source} | "
            f"{elapsed_ms:.2f} ms"
        )

    return (
        valid_features,
        entries,
        build_logs,
        feature_cache
    )


# ==================== 图片清单与日志保存 ====================

def save_gallery_manifest(
    entries: list[GalleryEntry],
    output_path: str | Path
) -> None:
    """保存有效图库图片清单。"""

    output_path = resolve_path(output_path)

    output_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    fieldnames = [
        "image_id",
        "relative_path",
        "status",
        "num_features"
    ]

    with output_path.open(
        "w",
        encoding="utf-8",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=fieldnames
        )

        writer.writeheader()

        for entry in entries:

            writer.writerow({
                "image_id": entry.image_id,
                "relative_path": entry.relative_path,
                "status": entry.status,
                "num_features": entry.num_features
            })


def save_build_log(
    build_logs: list[dict[str, Any]],
    output_path: str | Path
) -> None:
    """保存所有图片的处理日志。"""

    output_path = resolve_path(output_path)

    output_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    fieldnames = [
        "image_id",
        "relative_path",
        "status",
        "num_features",
        "source",
        "elapsed_ms",
        "message"
    ]

    with output_path.open(
        "w",
        encoding="utf-8",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=fieldnames
        )

        writer.writeheader()

        writer.writerows(build_logs)


# ==================== 构建结果统计 ====================

def summarize_build(
    build_logs: list[dict[str, Any]]
) -> dict[str, Any]:
    """统计批量特征提取结果。"""

    total = len(build_logs)

    valid = sum(
        log["status"] == "ok"
        for log in build_logs
    )

    no_features = sum(
        log["status"] == "no_features"
        for log in build_logs
    )

    read_error = sum(
        log["status"] == "read_error"
        for log in build_logs
    )

    cache_hits = sum(
        log["source"] == "cache"
        for log in build_logs
    )

    extracted = total - cache_hits

    total_features = sum(
        log["num_features"]
        for log in build_logs
    )

    total_ms = sum(
        log["elapsed_ms"]
        for log in build_logs
    )

    return {
        "total_images": total,
        "valid_images": valid,
        "no_features_images": no_features,
        "read_error_images": read_error,
        "cache_hits": cache_hits,
        "extracted_images": extracted,
        "total_features": total_features,

        "average_features": round(
            total_features / valid, 2
        ) if valid else 0,

        "cache_hit_rate": round(
            cache_hits / total, 4
        ) if total else 0,

        "total_time_ms": round(total_ms, 3),

        "average_time_ms": round(
            total_ms / total, 3
        ) if total else 0
    }


# ==================== 公共建库接口 ====================

def build_index(
    gallery_dir: str | Path,
    config: dict[str, Any]
) -> GalleryIndex:
    """离线建库，返回完整图库索引。"""

    # 第二阶段已完成批量特征提取和缓存管理
    # 后续接入视觉词典训练及词频编码
    raise NotImplementedError(
        "A待实现：视觉词典训练与完整离线建库"
    )


def save_index(
    index: GalleryIndex,
    output_dir: str | Path
) -> None:
    """保存完整图库索引。"""

    raise NotImplementedError(
        "A待实现：索引保存"
    )


def load_index(
    index_dir: str | Path
) -> GalleryIndex:
    """加载完整图库索引并检查配置一致性。"""

    raise NotImplementedError(
        "A待实现：索引加载与配置一致性检查"
    )
