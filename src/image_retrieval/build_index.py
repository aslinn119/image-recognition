
"""A负责：批量建库、索引持久化和加载校验。"""

from __future__ import annotations

import csv
import hashlib
import json
import time
import zipfile
import copy

from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .contracts import GalleryIndex, GalleryEntry, FeatureSet

from .features import (
    extract_features,
    save_features,
    load_features
)

from .vocabulary import (
    train_vocabulary,
    encode_counts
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

    start_all = time.perf_counter()

    # 复制配置，避免外部修改影响已经构建的索引
    config = copy.deepcopy(config)

    print("\n" + "=" * 60)
    print("开始构建完整图库索引")
    print("=" * 60)

    # ==================== 1. 批量特征提取 ====================

    start = time.perf_counter()

    features, entries, build_logs, feature_cache = (
        batch_extract_features(gallery_dir, config)
    )

    feature_ms = (time.perf_counter() - start) * 1000

    if not features:
        raise ValueError("图库中没有有效图片，无法建立索引")

    print("\n有效图库图片数:", len(features))

    # 记录原始图片及特征缓存的内容摘要
    source_hashes = {}
    cache_file_hashes = {}

    # 原图摘要覆盖全部扫描记录。无特征/损坏图片也可能稍后被原地
    # 替换为有效照片，仅检查有效清单会漏掉这种图库变化。
    for log in build_logs:
        try:
            source_hashes[log["image_id"]] = get_file_hash(log["relative_path"])
        except OSError:
            if log["status"] != "read_error":
                raise RuntimeError(f"图库图片已无法读取，请重新建库: {log['image_id']}")
            # 无法读取时记为None；之后恢复可读会触发索引失效。
            source_hashes[log["image_id"]] = None

    for feature, entry in zip(features, entries):

        if entry.image_id not in feature_cache:
            raise RuntimeError(
                f"图片缺少特征缓存: {entry.image_id}"
            )

        image_path = resolve_path(entry.relative_path)

        cache_path = resolve_path(
            feature_cache[entry.image_id]
        )

        current_metadata = get_cache_metadata(
            image_path, config
        )

        # 再次检查缓存是否有效
        cached = load_valid_cache(
            cache_path,
            cache_path.with_suffix(".json"),
            current_metadata
        )

        if cached is None or cached.status != "ok":
            raise RuntimeError(
                f"图片缓存已失效，请重新建库: {entry.image_id}"
            )

        # 确认缓存与本次建库使用的特征完全一致
        if (
            not np.array_equal(
                cached.descriptors, feature.descriptors
            )
            or not np.array_equal(
                cached.keypoints, feature.keypoints
            )
        ):
            raise RuntimeError(
                f"特征缓存内容不一致: {entry.image_id}"
            )

        source_hashes[entry.image_id] = (
            current_metadata["file_hash"]
        )

        cache_file_hashes[entry.image_id] = (
            get_file_hash(cache_path)
        )

    # ==================== 2. 训练视觉词典 ====================

    start = time.perf_counter()

    vocabulary = train_vocabulary(
        features, config
    )

    vocabulary_ms = (time.perf_counter() - start) * 1000

    # ==================== 3. 图库词频编码 ====================

    start = time.perf_counter()

    counts_list = []

    for feature in features:

        # 使用全部描述子进行词频编码
        counts = encode_counts(
            feature.descriptors,
            vocabulary
        )

        counts_list.append(counts)

    # 每张图片的词频向量对应矩阵的一行
    gallery_counts = np.stack(
        counts_list,
        axis=0
    )

    encoding_ms = (time.perf_counter() - start) * 1000

    # ==================== 4. 生成索引元数据 ====================

    summary = summarize_build(build_logs)

    max_per_image = config["vocabulary"][
        "max_descriptors_per_image"
    ]

    # 统计实际参与词典训练的描述子数量
    sampled_count = sum(
        min(len(feature.descriptors), max_per_image)
        for feature in features
    )

    metadata = {
        # 索引文件格式版本
        "schema_version": 1,

        # 完整建库配置
        "config": config,

        # 图库目录
        "gallery_dir": get_image_id(gallery_dir),

        # 图片ID与特征缓存路径的对应关系
        "feature_cache": feature_cache,

        # 原始图片内容摘要
        "source_hashes": source_hashes,

        # 特征缓存文件内容摘要
        "cache_file_hashes": cache_file_hashes,

        # 实际特征提取参数
        "extraction_config": get_extraction_config(config),

        "feature_cache_version": FEATURE_CACHE_VERSION,

        # 矩阵形状及特征数量
        "vocabulary_shape": list(vocabulary.shape),
        "counts_shape": list(gallery_counts.shape),
        "valid_images": len(entries),
        "total_descriptors": int(gallery_counts.sum()),
        "sampled_descriptors": sampled_count,

        # 视觉词典训练参数
        "training_config": {
            "algorithm": "K-means",
            "initialization": "K-means++",
            "max_iterations": 100,
            "epsilon": 0.1,
            "attempts": 3,
            "random_seed": config["vocabulary"]["random_seed"]
        },

        # 各阶段耗时
        "timings_ms": {
            "feature_preparation": round(feature_ms, 3),
            "vocabulary_training": round(vocabulary_ms, 3),
            "encoding": round(encoding_ms, 3),
            "total_build": 0
        },

        "build_summary": summary,
        "build_logs": build_logs,

        # 记录运行环境
        "opencv_version": cv2.__version__,
        "numpy_version": np.__version__
    }

    # ==================== 5. 组装完整索引 ====================

    index = GalleryIndex(
        vocabulary=vocabulary,
        counts=gallery_counts,
        entries=entries,
        metadata=metadata
    )

    # 检查索引内部的数据一致性
    validate_index(index)

    metadata["timings_ms"]["total_build"] = round(
        (time.perf_counter() - start_all) * 1000,
        3
    )

    print("\n完整图库索引构建成功")
    print("视觉词典形状:", index.vocabulary.shape)
    print("图库词频矩阵形状:", index.counts.shape)
    print("有效图库图片数:", len(index.entries))
    print("全部词频总和:", index.counts.sum())
    print(
        "建库总耗时:",
        metadata["timings_ms"]["total_build"],
        "ms"
    )

    return index


# ==================== 索引一致性检查 ====================

def validate_index(index: GalleryIndex) -> None:
    """检查图库索引的数据格式和内部一致性。"""

    vocabulary = index.vocabulary
    counts = index.counts
    entries = index.entries
    metadata = index.metadata

    # ==================== 1. 检查格式版本 ====================

    if metadata.get("schema_version") != 1:
        raise ValueError("不支持的索引格式版本")

    # ==================== 2. 检查视觉词典 ====================

    if vocabulary.ndim != 2 or vocabulary.shape[1] != 128:
        raise ValueError("视觉词典形状必须为(K, 128)")

    if vocabulary.dtype != np.float32:
        raise ValueError("视觉词典必须为float32类型")

    if not np.isfinite(vocabulary).all():
        raise ValueError("视觉词典中存在非法数值")

    k = vocabulary.shape[0]

    if k <= 0:
        raise ValueError("视觉词典不能为空")

    # ==================== 3. 检查词频矩阵 ====================

    if counts.ndim != 2 or counts.shape[1] != k:
        raise ValueError("词频矩阵维度与视觉词典不一致")

    if not np.issubdtype(counts.dtype, np.integer):
        raise ValueError("词频矩阵必须为整数类型")

    if np.any(counts < 0):
        raise ValueError("词频矩阵不能包含负数")

    if counts.shape[0] != len(entries):
        raise ValueError("词频矩阵行数与图片清单不一致")

    if not entries:
        raise ValueError("索引中没有有效图片")

    # ==================== 4. 检查图片清单 ====================

    image_ids = [
        entry.image_id
        for entry in entries
    ]

    if len(set(image_ids)) != len(image_ids):
        raise ValueError("图库中存在重复图片ID")

    if image_ids != sorted(image_ids):
        raise ValueError("图片清单顺序不正确")

    for entry in entries:

        if entry.status != "ok":
            raise ValueError("索引中包含无效图片")

        if entry.num_features <= 0:
            raise ValueError("有效图片的特征数量必须大于0")

        if entry.image_id != entry.relative_path:
            raise ValueError("图片ID与相对路径不一致")

        if get_image_id(entry.relative_path) != entry.relative_path:
            raise ValueError("图片路径不符合项目相对路径约定")

    # ==================== 5. 检查每行词频总和 ====================

    expected_sums = np.array([
        entry.num_features
        for entry in entries
    ])

    actual_sums = counts.sum(axis=1)

    if not np.array_equal(
        expected_sums,
        actual_sums
    ):
        raise ValueError("词频总和与原始描述子数量不一致")

    # ==================== 6. 检查索引元数据 ====================

    config = metadata["config"]

    if config["vocabulary"]["size"] != k:
        raise ValueError("配置中的词典规模与实际词典不一致")

    if metadata["vocabulary_shape"] != list(vocabulary.shape):
        raise ValueError("元数据中的词典形状不一致")

    if metadata["counts_shape"] != list(counts.shape):
        raise ValueError("元数据中的词频矩阵形状不一致")

    if metadata["valid_images"] != len(entries):
        raise ValueError("元数据中的图库数量不一致")

    if metadata["total_descriptors"] != int(counts.sum()):
        raise ValueError("元数据中的描述子数量不一致")

    if (
        metadata["extraction_config"]
        != get_extraction_config(config)
    ):
        raise ValueError("索引的特征提取配置不一致")

    # ==================== 7. 检查缓存映射 ====================

    feature_cache = metadata["feature_cache"]

    if set(feature_cache) != set(image_ids):
        raise ValueError("特征缓存映射与图片清单不一致")

    scanned_image_ids = {log["image_id"] for log in metadata["build_logs"]}
    if set(metadata["source_hashes"]) != scanned_image_ids:
        raise ValueError("原图摘要记录与全部扫描清单不一致，请重新建库")

    if set(metadata["cache_file_hashes"]) != set(image_ids):
        raise ValueError("缓存摘要记录与图片清单不一致")

    for entry in entries:

        cache_path = feature_cache[entry.image_id]

        if get_image_id(cache_path) != cache_path:
            raise ValueError("缓存路径不是规范的项目相对路径")


# ==================== 原图与特征缓存检查 ====================

def validate_index_sources(index: GalleryIndex) -> None:
    """检查当前图库原图和特征缓存是否与建库时一致。"""

    metadata = index.metadata
    config = metadata["config"]

    if (
        metadata["feature_cache_version"]
        != FEATURE_CACHE_VERSION
    ):
        raise ValueError("特征缓存算法版本已变化，请重新建库")

    if metadata["opencv_version"] != cv2.__version__:
        raise ValueError("OpenCV版本已变化，请重新建库")

    # 根据建库日志获得上一次扫描的全部图片ID
    saved_image_ids = {
        log["image_id"]
        for log in metadata["build_logs"]
    }

    # 重新扫描图库，检查是否新增或删除了图片
    current_image_ids = {
        get_image_id(path)
        for path in scan_gallery(metadata["gallery_dir"])
    }

    if saved_image_ids != current_image_ids:
        raise ValueError("图库图片清单已变化，请重新建库")

    # 校验全部原图，而不仅是有效图片。无特征/损坏图被修复后也需重建。
    for image_id in saved_image_ids:
        try:
            actual_hash = get_file_hash(image_id)
        except OSError:
            actual_hash = None
        if actual_hash != metadata["source_hashes"][image_id]:
            raise ValueError(f"图库原图内容或可读状态已变化，请重新建库: {image_id}")

    for entry in index.entries:

        image_id = entry.image_id

        image_path = resolve_path(entry.relative_path)

        if not image_path.is_file():
            raise FileNotFoundError(
                f"图库原图不存在: {entry.relative_path}"
            )

        # 检查原图内容是否发生改变
        if (
            get_file_hash(image_path)
            != metadata["source_hashes"][image_id]
        ):
            raise ValueError(
                f"图库原图已修改，请重新建库: {image_id}"
            )

        cache_path = resolve_path(
            metadata["feature_cache"][image_id]
        )

        if not cache_path.is_file():
            raise FileNotFoundError(
                f"特征缓存不存在: {image_id}"
            )

        # 检查特征缓存内容是否发生改变
        if (
            get_file_hash(cache_path)
            != metadata["cache_file_hashes"][image_id]
        ):
            raise ValueError(
                f"特征缓存已变化，请重新建库: {image_id}"
            )

        # 检查特征缓存对应的JSON元数据
        metadata_path = cache_path.with_suffix(".json")

        if not metadata_path.is_file():
            raise FileNotFoundError(
                f"特征缓存元数据不存在: {image_id}"
            )

        with metadata_path.open(
            "r", encoding="utf-8"
        ) as f:
            cache_metadata = json.load(f)

        expected_metadata = {
            "image_id": image_id,
            "file_hash": metadata["source_hashes"][image_id],
            "extraction_config": get_extraction_config(config),
            "cache_version": FEATURE_CACHE_VERSION,
            "opencv_version": cv2.__version__
        }

        if cache_metadata != expected_metadata:
            raise ValueError(
                f"特征缓存元数据不一致: {image_id}"
            )


# ==================== 索引持久化 ====================

def save_index(
    index: GalleryIndex,
    output_dir: str | Path
) -> None:
    """保存完整图库索引。"""

    # 保存之前检查数据及原始文件是否一致
    validate_index(index)
    validate_index_sources(index)

    output_dir = resolve_path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # 定义各个输出文件路径
    vocabulary_path = output_dir / "vocabulary.npy"
    counts_path = output_dir / "gallery_counts.npy"
    gallery_path = output_dir / "gallery.csv"
    metadata_path = output_dir / "metadata.json"
    log_path = output_dir / "build_log.csv"

    # 先移除旧元数据
    # 避免保存中途失败后将新旧文件混合使用
    metadata_path.unlink(missing_ok=True)

    # ==================== 1. 保存视觉词典 ====================

    np.save(
        vocabulary_path,
        index.vocabulary,
        allow_pickle=False
    )

    # ==================== 2. 保存词频矩阵 ====================

    np.save(
        counts_path,
        index.counts,
        allow_pickle=False
    )

    # ==================== 3. 保存图片清单 ====================

    save_gallery_manifest(
        index.entries,
        gallery_path
    )

    # ==================== 4. 保存建库日志 ====================

    save_build_log(
        index.metadata["build_logs"],
        log_path
    )

    # ==================== 5. 计算文件摘要 ====================

    metadata = copy.deepcopy(index.metadata)

    # 建库日志已经保存为CSV，不在JSON中重复保存
    metadata.pop("build_logs", None)

    # 记录各个索引文件的内容摘要
    metadata["file_hashes"] = {
        "vocabulary.npy": get_file_hash(vocabulary_path),
        "gallery_counts.npy": get_file_hash(counts_path),
        "gallery.csv": get_file_hash(gallery_path),
        "build_log.csv": get_file_hash(log_path)
    }

    # ==================== 6. 最后保存元数据 ====================

    with metadata_path.open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            metadata,
            f,
            ensure_ascii=False,
            indent=4
        )

    print("\n完整图库索引保存成功")
    print("保存目录:", output_dir)


# ==================== 索引加载 ====================

def load_index(
    index_dir: str | Path
) -> GalleryIndex:
    """加载完整图库索引并检查配置一致性。"""

    index_dir = resolve_path(index_dir)

    # ==================== 1. 检查必要文件 ====================

    required_files = [
        "vocabulary.npy",
        "gallery_counts.npy",
        "gallery.csv",
        "metadata.json",
        "build_log.csv"
    ]

    for filename in required_files:

        file_path = index_dir / filename

        if not file_path.is_file():
            raise FileNotFoundError(
                f"索引文件缺失: {file_path}"
            )

    # ==================== 2. 加载元数据 ====================

    with (index_dir / "metadata.json").open(
        "r",
        encoding="utf-8"
    ) as f:

        metadata = json.load(f)

    if metadata.get("schema_version") != 1:
        raise ValueError("不支持的图库索引版本")

    # ==================== 3. 检查文件完整性 ====================

    file_hashes = metadata["file_hashes"]

    for filename in required_files:

        # metadata.json记录的是其他文件的摘要
        if filename == "metadata.json":
            continue

        actual_hash = get_file_hash(
            index_dir / filename
        )

        expected_hash = file_hashes[filename]

        if actual_hash != expected_hash:
            raise ValueError(
                f"索引文件已损坏或被修改: {filename}"
            )

    # ==================== 4. 加载数组 ====================

    vocabulary = np.load(
        index_dir / "vocabulary.npy",
        allow_pickle=False
    )

    gallery_counts = np.load(
        index_dir / "gallery_counts.npy",
        allow_pickle=False
    )

    # ==================== 5. 加载图片清单 ====================

    entries = []

    with (index_dir / "gallery.csv").open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        reader = csv.DictReader(f)

        for row in reader:

            entry = GalleryEntry(
                image_id=row["image_id"],
                relative_path=row["relative_path"],
                status=row["status"],
                num_features=int(row["num_features"])
            )

            entries.append(entry)

    # ==================== 6. 恢复建库日志 ====================

    build_logs = []

    with (index_dir / "build_log.csv").open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        reader = csv.DictReader(f)

        for row in reader:

            row["num_features"] = int(
                row["num_features"]
            )

            row["elapsed_ms"] = float(
                row["elapsed_ms"]
            )

            build_logs.append(row)

    metadata["build_logs"] = build_logs

    # ==================== 7. 恢复索引对象 ====================

    index = GalleryIndex(
        vocabulary=vocabulary,
        counts=gallery_counts,
        entries=entries,
        metadata=metadata
    )

    # 检查索引内部的数据一致性
    validate_index(index)

    # 检查图库原图及特征缓存是否发生变化
    validate_index_sources(index)

    print("\n图库索引加载成功")
    print("视觉词典形状:", index.vocabulary.shape)
    print("词频矩阵形状:", index.counts.shape)
    print("有效图库图片数:", len(index.entries))

    return index


# ==================== 外部配置一致性检查 ====================

def check_index_config(
    index: GalleryIndex,
    config: dict[str, Any]
) -> None:
    """检查当前运行配置是否与离线索引兼容。"""

    saved_config = index.metadata["config"]

    # 检查实际使用的特征提取参数
    if (
        get_extraction_config(config)
        != index.metadata["extraction_config"]
    ):
        raise ValueError(
            "当前特征提取配置与索引不一致，请重新建库"
        )

    # 检查词典训练参数
    if config["vocabulary"] != saved_config["vocabulary"]:
        raise ValueError(
            "当前词典配置与索引不一致，请重新建库"
        )
