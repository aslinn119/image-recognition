
"""A模块第三阶段：K-means视觉词典训练测试。"""

import json
import sys
import time

from pathlib import Path

import cv2
import numpy as np


# 获取项目根目录
ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from image_retrieval.build_index import (
    batch_extract_features
)

from image_retrieval.vocabulary import (
    train_vocabulary
)


def main():

    # 读取公共配置
    with open(
        ROOT / "configs/default.json",
        encoding="utf-8"
    ) as f:
        config = json.load(f)

    gallery_dir = ROOT / config["paths"]["gallery"]

    cache_dir = (
        ROOT / config["paths"]["cache"] / "features"
    )

    # 保存第三阶段实验结果
    output_dir = ROOT / "results/A/raw/stage3"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 60)
    print("A模块K-means视觉词典训练测试")
    print("=" * 60)

    # 第一步：加载图库特征
    start = time.perf_counter()

    features, entries, logs, cache_mapping = (
        batch_extract_features(
            gallery_dir,
            config,
            cache_dir
        )
    )

    feature_ms = (
        time.perf_counter() - start
    ) * 1000

    if not features:
        raise RuntimeError("图库没有有效特征")

    # 统计训练前的描述子总数
    total_descriptors = sum(
        len(feature.descriptors)
        for feature in features
    )

    max_per_image = config["vocabulary"][
        "max_descriptors_per_image"
    ]

    # 计算按当前规则实际参与抽样的描述子数量
    sampled_count = sum(
        min(len(feature.descriptors), max_per_image)
        for feature in features
    )

    print("\n有效图库图片数:", len(features))
    print("原始描述子总数:", total_descriptors)
    print("预计训练描述子数:", sampled_count)

    # 第二步：训练视觉词典
    start = time.perf_counter()

    vocabulary = train_vocabulary(
        features,
        config
    )

    training_ms = (
        time.perf_counter() - start
    ) * 1000

    k = config["vocabulary"]["size"]

    # 第三步：检查词典格式
    assert vocabulary.shape == (k, 128)

    assert vocabulary.dtype == np.float32

    assert np.isfinite(vocabulary).all()

    # 第四步：保存视觉词典
    vocabulary_path = (
        output_dir / "vocabulary.npy"
    )

    np.save(
        vocabulary_path,
        vocabulary,
        allow_pickle=False
    )

    # 第五步：重新加载词典
    loaded = np.load(
        vocabulary_path,
        allow_pickle=False
    )

    # 检查保存前后的词典是否完全一致
    assert np.array_equal(
        vocabulary,
        loaded
    )

    vocabulary_kb = (
        vocabulary_path.stat().st_size / 1024
    )

    # 第六步：保存训练结果和配置
    summary = {
        "gallery_images": len(logs),
        "valid_images": len(features),
        "total_descriptors": total_descriptors,
        "sampled_descriptors": sampled_count,
        "vocabulary_size": k,
        "descriptor_dim": 128,
        "vocabulary_shape": list(vocabulary.shape),
        "dtype": str(vocabulary.dtype),
        "feature_load_ms": round(feature_ms, 3),
        "training_ms": round(training_ms, 3),
        "vocabulary_size_kib": round(vocabulary_kb, 3),
        "cache_hits": sum(
            log["source"] == "cache"
            for log in logs
        ),
        "training_config": {
            "algorithm": "K-means",
            "initialization": "K-means++",
            "max_iterations": 100,
            "epsilon": 0.1,
            "attempts": 3,
            "random_seed": config["vocabulary"]["random_seed"]
        },
        "opencv_version": cv2.__version__,
        "numpy_version": np.__version__,
        "python_version": sys.version,
        "config": config,
        "training_image_ids": [
            entry.image_id for entry in entries
        ],
        "reload_check": "PASS"
    }

    with open(
        output_dir / "summary.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            summary,
            f,
            ensure_ascii=False,
            indent=4
        )

    print("\n" + "=" * 60)
    print("视觉词典训练实验结果")
    print("=" * 60)

    print("有效图片数量:", len(features))
    print("原始描述子数量:", total_descriptors)
    print("抽样描述子数量:", sampled_count)
    print("词典规模:", k)
    print("视觉词典形状:", vocabulary.shape)
    print("词典数据类型:", vocabulary.dtype)

    print(f"图库特征准备耗时: {feature_ms:.3f} ms")
    print(f"词典训练耗时: {training_ms:.3f} ms")
    print(f"词典文件大小: {vocabulary_kb:.3f} KiB")

    # 查看第一个视觉单词的前16维
    print("\n第一个视觉单词的前16维:")
    print(vocabulary[0, :16])

    print("\n词典形状检查: PASS")
    print("词典数据类型检查: PASS")
    print("词典数值有效性检查: PASS")
    print("词典保存与加载一致性检查: PASS")

    print("\n词典保存位置:", vocabulary_path)
    print("视觉词典训练测试通过")


if __name__ == "__main__":
    main()
