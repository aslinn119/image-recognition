
"""A模块第四阶段：BoVW视觉单词分配与词频编码测试。"""

import json
import sys
import time
from pathlib import Path

import numpy as np


# 获取项目根目录
ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from image_retrieval.build_index import (
    batch_extract_features,
    save_gallery_manifest
)

from image_retrieval.vocabulary import encode_counts


def test_simple_example():
    """使用人工构造的数据验证词频计算是否正确。"""

    # 将二维示例扩展到128维
    # 除前两维外，其余维度均设置为0
    vocabulary = np.zeros(
        (3, 128),
        dtype=np.float32
    )

    vocabulary[:, :2] = [
        [1, 1],
        [5, 5],
        [9, 2]
    ]

    descriptors = np.zeros(
        (5, 128),
        dtype=np.float32
    )

    descriptors[:, :2] = [
        [2, 1],
        [1, 2],
        [5, 4],
        [8, 2],
        [6, 5]
    ]

    counts = encode_counts(
        descriptors,
        vocabulary
    )

    expected = np.array([2, 2, 1])

    print("人工样例预期词频:", expected)
    print("人工样例实际词频:", counts)

    assert np.array_equal(counts, expected)

    print("人工样例测试: PASS")


def test_empty_descriptors(vocabulary):
    """测试无特征图片是否返回全零向量。"""

    empty = np.empty(
        (0, 128),
        dtype=np.float32
    )

    counts = encode_counts(
        empty,
        vocabulary
    )

    assert counts.shape == (
        len(vocabulary),
    )

    assert counts.sum() == 0

    print("空描述子测试: PASS")


def test_invalid_descriptors(vocabulary):
    """测试错误维度的描述子是否被拒绝。"""

    invalid = np.zeros(
        (5, 64),
        dtype=np.float32
    )

    try:
        encode_counts(invalid, vocabulary)

    except ValueError:
        print("非法描述子维度测试: PASS")

    else:
        raise AssertionError("未能识别错误的描述子维度")


def test_reference(descriptors, vocabulary):
    """使用直接距离计算验证矩阵乘法编码结果。"""

    # 直接计算每个描述子到所有中心的距离
    # 仅用于小规模测试，不用于正式建库
    labels = []

    centers = vocabulary.astype(np.float64)

    for descriptor in descriptors:

        distances = np.sum(
            (centers - descriptor.astype(np.float64)) ** 2,
            axis=1
        )

        labels.append(np.argmin(distances))

    expected = np.bincount(
        labels,
        minlength=len(vocabulary)
    )

    actual = encode_counts(
        descriptors,
        vocabulary
    )

    assert np.array_equal(expected, actual)

    print("直接距离与矩阵计算一致性检查: PASS")


def main():

    print("=" * 60)
    print("A模块BoVW词频编码测试")
    print("=" * 60)

    # 第一部分：基础数学计算测试
    test_simple_example()

    # 读取公共配置
    with open(
        ROOT / "configs/default.json",
        encoding="utf-8"
    ) as f:
        config = json.load(f)

    # 加载第三阶段已经训练好的词典
    stage3_dir = ROOT / "results/A/raw/stage3"

    vocabulary_path = stage3_dir / "vocabulary.npy"

    vocabulary = np.load(
        vocabulary_path,
        allow_pickle=False
    )

    k = config["vocabulary"]["size"]

    assert vocabulary.shape == (k, 128)
    assert vocabulary.dtype == np.float32

    # 检查第三阶段的训练配置
    with open(
        stage3_dir / "summary.json",
        encoding="utf-8"
    ) as f:
        stage3_summary = json.load(f)

    old_config = stage3_summary["config"]

    assert old_config["features"] == config["features"], (
        "特征参数已经改变，请重新训练词典"
    )

    assert old_config["vocabulary"] == config["vocabulary"], (
        "词典参数已经改变，请重新训练词典"
    )

    print("\n视觉词典加载成功")
    print("视觉词典形状:", vocabulary.shape)

    test_empty_descriptors(vocabulary)

    test_invalid_descriptors(vocabulary)

    # 第二部分：处理真实图库
    gallery_dir = ROOT / config["paths"]["gallery"]

    features, entries, logs, cache_mapping = (
        batch_extract_features(
            gallery_dir,
            config
        )
    )

    if not features:
        raise RuntimeError("图库没有有效图片")

    # 本阶段实验使用第三阶段的同一批图库图片
    assert [
        entry.image_id for entry in entries
    ] == stage3_summary["training_image_ids"], (
        "图库清单已经改变，请确认是否需要重新训练词典"
    )

    # 验证距离计算的正确性
    test_reference(
        features[0].descriptors,
        vocabulary
    )

    # 保存每张图片的词频向量
    counts_list = []

    # 保存每张图片的实验数据
    encoding_logs = []

    print("\n开始图库词频编码")

    start_all = time.perf_counter()

    for feature in features:

        start = time.perf_counter()

        # 使用全部描述子进行编码，不进行抽样
        counts = encode_counts(
            feature.descriptors,
            vocabulary
        )

        elapsed_ms = (
            time.perf_counter() - start
        ) * 1000

        # 检查词频向量格式
        assert counts.shape == (k,)

        assert np.issubdtype(
            counts.dtype,
            np.integer
        )

        assert np.all(counts >= 0)

        assert counts.sum() == len(
            feature.descriptors
        )

        counts_list.append(counts)

        encoding_logs.append({
            "image_id": feature.image_id,
            "num_descriptors": len(
                feature.descriptors
            ),
            "count_sum": int(counts.sum()),
            "nonzero_words": int(
                np.count_nonzero(counts)
            ),
            "max_word_count": int(counts.max()),
            "encoding_ms": round(elapsed_ms, 3)
        })

        print("\n图片:", feature.image_id)
        print("原始描述子数:", len(feature.descriptors))
        print("词频向量形状:", counts.shape)
        print("词频总和:", counts.sum())
        print("非零视觉单词数:", np.count_nonzero(counts))
        print("前16维词频:", counts[:16])
        print(f"编码耗时: {elapsed_ms:.3f} ms")

    # 将所有图片的词频向量堆叠为矩阵
    gallery_counts = np.stack(
        counts_list,
        axis=0
    )

    total_ms = (
        time.perf_counter() - start_all
    ) * 1000

    # 验证词频矩阵与图库清单的对应关系
    assert gallery_counts.shape == (
        len(entries),
        k
    )

    expected_sums = np.array([
        entry.num_features for entry in entries
    ])

    assert np.array_equal(
        gallery_counts.sum(axis=1),
        expected_sums
    )

    # 第三部分：保存实验结果
    output_dir = ROOT / "results/A/raw/stage4"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # 保存图库原始词频矩阵
    counts_path = output_dir / "gallery_counts.npy"

    np.save(
        counts_path,
        gallery_counts,
        allow_pickle=False
    )

    # 保存编码所使用的同一份视觉词典
    np.save(
        output_dir / "vocabulary.npy",
        vocabulary,
        allow_pickle=False
    )

    # 保存与矩阵行顺序一致的图片清单
    save_gallery_manifest(
        entries,
        output_dir / "gallery.csv"
    )

    # 检查词频矩阵能否正确重新加载
    loaded = np.load(
        counts_path,
        allow_pickle=False
    )

    assert np.array_equal(
        loaded,
        gallery_counts
    )

    # 保存实验统计数据
    summary = {
        "gallery_images": len(entries),
        "vocabulary_size": k,
        "counts_shape": list(gallery_counts.shape),
        "counts_dtype": str(gallery_counts.dtype),
        "row_sums": gallery_counts.sum(
            axis=1
        ).tolist(),
        "total_counts": int(gallery_counts.sum()),
        "total_encoding_ms": round(
            sum(log["encoding_ms"] for log in encoding_logs),
            3
        ),
        "wall_time_ms": round(total_ms, 3),
        "counts_file_kib": round(
            counts_path.stat().st_size / 1024,
            3
        ),
        "encoding_logs": encoding_logs,
        "feature_cache": cache_mapping,
        "config": config,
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
    print("BoVW图库词频编码结果")
    print("=" * 60)

    print("图库图片数:", len(entries))
    print("视觉词典规模:", k)
    print("词频矩阵形状:", gallery_counts.shape)
    print("词频矩阵类型:", gallery_counts.dtype)
    print("各行词频总和:", gallery_counts.sum(axis=1))
    print("全部词频总和:", gallery_counts.sum())

    print(
        "总编码耗时:",
        summary["total_encoding_ms"],
        "ms"
    )

    print(
        "词频矩阵文件大小:",
        summary["counts_file_kib"],
        "KiB"
    )

    print("\n词频非负性检查: PASS")
    print("词频整数类型检查: PASS")
    print("描述子数量一致性检查: PASS")
    print("图库行顺序一致性检查: PASS")
    print("保存与加载一致性检查: PASS")

    print("\n实验结果保存至:", output_dir)
    print("BoVW词频编码测试全部通过")


if __name__ == "__main__":
    main()
