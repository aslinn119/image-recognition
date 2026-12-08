
"""A模块第五阶段：完整离线建库与索引加载测试。"""

import json
import sys
import time
import copy
import shutil

from pathlib import Path

import numpy as np


# 获取项目根目录
ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from image_retrieval.build_index import (
    build_index,
    save_index,
    load_index,
    check_index_config
)

from image_retrieval.features import (
    extract_features,
    load_features
)

from image_retrieval.vocabulary import encode_counts


def check_equal(before, after):
    """检查保存前后的核心索引数据是否一致。"""

    assert np.array_equal(
        before.vocabulary,
        after.vocabulary
    )

    assert np.array_equal(
        before.counts,
        after.counts
    )

    assert before.entries == after.entries

    assert (
        before.metadata["config"]
        == after.metadata["config"]
    )

    assert (
        before.metadata["feature_cache"]
        == after.metadata["feature_cache"]
    )

    assert (
        before.metadata["source_hashes"]
        == after.metadata["source_hashes"]
    )


def test_config(index, config):
    """检查不兼容的特征配置能否被拒绝。"""

    modified = copy.deepcopy(config)

    modified["features"]["max_image_side"] += 1

    try:
        check_index_config(index, modified)

    except ValueError:
        print("特征配置不一致检测: PASS")

    else:
        raise AssertionError("未检测到特征配置变化")


def test_corrupted_index(index_dir):
    """测试被修改的索引能否被正确拒绝。"""

    # 使用独立测试目录，不破坏正式索引
    test_dir = ROOT / "results/A/raw/stage5/corrupted_index"

    if test_dir.exists():
        shutil.rmtree(test_dir)

    shutil.copytree(
        index_dir,
        test_dir
    )

    try:

        # 修改测试副本中的词频矩阵
        counts_path = test_dir / "gallery_counts.npy"

        counts = np.load(
            counts_path,
            allow_pickle=False
        )

        counts[0, 0] += 1

        np.save(
            counts_path,
            counts,
            allow_pickle=False
        )

        try:
            load_index(test_dir)

        except ValueError as e:

            assert "gallery_counts.npy" in str(e)

            print("索引损坏检测: PASS")
            print("异常信息:", e)

        else:
            raise AssertionError("未能检测到被修改的索引")

    finally:

        # 删除专门用于测试的损坏索引副本
        shutil.rmtree(test_dir)


def main():

    print("=" * 60)
    print("A模块完整离线建库测试")
    print("=" * 60)

    # 加载公共配置
    with open(
        ROOT / "configs/default.json",
        encoding="utf-8"
    ) as f:

        config = json.load(f)

    gallery_dir = ROOT / config["paths"]["gallery"]

    index_dir = (
        ROOT / config["paths"]["cache"] / "index"
    )

    output_dir = ROOT / "results/A/raw/stage5"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # ==================== 1. 完整离线建库 ====================

    start = time.perf_counter()

    index = build_index(
        gallery_dir,
        config
    )

    build_ms = (
        time.perf_counter() - start
    ) * 1000

    # ==================== 2. 保存索引 ====================

    start = time.perf_counter()

    save_index(index, index_dir)

    save_ms = (
        time.perf_counter() - start
    ) * 1000

    # ==================== 3. 重新加载索引 ====================

    start = time.perf_counter()

    loaded = load_index(index_dir)

    load_ms = (
        time.perf_counter() - start
    ) * 1000

    # 检查保存前后数据是否一致
    check_equal(index, loaded)

    check_index_config(loaded, config)

    print("\n索引保存与加载一致性检查: PASS")

    # ==================== 4. 模拟B模块调用 ====================

    # 先用第一张图库图片验证查询编码接口
    # 注意：这是功能测试，不是正式检索准确率实验
    query_path = ROOT / loaded.entries[0].relative_path

    query_features = extract_features(
        query_path,
        config
    )

    assert query_features.status == "ok"

    query_counts = encode_counts(
        query_features.descriptors,
        loaded.vocabulary
    )

    assert query_counts.shape == (
        len(loaded.vocabulary),
    )

    assert np.array_equal(
        query_counts,
        loaded.counts[0]
    )

    print("\nB模块接口模拟调用: PASS")
    print("查询词频形状:", query_counts.shape)
    print("查询词频总和:", query_counts.sum())

    # ==================== 5. 模拟C模块调用 ====================

    for entry in loaded.entries:

        cache_path = loaded.metadata[
            "feature_cache"
        ][entry.image_id]

        feature = load_features(cache_path)

        assert feature.status == "ok"

        assert feature.image_id == entry.image_id

        assert len(feature.descriptors) == entry.num_features

    print("\nC模块缓存接口模拟调用: PASS")

    # ==================== 6. 异常情况测试 ====================

    test_config(loaded, config)

    test_corrupted_index(index_dir)

    # ==================== 7. 保存实验结果 ====================

    index_size_kib = sum(
        path.stat().st_size
        for path in index_dir.iterdir()
        if path.is_file()
    ) / 1024

    summary = {
        "gallery_images": len(loaded.entries),
        "vocabulary_shape": list(
            loaded.vocabulary.shape
        ),
        "counts_shape": list(loaded.counts.shape),
        "row_sums": loaded.counts.sum(axis=1).tolist(),
        "total_descriptors": int(loaded.counts.sum()),
        "build_ms": round(build_ms, 3),
        "save_ms": round(save_ms, 3),
        "load_ms": round(load_ms, 3),
        "index_size_kib": round(index_size_kib, 3),
        "build_timings_ms": loaded.metadata["timings_ms"],
        "build_summary": loaded.metadata["build_summary"],
        "config": config,
        "reload_check": "PASS",
        "query_encoding_check": "PASS",
        "feature_cache_check": "PASS",
        "config_mismatch_check": "PASS",
        "corrupted_index_check": "PASS"
    }

    with (output_dir / "summary.json").open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            summary,
            f,
            ensure_ascii=False,
            indent=4
        )

    # ==================== 8. 输出最终结果 ====================

    print("\n" + "=" * 60)
    print("完整离线建库测试结果")
    print("=" * 60)

    print("图库图片数:", len(loaded.entries))
    print("视觉词典形状:", loaded.vocabulary.shape)
    print("图库词频矩阵形状:", loaded.counts.shape)
    print("各行词频总和:", loaded.counts.sum(axis=1))
    print("全部描述子数量:", loaded.counts.sum())

    print(f"完整建库耗时: {build_ms:.3f} ms")
    print(f"索引保存耗时: {save_ms:.3f} ms")
    print(f"索引加载耗时: {load_ms:.3f} ms")
    print(f"索引文件大小: {index_size_kib:.3f} KiB")

    print("\n索引保存与加载检查: PASS")
    print("B模块查询编码接口检查: PASS")
    print("C模块特征缓存接口检查: PASS")
    print("配置不一致检测: PASS")
    print("索引损坏检测: PASS")

    print("\n实验结果保存至:", output_dir)
    print("A模块完整离线建库测试全部通过")


if __name__ == "__main__":
    main()
