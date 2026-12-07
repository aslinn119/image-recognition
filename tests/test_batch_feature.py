
"""A模块第二阶段：批量特征提取及缓存复用测试。"""

import json
import argparse
import sys
import time

from pathlib import Path


# 项目根目录
ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from image_retrieval.build_index import (
    batch_extract_features,
    save_gallery_manifest,
    save_build_log,
    summarize_build
)


def main(argv=None):

    parser = argparse.ArgumentParser(description="批量特征提取功能检查")
    parser.add_argument("--gallery", default="tests/fixtures",
                        help="图库相对路径；默认使用随仓库提供的固定样例")
    args = parser.parse_args(argv)

    # 读取公共配置
    with open(
        ROOT / "configs/default.json",
        encoding="utf-8"
    ) as f:

        config = json.load(f)

    # 使用公共配置中的图库路径
    gallery_dir = ROOT / args.gallery
    print(f"测试图库: {gallery_dir}")
    if args.gallery == "tests/fixtures":
        print("使用固定功能样例；该结果不作为正式图库评测。")

    # 特征缓存目录
    cache_dir = (
        ROOT / config["paths"]["cache"] / "features"
    )

    # 实验结果保存目录
    output_dir = ROOT / "results/A/raw/stage2"

    output_dir.mkdir(
        parents=True, exist_ok=True
    )

    print("=" * 60)
    print("A模块批量特征提取测试")
    print("=" * 60)

    start = time.perf_counter()

    # 批量处理整个图库
    features, entries, logs, cache_mapping = (
        batch_extract_features(
            gallery_dir,
            config,
            cache_dir
        )
    )

    total_ms = (
        time.perf_counter() - start
    ) * 1000

    # 检查图库不是空的
    assert len(logs) > 0, "图库中没有图片"

    # 检查有效特征与图片清单是否对应
    assert len(features) == len(entries)
    assert len(entries) > 0, "图库中没有可用的有效特征图片"

    for feature, entry in zip(
        features, entries
    ):

        assert feature.image_id == entry.image_id

        assert entry.status == "ok"

        assert len(feature.descriptors) == entry.num_features

        assert feature.descriptors.shape[1] == 128

        assert entry.image_id in cache_mapping

        assert (
            ROOT / cache_mapping[entry.image_id]
        ).is_file()

    # 检查图片ID是否重复
    image_ids = [
        log["image_id"]
        for log in logs
    ]

    assert len(set(image_ids)) == len(image_ids)

    # 检查有效图片顺序
    entry_ids = [
        entry.image_id
        for entry in entries
    ]

    assert entry_ids == sorted(entry_ids)

    # 保存有效图片清单
    save_gallery_manifest(
        entries,
        output_dir / "gallery.csv"
    )

    # 保存所有图片的处理记录
    save_build_log(
        logs,
        output_dir / "build_log.csv"
    )

    # 保存图片ID与缓存路径映射
    with open(
        output_dir / "feature_cache.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            cache_mapping,
            f,
            ensure_ascii=False,
            indent=4
        )

    # 统计批量处理结果
    summary = summarize_build(logs)

    summary["wall_time_ms"] = round(total_ms, 3)

    # 保存实验统计信息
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
    print("批量特征提取结果")
    print("=" * 60)

    print("图库图片总数:", summary["total_images"])

    print("有效图片数量:", summary["valid_images"])

    print(
        "无特征图片数量:",
        summary["no_features_images"]
    )

    print(
        "读取失败数量:",
        summary["read_error_images"]
    )

    print("缓存命中数量:", summary["cache_hits"])

    print(
        "重新提取数量:",
        summary["extracted_images"]
    )

    print(
        "缓存命中率:",
        f'{summary["cache_hit_rate"]:.2%}'
    )

    print(
        "SIFT特征总数:",
        summary["total_features"]
    )

    print(
        "平均有效图片特征数:",
        summary["average_features"]
    )

    print(
        "批量处理总耗时:",
        f"{total_ms:.3f} ms"
    )

    print("\n图片ID唯一性检查: PASS")
    print("特征与图片清单一致性检查: PASS")
    print("图片顺序检查: PASS")
    print("缓存路径映射检查: PASS")

    print("\n实验结果保存至:", output_dir)
    print("批量特征提取测试通过")


if __name__ == "__main__":
    main()
