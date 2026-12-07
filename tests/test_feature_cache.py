
"""A模块特征缓存与异常情况测试。"""

import json
import sys
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

# 获取项目根目录
ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from image_retrieval.features import (
    extract_features,
    save_features,
    load_features
)


def check_equal(before, after):
    """检查保存前后的特征信息是否完全一致。"""

    assert before.image_id == after.image_id

    assert before.relative_path == after.relative_path

    assert np.array_equal(
        before.keypoints, after.keypoints
    )

    assert np.array_equal(
        before.descriptors, after.descriptors
    )

    assert before.original_size == after.original_size

    assert before.processed_size == after.processed_size

    assert before.scale_x == after.scale_x

    assert before.scale_y == after.scale_y

    assert before.status == after.status

    assert before.message == after.message

    assert (
        before.extraction_config
        == after.extraction_config
    )


def main():

    # 加载项目公共配置
    with open(
        ROOT / "configs/default.json",
        encoding="utf-8"
    ) as f:
        config = json.load(f)

    # 使用之前测试成功的书封图片
    normal_path = ROOT / "tests/fixtures/book_cover.jpg"

    if not normal_path.is_file():
        raise FileNotFoundError("请先准备正常测试图片")

    # 异常测试数据不放入正式图库
    test_dir = ROOT / "results/A/raw/test_images"
    test_dir.mkdir(parents=True, exist_ok=True)

    # 缓存测试结果目录
    cache_dir = ROOT / "cache/features_test"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # 1. 自动生成纯白图片
    blank_path = test_dir / "blank.png"

    blank = np.full(
        (480, 640, 3),
        255,
        dtype=np.uint8
    )

    success, buffer = cv2.imencode(".png", blank)

    if not success:
        raise RuntimeError("纯白测试图片生成失败")

    buffer.tofile(str(blank_path))

    # 2. 生成一张无法解码的图片
    broken_path = test_dir / "broken.jpg"

    broken_path.write_bytes(
        b"This is not a valid image."
    )

    # 3. 复制正常图片，测试中文路径
    chinese_path = test_dir / "中文测试.jpg"

    shutil.copyfile(
        normal_path, chinese_path
    )

    # 4. 测试不存在的文件
    missing_path = test_dir / "missing.jpg"

    # 测试样例及其预期状态
    cases = [
        ("normal", normal_path, "ok"),
        ("blank", blank_path, "no_features"),
        ("broken", broken_path, "read_error"),
        ("chinese", chinese_path, "ok"),
        ("missing", missing_path, "read_error")
    ]

    passed = 0

    print("=" * 50)
    print("A模块特征缓存与异常情况测试")
    print("=" * 50)

    for name, path, expected_status in cases:

        # 记录特征提取耗时
        start = time.perf_counter()

        features = extract_features(path, config)

        extract_ms = (
            time.perf_counter() - start
        ) * 1000

        # 检查实际状态与预期状态
        assert features.status == expected_status, (
            f"{name}: 状态不符合预期"
        )

        # 检查公共数组格式
        assert features.keypoints.shape == (
            len(features.descriptors), 2
        )

        assert features.descriptors.shape[1] == 128

        assert features.keypoints.dtype == np.float32
        assert features.descriptors.dtype == np.float32

        if expected_status == "ok":
            assert len(features.keypoints) > 0
        else:
            assert len(features.keypoints) == 0

        # 保存当前图片的特征缓存
        cache_path = cache_dir / f"{name}.npz"

        save_features(features, cache_path)

        # 记录缓存加载耗时
        start = time.perf_counter()

        loaded = load_features(cache_path)

        load_ms = (
            time.perf_counter() - start
        ) * 1000

        # 检查缓存恢复后的全部字段
        check_equal(features, loaded)

        # 获取缓存文件大小
        cache_kb = cache_path.stat().st_size / 1024

        print(f"\n测试项目: {name}")
        print("预期状态:", expected_status)
        print("实际状态:", features.status)
        print("关键点数量:", len(features.keypoints))
        print("描述子形状:", features.descriptors.shape)
        print(f"特征提取耗时: {extract_ms:.3f} ms")
        print(f"缓存加载耗时: {load_ms:.3f} ms")
        print(f"缓存大小: {cache_kb:.2f} KiB")
        print("缓存一致性检查: PASS")

        passed += 1

    print("\n" + "=" * 50)
    print(f"测试通过: {passed}/{len(cases)}")
    print("=" * 50)


if __name__ == "__main__":
    main()
