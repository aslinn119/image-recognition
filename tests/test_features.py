
"""测试A模块的单张图片特征提取。"""

import json
import sys
from pathlib import Path

import numpy as np
import cv2

# 获取项目根目录
ROOT = Path(__file__).resolve().parents[1]

# 使Python能够找到src下的项目模块
sys.path.insert(0, str(ROOT / "src"))

from image_retrieval.features import (
    extract_features,
    read_image,
    preprocess_image
)


def main():

    # 读取公共配置
    with open(
        ROOT / "configs" / "default.json",
        encoding="utf-8"
    ) as f:
        config = json.load(f)

    image_path = ROOT / "tests/fixtures/book_cover.jpg"

    # 提取图片特征
    features = extract_features(image_path, config)

    print("=" * 45)
    print("SIFT特征提取测试")
    print("=" * 45)

    print("图片ID:", features.image_id)
    print("图片路径:", features.relative_path)
    print("状态:", features.status)
    print("信息:", features.message)
    print("原图尺寸:", features.original_size)
    print("处理图尺寸:", features.processed_size)
    print("scale_x:", features.scale_x)
    print("scale_y:", features.scale_y)
    print("关键点数量:", len(features.keypoints))
    print("关键点形状:", features.keypoints.shape)
    print("描述子形状:", features.descriptors.shape)
    print("关键点类型:", features.keypoints.dtype)
    print("描述子类型:", features.descriptors.dtype)

    # 检查输出是否符合公共接口
    assert features.keypoints.shape == (
        len(features.descriptors), 2
    )

    assert features.descriptors.shape[1] == 128
    assert features.keypoints.dtype == np.float32
    assert features.descriptors.dtype == np.float32

    if features.status != "ok" or len(features.keypoints) == 0:
        raise AssertionError(
            f"正常样例未提取到特征: {features.status}; {features.message}"
        )

    # 查看前5个关键点的坐标
    print("\n前5个关键点:")
    print(features.keypoints[:5])

    # 查看第一个描述子的前16维
    print("\n第一个描述子的前16维:")
    print(features.descriptors[0, :16])

    # 重新获取处理后的彩色图像
    image = read_image(image_path)

    result = preprocess_image(
        image,
        config["features"]["max_image_side"]
    )

    visualization = result["image"].copy()

    # 在处理图上绘制所有关键点
    for x, y in features.keypoints:
        cv2.circle(
            visualization,
            (round(float(x)), round(float(y))),
            2,
            (0, 255, 0),
            1
        )

    # 保存可视化结果
    output_dir = ROOT / "results/A/raw"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "sift_keypoints.png"

    success, buffer = cv2.imencode(
        ".png", visualization
    )

    if not success:
        raise RuntimeError("关键点图片编码失败")

    buffer.tofile(str(output_path))

    print("\n关键点可视化已保存:", output_path)
    print("测试通过")


if __name__ == "__main__":
    main()
