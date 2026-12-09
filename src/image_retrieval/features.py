"""A负责：图像读取、预处理、SIFT特征与特征缓存。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .contracts import FeatureSet


# 获取项目根目录
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def read_image(image_path: str | Path):
    """读取图片，支持中文路径。"""

    try:
        # 将图片文件读取为字节数组
        image_data = np.fromfile(
            str(image_path), dtype=np.uint8
        )
    except OSError:
        return None

    # 空文件无法进行图像解码
    if image_data.size == 0:
        return None

    # 解码图片，默认读取为BGR彩色图像
    try:
        image = cv2.imdecode(
            image_data, cv2.IMREAD_COLOR
        )
    except cv2.error:
        return None

    return image


def preprocess_image(image, max_image_side):
    """等比例缩放图片并转换为灰度图。"""

    # OpenCV图像的shape顺序为高、宽、通道
    original_h, original_w = image.shape[:2]

    # 只缩小大图，不放大小图
    scale = min(
        1.0,
        max_image_side / max(original_h, original_w)
    )

    new_w = max(1, round(original_w * scale))
    new_h = max(1, round(original_h * scale))

    if scale < 1.0:
        processed = cv2.resize(
            image,
            (new_w, new_h),
            interpolation=cv2.INTER_AREA
        )
    else:
        processed = image.copy()

    # SIFT使用灰度图提取特征
    gray = cv2.cvtColor(
        processed, cv2.COLOR_BGR2GRAY
    )

    return {
        "image": processed,
        "gray": gray,
        "original_size": (original_w, original_h),
        "processed_size": (new_w, new_h),

        # 按公共接口约定：处理图尺寸 / 原图尺寸
        "scale_x": new_w / original_w,
        "scale_y": new_h / original_h
    }


def extract_features(
    image_path: str | Path,
    config: dict[str, Any]
) -> FeatureSet:
    """返回处理图坐标系关键点；坏图与无特征图使用明确status。"""

    return _extract_features(image_path, config)


def _extract_features(image_path, config, gray_transform=None):
    # 统一读取完整配置字典中的features部分
    feature_config = config["features"]

    method = feature_config["method"]
    max_image_side = feature_config["max_image_side"]
    max_features = feature_config["max_features"]

    if method != "SIFT":
        raise ValueError(f"暂不支持特征类型: {method}")

    if max_image_side <= 0 or max_features < 0:
        raise ValueError("图像尺寸或特征数量参数不合法")

    # 记录本次实际使用的特征参数
    extraction_config = {
        "method": method,
        "max_image_side": max_image_side,
        "max_features": max_features,
        "nOctaveLayers": 3,
        "contrastThreshold": 0.04,
        "edgeThreshold": 10,
        "sigma": 1.6
    }

    # 相对路径统一以项目根目录为基准
    image_path = Path(image_path)

    if not image_path.is_absolute():
        image_path = PROJECT_ROOT / image_path

    image_path = image_path.resolve()

    # 使用项目内规范化相对路径作为唯一ID
    relative_path = image_path.relative_to(
        PROJECT_ROOT
    ).as_posix()

    image_id = relative_path

    # 读取原始图片
    image = read_image(image_path)

    # 图片不存在或损坏时返回空特征
    if image is None:
        return FeatureSet(
            image_id=image_id,
            relative_path=relative_path,
            keypoints=np.empty((0, 2), dtype=np.float32),
            descriptors=np.empty((0, 128), dtype=np.float32),
            original_size=(0, 0),
            processed_size=(0, 0),
            scale_x=1.0,
            scale_y=1.0,
            status="read_error",
            message="图片不存在或无法解码",
            extraction_config=extraction_config
        )

    # 图像预处理
    result = preprocess_image(
        image, max_image_side
    )

    if gray_transform is not None:
        result["gray"] = gray_transform(result["gray"])

    # 创建SIFT特征提取器
    sift = cv2.SIFT_create(
        nfeatures=max_features,
        nOctaveLayers=3,
        contrastThreshold=0.04,
        edgeThreshold=10,
        sigma=1.6
    )

    # 同时检测关键点并计算描述子
    keypoints, descriptors = sift.detectAndCompute(
        result["gray"], None
    )

    # 判断是否成功提取特征
    if descriptors is None or len(keypoints) == 0:

        points = np.empty((0, 2), dtype=np.float32)
        descriptors = np.empty((0, 128), dtype=np.float32)

        status = "no_features"
        message = "图片中未检测到有效SIFT特征"

    else:

        # 将OpenCV关键点对象转换为N×2坐标数组
        points = np.array(
            [kp.pt for kp in keypoints],
            dtype=np.float32
        ).reshape(-1, 2)

        descriptors = descriptors.astype(np.float32)

        status = "ok"
        message = ""

    # 按照公共数据结构返回结果
    return FeatureSet(
        image_id=image_id,
        relative_path=relative_path,
        keypoints=points,
        descriptors=descriptors,
        original_size=result["original_size"],
        processed_size=result["processed_size"],
        scale_x=result["scale_x"],
        scale_y=result["scale_y"],
        status=status,
        message=message,
        extraction_config=extraction_config
    )



def save_features(
    features: FeatureSet,
    output_path: str | Path
) -> None:
    """保存数组、尺寸、缩放比例、状态及特征配置。"""

    output_path = Path(output_path)

    # 相对路径统一以项目根目录为基准
    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path

    # 检查缓存文件格式
    if output_path.suffix.lower() != ".npz":
        raise ValueError("特征缓存必须使用.npz格式")

    # 如果缓存目录不存在，则自动创建
    output_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    # 将特征配置字典转换为JSON字符串
    config_json = json.dumps(
        features.extraction_config,
        ensure_ascii=False,
        sort_keys=True
    )

    # 将一张图片的所有特征信息保存到同一个文件
    # 使用文件句柄，避免NumPy为大写.NPZ路径额外追加.npz。
    with output_path.open("wb") as cache_file:
        _write_feature_cache(features, config_json, cache_file)


def _write_feature_cache(features: FeatureSet, config_json: str, cache_file) -> None:
    """写入已打开的文件；保持调用方指定的完整文件名。"""
    np.savez_compressed(
        cache_file,

        image_id=features.image_id,
        relative_path=features.relative_path,

        keypoints=features.keypoints,
        descriptors=features.descriptors,

        original_size=np.array(
            features.original_size,
            dtype=np.int32
        ),

        processed_size=np.array(
            features.processed_size,
            dtype=np.int32
        ),

        scale_x=features.scale_x,
        scale_y=features.scale_y,

        status=features.status,
        message=features.message,

        extraction_config=config_json,

        # 缓存格式版本
        schema_version=np.int32(1)
    )




def load_features(
    cache_path: str | Path
) -> FeatureSet:
    """从缓存文件中重新加载图片特征。"""

    cache_path = Path(cache_path)

    # 相对路径统一以项目根目录为基准
    if not cache_path.is_absolute():
        cache_path = PROJECT_ROOT / cache_path

    # 检查缓存文件是否存在
    if not cache_path.is_file():
        raise FileNotFoundError(
            f"特征缓存不存在: {cache_path}"
        )

    # 禁止加载pickle对象
    with np.load(
        cache_path, allow_pickle=False
    ) as data:

        # 检查缓存格式版本
        version = int(
            data["schema_version"].item()
        )

        if version != 1:
            raise ValueError(
                f"不支持的缓存版本: {version}"
            )

        # 读取关键点与描述子数组
        keypoints = data["keypoints"]
        descriptors = data["descriptors"]

        # 检查关键点的形状和数据类型
        if (
            keypoints.ndim != 2
            or keypoints.shape[1] != 2
            or keypoints.dtype != np.float32
        ):
            raise ValueError("缓存关键点格式错误")

        # 检查SIFT描述子格式
        if (
            descriptors.ndim != 2
            or descriptors.shape[1] != 128
            or descriptors.dtype != np.float32
        ):
            raise ValueError("缓存描述子格式错误")

        # 关键点和描述子必须一一对应
        if len(keypoints) != len(descriptors):
            raise ValueError(
                "关键点与描述子数量不一致"
            )

        # 检查特征状态
        status = str(data["status"].item())

        if status not in (
            "ok", "no_features", "read_error"
        ):
            raise ValueError("未知的特征状态")

        if status == "ok" and len(keypoints) == 0:
            raise ValueError("成功状态下特征不能为空")

        if status != "ok" and len(keypoints) != 0:
            raise ValueError("失败状态下特征必须为空")

        # 将JSON字符串还原为配置字典
        extraction_config = json.loads(
            str(data["extraction_config"].item())
        )

        # 恢复公共数据结构
        features = FeatureSet(
            image_id=str(data["image_id"].item()),

            relative_path=str(
                data["relative_path"].item()
            ),

            keypoints=keypoints,
            descriptors=descriptors,

            original_size=tuple(
                int(v) for v in data["original_size"]
            ),

            processed_size=tuple(
                int(v) for v in data["processed_size"]
            ),

            scale_x=float(data["scale_x"].item()),
            scale_y=float(data["scale_y"].item()),

            status=status,

            message=str(data["message"].item()),

            extraction_config=extraction_config
        )

    return features


