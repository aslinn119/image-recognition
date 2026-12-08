
"""A负责：描述子抽样、K-means词典和原始词频编码。"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from .contracts import FeatureSet


# SIFT描述子的固定维度
DESCRIPTOR_DIM = 128


# ==================== 描述子抽样 ====================

def sample_descriptors(
    features: list[FeatureSet],
    config: dict[str, Any]
) -> np.ndarray:
    """从图库各张图片中抽取描述子，作为词典训练样本。"""

    vocabulary_config = config["vocabulary"]

    # 读取每张图片的抽样上限和随机种子
    max_per_image = vocabulary_config["max_descriptors_per_image"]
    random_seed = vocabulary_config["random_seed"]

    if max_per_image <= 0:
        raise ValueError("每张图片的抽样数量必须大于0")

    # 创建随机数生成器，保证抽样过程可复现
    rng = np.random.default_rng(random_seed)

    # 存放每张图片抽样后的描述子
    sampled_list = []

    # 固定图片处理顺序
    sorted_features = sorted(
        features,
        key=lambda item: item.image_id
    )

    for feature in sorted_features:

        # 跳过读取失败和没有特征的图片
        if feature.status != "ok":
            continue

        descriptors = feature.descriptors

        # 检查描述子维度是否正确
        if (
            descriptors.ndim != 2
            or descriptors.shape[1] != DESCRIPTOR_DIM
        ):
            raise ValueError(
                f"描述子格式错误: {feature.image_id}"
            )

        num_descriptors = len(descriptors)

        if num_descriptors == 0:
            continue

        # 检查描述子中是否存在NaN或无穷大
        if not np.isfinite(descriptors).all():
            raise ValueError(
                f"描述子存在非法数值: {feature.image_id}"
            )

        # 特征数量超过上限时进行随机抽样
        if num_descriptors > max_per_image:

            indices = rng.choice(
                num_descriptors,
                size=max_per_image,
                replace=False
            )

            sampled = descriptors[indices]

        else:

            # 特征数量不足上限时，保留全部描述子
            sampled = descriptors

        sampled_list.append(sampled)

        print(
            f"{feature.image_id} | "
            f"原始特征={num_descriptors} | "
            f"抽样特征={len(sampled)}"
        )

    # 没有有效描述子时无法训练词典
    if not sampled_list:
        raise ValueError("没有有效描述子，无法训练视觉词典")

    # 将不同图片的描述子沿行方向拼接
    samples = np.concatenate(
        sampled_list,
        axis=0
    )

    # 转换为OpenCV K-means需要的连续float32数组
    samples = np.ascontiguousarray(
        samples,
        dtype=np.float32
    )

    print("\n参与训练的有效图片数:", len(sampled_list))
    print("训练描述子总数:", len(samples))
    print("训练样本矩阵形状:", samples.shape)

    return samples


# ==================== 视觉词典训练 ====================

def train_vocabulary(
    features: list[FeatureSet],
    config: dict[str, Any]
) -> np.ndarray:
    """仅使用图库描述子；固定种子；输出(K, 128)词典。"""

    vocabulary_config = config["vocabulary"]

    # K表示视觉词典中的视觉单词数量
    k = vocabulary_config["size"]
    random_seed = vocabulary_config["random_seed"]

    if k <= 0:
        raise ValueError("词典规模必须大于0")

    # 第一步：抽取训练描述子
    samples = sample_descriptors(
        features,
        config
    )

    # 训练样本数不能少于聚类中心数量
    if len(samples) < k:
        raise ValueError(
            f"训练样本数为{len(samples)}，"
            f"不足以训练{k}个聚类中心"
        )

    # 检查不同描述子的数量是否足够
    unique_count = len(
        np.unique(samples, axis=0)
    )

    if unique_count < k:
        raise ValueError(
            f"不同描述子数量仅为{unique_count}，"
            f"不足以训练{k}个不同的视觉单词"
        )

    # OpenCV会把单行输入按单维样本解释；唯一描述子本身就是唯一中心。
    if len(samples) == 1:
        print("仅有一个训练描述子，直接作为唯一视觉单词")
        return samples.copy()

    # 第二步：固定OpenCV的随机种子
    cv2.setRNGSeed(int(random_seed))

    # 第三步：设置K-means的停止条件
    criteria = (
        cv2.TERM_CRITERIA_EPS
        + cv2.TERM_CRITERIA_MAX_ITER,

        100,    # 最大迭代次数
        0.1     # 聚类中心变化的停止阈值
    )

    print("\n开始训练视觉词典")
    print("词典规模 K:", k)
    print("随机种子:", random_seed)

    # 第四步：执行K-means聚类
    compactness, labels, centers = cv2.kmeans(
        samples,
        k,
        None,
        criteria,
        3,  # 独立进行3次聚类，选择误差最小的结果
        cv2.KMEANS_PP_CENTERS
    )

    # 第五步：将聚类中心作为视觉词典
    vocabulary = np.ascontiguousarray(
        centers,
        dtype=np.float32
    )

    # 检查词典形状是否正确
    if vocabulary.shape != (k, DESCRIPTOR_DIM):
        raise RuntimeError("视觉词典形状不符合预期")

    if not np.isfinite(vocabulary).all():
        raise RuntimeError("视觉词典包含非法数值")

    # 统计每个聚类中心包含的训练样本数量
    cluster_counts = np.bincount(
        labels.reshape(-1),
        minlength=k
    )

    print("\n视觉词典训练完成")
    print("词典形状:", vocabulary.shape)
    print("词典数据类型:", vocabulary.dtype)
    print("聚类总误差:", round(compactness, 3))

    print(
        "平均聚类误差:",
        round(compactness / len(samples), 3)
    )

    print("非空聚类数:", np.count_nonzero(cluster_counts))
    print("最小聚类样本数:", cluster_counts.min())
    print("最大聚类样本数:", cluster_counts.max())

    return vocabulary


# ==================== 图像词频编码 ====================


def encode_counts(
    descriptors: np.ndarray,
    vocabulary: np.ndarray
) -> np.ndarray:
    """输出长度K的原始词频；TF-IDF由B实现。"""

    # ==================== 输入检查 ====================

    # 检查描述子格式是否为(N, 128)
    if (
        descriptors.ndim != 2
        or descriptors.shape[1] != DESCRIPTOR_DIM
    ):
        raise ValueError("描述子形状必须为(N, 128)")

    # 检查视觉词典格式是否为(K, 128)
    if (
        vocabulary.ndim != 2
        or vocabulary.shape[1] != DESCRIPTOR_DIM
    ):
        raise ValueError("视觉词典形状必须为(K, 128)")

    # 词典中的视觉单词数量
    k = vocabulary.shape[0]

    if k == 0:
        raise ValueError("视觉词典不能为空")

    # 检查输入数据是否包含非法数值
    if not np.isfinite(descriptors).all():
        raise ValueError("描述子包含非法数值")

    if not np.isfinite(vocabulary).all():
        raise ValueError("视觉词典包含非法数值")

    # 无特征图片返回长度为K的全零向量
    if len(descriptors) == 0:
        return np.zeros(k, dtype=np.int64)

    # ==================== 距离计算 ====================

    # 转换为float64，减少距离计算中的舍入误差
    X = np.asarray(descriptors, dtype=np.float64)
    V = np.asarray(vocabulary, dtype=np.float64)

    # 提前计算每个视觉单词的平方和
    # 形状：(K,)
    v_squared = np.sum(V ** 2, axis=1)

    # 初始化词频向量
    counts = np.zeros(k, dtype=np.int64)

    # 分批计算距离，避免描述子过多时占用大量内存
    batch_size = 512

    for start in range(0, len(X), batch_size):

        # 取出当前批次的描述子
        batch = X[start:start + batch_size]

        # 计算每个描述子的平方和
        # 形状：(当前批次大小, 1)
        x_squared = np.sum(
            batch ** 2,
            axis=1,
            keepdims=True
        )

        # 计算描述子到所有视觉单词的平方欧氏距离
        # ||x-v||^2 = ||x||^2 + ||v||^2 - 2*x*v
        distances = (
            x_squared
            + v_squared
            - 2 * (batch @ V.T)
        )

        # 消除浮点误差导致的微小负数
        np.maximum(
            distances, 0.0, out=distances
        )

        # ==================== 最近单词分配 ====================

        # 找到每个描述子距离最近的视觉单词
        labels = np.argmin(
            distances,
            axis=1
        )

        # ==================== 词频统计 ====================

        # 统计当前批次中每个视觉单词出现的次数
        batch_counts = np.bincount(
            labels,
            minlength=k
        )

        # 累加各批次词频
        counts += batch_counts

    # ==================== 输出检查 ====================

    # 每个描述子必须且只能被分配给一个视觉单词
    if counts.sum() != len(descriptors):
        raise RuntimeError("词频总数与描述子数量不一致")

    return counts
