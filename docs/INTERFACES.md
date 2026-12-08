# 公共接口与文件格式

本文件是A、B、C的交接契约。类型定义见`src/image_retrieval/contracts.py`；A完整索引和B检索、界面、Baseline已实现，C模块尚未合并。实际调用见[A模块交接说明](A_HANDOFF.md)和README。接口调整时同步更新代码、调用方和本说明。

## 1 数据流与责任

```text
图库 → A提取特征 → A训练词典 → A输出图库原始词频矩阵
                                  ↓
                             B建立TF-IDF模型
查询图 → A提取函数 → A词频编码函数 → B初排 → C几何验证和重排 → B界面
```

A的建库数据与B的检索模型分别保存。C可以直接用图对开发匹配，不必等待词典。主用SIFT浮点描述子与K-means；其他路线需三人协商后再替换。

## 2 特征对象与坐标 A交给B和C

`extract_features(image_path, config) -> FeatureSet`，config为完整配置字典。

| 字段 | 约定 |
| --- | --- |
| `image_id` | 稳定唯一字符串；建议使用项目内规范化相对路径，不使用扫描序号 |
| `relative_path` | 相对项目根目录，以 `/` 分隔；不写个人绝对路径 |
| `keypoints` | float32数组，`(N, 2)`，每行为 `(x, y)` |
| `descriptors` | SIFT为float32数组，`(N, 128)` |
| `original_size` | `(width, height)`，不是数组常用的高宽顺序 |
| `processed_size` | 实际提取特征的图像宽高 |
| `scale_x`、`scale_y` | 处理图宽高分别除以原图宽高 |
| `status` | `ok`、`no_features`或`read_error` |
| `message` | 失败或跳过原因；成功可为空 |
| `extraction_config` | 本次实际特征与预处理参数，缓存时一并保存 |

关键点属于**处理后的图片**坐标系。映射回原图：`original_x = x / scale_x`、`original_y = y / scale_y`。C在处理图上估计几何模型时，RANSAC阈值单位也为处理图像素；默认参数4.0仅为待验证起点。

无特征图返回 `(0, 2)` 和 `(0, 128)` 空数组；读取失败也使用空数组、尺寸 `(0, 0)`、缩放比例1和明确失败状态。调用方在失败状态下不能进行坐标变换。程序错误应明确抛出，不把所有异常都当作坏图吞掉。

## 3 词典与图库词频 A交给B

- `train_vocabulary(features, config)`：只使用有效图库描述子，输出 `(K, 128)` 词典；描述子样本数必须足以支持K个中心。
- `encode_counts(descriptors, vocabulary)`：按最近中心分配，输出长度K的非负整数词频向量；空描述子输出全零。向量总和等于编码的描述子数。
- `build_index(gallery_dir, config)`：按稳定路径顺序扫描，返回 `GalleryIndex`。
- `save_index()`及`load_index()`：保存并验证数组、清单、配置与格式版本。

`GalleryIndex.vocabulary`为 `(K, 128)`；`counts`为 `(G, K)`。`entries[i]`必须对应`counts[i]`。读取失败或无特征图片记录到构建日志，不进入可检索的G行，避免零分候选污染结果；因此传给B的entries只包含有效图片。

建议离线输出：

```text
cache/index/
  vocabulary.npy
  gallery_counts.npy
  gallery.csv              image_id,relative_path,status,num_features
  metadata.json            schema_version,config,feature_cache映射及构建信息
  build_log.csv            包含失败和跳过原因
cache/features/            每图一份特征缓存
```

数组保存时避免pickle对象。缓存命名可使用规范相对路径的稳定摘要，不能使用每次运行可能变化的Python内置hash。缩放、特征参数、图库内容或词典变化时必须检查旧缓存是否仍有效。

索引source_hashes覆盖全部扫描图片，包含无特征和读取失败的图片，文件无法读取时摘要为null；cache_file_hashes与feature_cache只覆盖有效图片。加载索引会检查全部原图是否变化，并校验有效图片的特征缓存NPZ、JSON及OpenCV版本。旧索引缺少被跳过图片的摘要时需重新建立。

## 4 查询与初排 B交给C

`build_retrieval_model(index, config)`输出IDF和归一化图库向量。B说明并固定TF、IDF平滑和归一化公式，IDF只从图库计算。模型保存时记录对应词典、图库行顺序和配置，加载时校验，避免误配另一份索引。

`search(query_path, index, model, config) -> SearchResult`。查询特征与编码复用A的函数，返回最多`retrieval.candidate_count`个候选。`Candidate`必须带有`image_id`、`relative_path`、`initial_score`、`initial_rank`，初排名次从1开始。分数不是概率。

`SearchResult.query_status`为新增可选字段，默认not_run，合法值为ok、no_features、read_error、not_run。B的词袋检索和Baseline明确填写状态；评测根据状态区分坏图、无特征和正常未命中，不解析提示文字。C重排时应保留输入的query_status以及原有计时，不把成功查询重置为not_run。已有前三个位置参数保持兼容。

排除查询图自身；相同分数用稳定规则打破并列，例如image_id。查询无特征时返回空候选与明确message，不对零向量进行除零归一化。候选不足时返回真实数量。

## 5 几何验证 C交给B

`verify_and_rerank(query_features, initial, index, config) -> SearchResult`：从索引元数据找到候选缓存；补充匹配数、内点数、内点率、验证状态和final_rank，保留initial_score与initial_rank。用于几何验证的查询特征可以由B或流程层调用A提取后传入，避免不必要的重复提取。

默认单应模型用于主要为平面的目标场景，不能据此宣称适用于全部三维物体。匹配不足、模型失败、有效内点不足时写明状态。通过验证者优先；组内按约定的内点数或内点率排序并记录规则；未通过者保留在其后并按初排顺序排列。关闭验证时保持初排顺序，final_rank与initial_rank一致。

可视化必须正确处理缩放坐标。重排函数保留B已有计时并增加验证耗时，不覆盖原始数据。

## 6 评测与计时

`evaluate(query_manifest, relevance_file, index_dir, config, output_dir)`输出逐查询结果、汇总指标、配置副本、设备与依赖版本。加载索引和模型不计入正常在线查询耗时，但必须单独记录。

在线总耗时包括查询特征提取、编码、初排和可选验证。不同方案使用同一台设备、同一查询集和同一统计范围。主要准确性评价针对有相关图库图的查询；无相关目标查询单独报告。

- Precision@5：前5名相关图片数除以5，返回不足5张也按5计并说明实际数量。
- Top-1命中率：第一名相关的查询数除以有效正查询数；正查询无结果计为未命中，不能直接删除。
- 数据坏图应单独报错和统计，修正后重跑，不静默改变实验样本数。

## 7 配置管理

`configs/default.json`是起始配置，不是已调优参数。路径以项目根目录解析；`max_image_side`只缩小大图，不默认放大小图。SIFT参数、抽样、K-means参数、匹配和重排规则实际实现后补充到配置与实验记录中。

当前框架不预设达到某一准确率，也不宣称完整复现参考论文。三人需共同阅读课程参考资料，再说明实现范围与简化。
