# 第二阶段批量特征与缓存验证

## 已完成

批量扫描、稳定图片ID、SHA-256内容摘要、特征配置与版本校验、有效缓存复用、坏缓存重建、清单与日志输出。正常图进入有效清单，无特征图和读图失败仅记录到日志。

## 真实本地样例复测

| 图片 | 特征数 | 首轮来源 | 再次运行来源 |
| --- | ---: | --- | --- |
| data/gallery/book_01/01.jpg | 694 | extract | cache |
| data/gallery/book_01/02.jpg | 516 | extract | cache |
| data/gallery/book_01/03.jpg | 725 | extract | cache |

共3张有效图片、1935个特征，再次运行缓存命中3/3。运行命令为`python tests/test_batch_feature.py --gallery data/gallery`。照片在本地图库中，未强制上传到Git；仓库固定样例可独立完成默认功能检查。

复测环境OpenCV 4.10.0、NumPy 1.26.4。此次检查不以单次运行耗时宣称平均性能或算法检索准确率。

## 自动回归检查

第二阶段8项覆盖：真正复用且不重新提取、图片变化、特征参数变化、算法版本变化、缓存与JSON损坏、排序过滤与UTF-8清单、提取期间图片变化、空图库。加上第一阶段5项，共13项通过。

## 待完成

视觉词典训练、原始词频编码、完整GalleryIndex与保存加载。当前`build_index()`、`save_index()`、`load_index()`仍为待实现接口。
