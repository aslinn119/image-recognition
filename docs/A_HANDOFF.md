# A模块交接给B和C

A已实现特征提取、缓存、批量扫描、视觉词典、原始词频与完整索引保存加载。本说明为实际接口用法；检索排名、界面和几何验证仍由B、C实现。

## 获取代码与建立本地索引

在仓库根目录执行；有未提交改动时先保存自己的工作，再同步main。

```powershell
git pull origin main
python -m pip install -r requirements.txt
python scripts/build_gallery_index.py
python scripts/build_gallery_index.py --load-only
```

第一条Python命令使用`configs/default.json`和共享图库，构建、保存并重新加载验证`cache/index/`。第二条只加载校验已有索引。支持`--gallery`、`--output`和`--config`；自定义数据路径必须符合项目内相对路径约定。

建议B、C各自在自己的机器建库。源码和图库随Git同步，`cache/`不随Git提交。依赖清单当前尚未锁版本，如共享同一份生成索引，必须对齐建库时的OpenCV版本。

## 索引中有什么

| 内容 | 用途 |
| --- | --- |
| `index.vocabulary` | `(K,128)` float32视觉词典，查询图片使用同一份词典 |
| `index.counts` | `(G,K)`非负整数原始词频，不是TF-IDF |
| `index.entries[i]` | 严格对应词频矩阵第i行，含ID、路径、特征数量 |
| `index.metadata["config"]` | 建库时的完整配置 |
| `index.metadata["feature_cache"]` | 有效图片ID到特征缓存相对路径的映射 |
| `index.metadata["source_hashes"]` | 全部扫描图片的摘要，含未进入有效清单的图片 |

## B如何使用

项目安装后可导入以下接口，或在仓库`src`位于Python导入路径时使用。

```python
from image_retrieval.config import load_config
from image_retrieval.build_index import load_index, check_index_config
from image_retrieval.features import extract_features
from image_retrieval.vocabulary import encode_counts

config = load_config()
index = load_index("cache/index")
check_index_config(index, config)

# 替换为实际存在的独立查询图；当前特征接口要求图片位于项目内。
query = extract_features("data/queries/your_query.jpg", config)
if query.status == "ok":
    query_counts = encode_counts(query.descriptors, index.vocabulary)
    # B继续计算TF-IDF、相似度、排序；图库标签不能参与排序。
else:
    # 界面应展示提示，不拿空特征进行归一化。
    print(query.status, query.message)
```

把词频和词典视为同一份模型，不混用另一次训练的词典。使用索引前调用配置检查。B的检索模型保存时也应绑定对应索引。

## C如何读取局部特征

```python
from image_retrieval.build_index import load_index
from image_retrieval.features import load_features

index = load_index("cache/index")
entry = index.entries[0]  # 实际使用时换成B返回的候选ID
features = load_features(index.metadata["feature_cache"][entry.image_id])
# features.keypoints: N×2，属于processed_size坐标系
# features.descriptors: N×128 float32
```

查询图用同一配置提取特征。绘图时注意原图与处理图的尺寸，原图坐标等于处理图坐标分别除以scale_x、scale_y。

## 缓存和索引交接注意事项

仅复制`cache/index/`不能保证加载成功。当前加载会校验图库原图、全部扫描记录、对应`cache/features/`中的NPZ及JSON、参数、摘要和OpenCV版本。

如果直接共享生成文件，需一起提供相同相对路径的图库、索引、对应特征NPZ及JSON，并使用一致OpenCV版本。图库增删、内容修改、坏图修复或无特征图替换后，重新建库；旧版本未记录跳过图片摘要的索引也应重建。

## 验证命令

```powershell
python -m unittest discover -s tests -p "*regressions.py" -v
# 三个阶段脚本按以下顺序运行，词频测试会读取词典测试生成的文件
python tests/test_vocabulary.py
python tests/test_encode_counts.py
python tests/test_build_index.py
```

18项回归检查包含旧阶段13项与核心功能5项：单描述子单中心、固定输入顺序下训练复现、跳过图片未改变时加载、纯白图修复、坏图修复。真实图片的测试脚本用于功能验证，不据此报告检索准确率。
