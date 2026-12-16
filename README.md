# 图像检索系统

三人计算机视觉课程设计：输入查询图片，从图库中检索包含**同一个具体目标**的其他图片，并在界面展示结果。

仓库地址：<https://github.com/aslinn119/image-recognition>

**当前进度：** 建库、TF-IDF 检索、几何验证和公共评测均已集成。按需验证可运行 `python -m streamlit run scripts/adaptive_app.py`，详见[复测记录](results/C/adaptive/README.md)。

## 先看这里 每个人往哪里交

| 成员 | 主要代码位置 | 自己的实验 | 报告与讲解材料 |
| --- | --- | --- | --- |
| **A 特征与建库** | `src/image_retrieval/features.py`、`vocabulary.py`、`build_index.py` | `results/A/`；运行数据放其下 `raw/` | `docs/report/A/`、`slides/A/` |
| **B 检索与系统** | `src/image_retrieval/retrieval.py`、`app.py` | `results/B/`；运行数据放其下 `raw/` | `docs/report/B/`、`slides/B/` |
| **C 验证与评测** | `src/image_retrieval/verification.py`、`evaluate.py` | `results/C/`；运行数据放其下 `raw/` | `docs/report/C/`、`slides/C/` |

- **三个人收集的图库图片**：本地 `data/gallery/<target_id>/`；独立查询图片：`data/queries/`。图库和查询图片可以正常提交到GitHub，组员通过拉取同步；生成的大文件仍不进入Git。
- **数据清单与相关性标注**：`data/annotations/`，参考已有的 `*.example.csv`。清单和标注随图片一起提交，不把个人电脑绝对路径写入文件。
- **自动生成的特征、词典、索引**：本地 `cache/`，默认不进入 Git。
- **实验汇总表、配置与分析**：各自 `results/A/`、`results/B/`、`results/C/`；原始大量输出放对应 `raw/`，通过共享下载方式交接。
- **最终合并报告**：`docs/report/final/`；最终 PPT：`slides/final/`；视频脚本与下载地址：`video/`；最终提交压缩包：本地 `release/`。
- **公共接口**：`src/image_retrieval/contracts.py`；**统一配置**：`configs/default.json`。修改前通知调用你模块的组员。

每个人既写代码，也做自己模块的实验、报告与PPT。不要把全部文档和实验留给C，也不要让B负责修复所有人的算法。

## 项目目录

```text
image-recognition/
├── README.md                    项目入口与提交位置
├── CONTRIBUTING.md              分支 提交 文件交接约定
├── pyproject.toml               Python项目与依赖声明
├── requirements.txt             安装入口
├── main.py                      开发期入口 目前仅支持框架检查
├── configs/default.json         共用参数与相对路径
├── src/image_retrieval/
│   ├── contracts.py             共用数据结构 先约定再编码
│   ├── config.py                配置读取与路径解析 已可用
│   ├── cli.py                   框架检查 已可用
│   ├── features.py              A 特征提取与缓存
│   ├── vocabulary.py            A 词典训练与词频编码
│   ├── build_index.py           A 离线建库与加载
│   ├── retrieval.py             B TF-IDF与候选排序
│   ├── app.py                   B 界面与流程集成
│   ├── verification.py          C 几何验证 重排 可视化
│   └── evaluate.py              C 评测入口与汇总
├── data/
│   ├── gallery/                 共享图库 图片随Git提交
│   ├── queries/                 独立查询图 图片随Git提交
│   └── annotations/             清单与标注 可提交CSV
├── cache/                       本地生成的特征与索引
├── results/{A,B,C}/             各自实验配置 汇总表 分析
├── docs/
│   ├── TASKS.md                 三人任务清单与联调节点
│   ├── INTERFACES.md            数组形状 坐标 文件格式契约
│   ├── PROGRESS.md              每日进度与交接记录
│   └── report/{A,B,C,final}/    分章节报告与合并稿
├── slides/{A,B,C,final}/        分模块PPT与合并稿
├── video/                       脚本 字幕 下载地址
└── release/                     本地最终提交包 不进入Git
```

## 开始开发

建议三人统一使用 Python 3.11。在项目根目录执行：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py --check
```

如果 PowerShell 无法激活虚拟环境，可以直接使用 `.\.venv\Scripts\python.exe` 运行安装与检查命令，无须修改系统策略。依赖安装完成后，也可以运行 `image-retrieval --check`。

**框架检查仅检查目录、配置和模块导入，不表示算法已实现。** `main.py` 尚不支持建库、查询或打开界面；对应命令由模块负责人实现后更新本说明。

不安装第三方依赖也可以先运行 `python main.py --check` 检查框架；实际算法开发需要安装依赖。当前依赖范围尚未锁定，首次联调通过后再记录三人实际验证过的版本。

## 三个人现在分别做什么

### A第一阶段的复跑方法

固定样例已提交在`tests/fixtures/book_cover.jpg`。克隆并安装依赖后，无须先下载正式图库，直接运行：

```powershell
python tests/test_features.py
python tests/test_feature_cache.py
python -m unittest discover -s tests -p "test_stage1_regressions.py" -v
```

第一条生成关键点可视化，第二条检查正常、白图、坏图、中文路径和缺失图片五种情况及缓存一致性，第三条检查回归问题。输出图片和临时缓存保存在Git忽略目录。正常样例读取失败或没有特征时，测试会以失败状态结束。

样例照片用于功能验证；正式图库放`data/gallery/`，查询图放`data/queries/`，通过GitHub同步。该固定样例不作为独立评测查询。`features.py`为已实现模块，其他阶段仍按任务清单推进。

### A第二阶段的复跑方法

```powershell
# 使用随仓库提供的固定样例，不依赖本地图库
python tests/test_batch_feature.py
# 使用自己已准备好的真实图库；连续运行两次检查复用
python tests/test_batch_feature.py --gallery data/gallery
python tests/test_batch_feature.py --gallery data/gallery
# 第一、二阶段共13项自动回归检查
python -m unittest discover -s tests -p "test_stage*_regressions.py" -v
```

测试脚本在`results/A/raw/stage2/`生成`gallery.csv`、`build_log.csv`、`feature_cache.json`和`summary.json`；特征缓存保存在`cache/features/`。这些是本地生成文件，默认不随Git上传，C需要缓存和映射时另行共享。默认样例仅做功能验证，使用真实图库才记录相应实验结果。

批量处理入口为`batch_extract_features()`，其四项返回值依次是有效特征、有效清单、全部处理日志、图片ID到缓存相对路径的映射。完整索引使用`build_index()`、`save_index()`和`load_index()`。

### A核心功能的建库与加载

```powershell
python scripts/build_gallery_index.py
python scripts/build_gallery_index.py --load-only
python -m unittest discover -s tests -p "*regressions.py" -v
```

先按当前配置在本机建立`cache/index/`，再加载检查；缓存默认不进Git。B的查询编码和C的特征读取示例、需要共享的生成文件及版本限制见[交接说明](docs/A_HANDOFF.md)。

**A接下来**：配合B、C联调、扩大多目标图库，开展参数实验并完善报告。你输出的是**原始词频**，TF-IDF由B实现。

**B先开始**：按 `contracts.py` 的结构准备小样例，开发TF-IDF、排序和界面；先用明确标为开发样例的数据接通显示，随后替换为A的真实输出。初排候选列表交给C，C返回重排结果。界面方案由B实现时确定，并更新依赖。

**C先开始**：直接用一对真实图片开发匹配与几何验证，无须等待完整词典；随后接入候选列表，编写评测入口。其他两人各自提供实验结果，C负责统一口径与汇总。

## B模块的启动与对比实验

在项目根目录安装更新后的依赖，再建库和启动界面：

```powershell
python -m pip install -r requirements.txt
python scripts/build_gallery_index.py
python -m streamlit run src/image_retrieval/app.py
```

浏览器打开终端显示的本地地址，点击“加载索引”，上传图片并开始检索。支持Top-K、耗时、查询关键点、初排与重排结果展示。默认几何验证尚未接通时会明确提示，不会伪造验证结果。界面在Streamlit 1.58.0环境复测通过。

准备真实的`data/annotations/gallery.csv`、`queries.csv`和`qrels.csv`后，运行B的对比实验：

```powershell
python -m image_retrieval.baseline
python -m unittest discover -s tests -p "*regressions.py" -v
```

对比表写入`results/B/comparison_summary.csv`，逐查询结果写入`results/B/raw/`，配置和环境写入`results/B/run_config.json`。正式标注需按实际图片填写，不能直接用示例CSV。缺失或坏查询图单独记录为read_error，提示修复后重跑；合法但无特征的正查询按未命中统计。Baseline的缓存使用A的内容摘要与配置校验，修改原图后会重建。

本次26项回归检查包括A的18项和B新增8项；验证了缓存更新、坏图修复、两种检索的缺失查询处理、界面加载失败状态清理、模型保存加载和排除查询自身。

模块的函数签名已经留好，详细约定见 [接口说明](docs/INTERFACES.md)，验收条件见 [任务清单](docs/TASKS.md)。

## 每次交付至少带什么

1. 提交到自己负责的代码或材料目录，不要上传整个个人项目副本。
2. 在 `docs/PROGRESS.md` 写清完成项、调用方式、输入输出、已知问题和接收人。
3. 涉及算法参数时保存配置；涉及实验时保存真实指标、设备信息和可复现步骤。
4. 提交前运行 `python main.py --check`；模块实现后再运行自己的真实样例。
5. 通过分支和Pull Request交给组员检查；不要直接覆盖公共文件。

完整操作见 [协作约定](CONTRIBUTING.md)。报告、PPT和视频的责任分配见 [报告说明](docs/report/README.md)、[PPT说明](slides/README.md)、[视频说明](video/README.md)。

## 数据与最终提交

图库和查询图片随仓库共享。添加图片后执行以下命令，组员再运行`git pull origin main`即可获得相同目录下的图片：

```powershell
git add data/gallery data/queries data/annotations
git commit -m "data: update gallery queries and annotations"
git push origin main
```

图片不需要`-f`。缓存、原始大批量实验输出、视频和最终ZIP仍被`.gitignore`排除；需要共享时另行提供下载位置、版本和获取方法。不得提交账号、令牌或私人访问凭据。

课程要求包含不少于6000字的Word报告、源码、PPT和展示视频，讲解约10分钟。资料原定截止时间为 **2026年12月6日24:00**；若老师没有延期，应优先跑通系统和完成材料。当前框架本身不构成完成课程任务，也不代表已复现参考论文。

### 成员 C 的增强检索（可选）

加载图库后，在侧栏开启“几何验证”“增强检索”和“双向匹配”，上传查询图并开始检索。普通模式保持原设置。增强模式用 4 个线程验证候选并缓存图库特征。没有可靠匹配时会折叠展示候选，仍可展开核对。详见[复测方法与限制](results/C/robust/README.md)。

正式 120 张图库演示可在项目根目录运行 `python -m streamlit run scripts/formal_app.py`，首次使用请重建索引，已有对应索引可直接加载。[正式图库性能复测](results/C/formal/README.md)

## 5000 张图库扩展与词典训练实验

- [图库规模扩展](results/scale5000/) 固定原图库训练的词典，比较 120 至 5000 张的检索质量与耗时。
- [联合训练对照](results/joint256/) 固定 5000 张图库，对比用 120 张和 5000 张训练的两套 256 词词典。
- [数据来源及运行步骤](scripts/scale5000/) 可直接执行 `python scripts/scale5000/audit.py` 核对排名与指标，无须下载干扰图。

## 公共 mAP 和倒排检索

[实验对照与复现步骤](results/map_inverted/)包含 A、B、C 的逐查询 AP、汇总 mAP 和五档图库的索引性能。默认全库扫描。可通过 `configs/experiments/k256_inverted.json` 使用倒排检索。

## 可选的深度检索

在常规界面打开几何验证并勾选“深度检索”，即可在当前图库内按需补验，最多 400 张。默认关闭。详见[成员 C 的 5,000 张图库实验、mAP 与计算代价](results/C/deep5000/)。
