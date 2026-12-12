# A、C 统一口径复测

使用 A 的三份词典配置、120 张图库、36 张正式查询和相关性标注。每个词典规模只建一次索引，两套性能配置共用该索引。每次取 20 个候选，统计 Top-1 和 Precision@5。分类和重排均沿用 A 的验证规则。双向匹配与弱匹配增强在本实验中关闭。

baseline 沿用 A 的配置。tuned 采用 4 个验证工作线程、最多 8 个 OpenCV 线程、上限 120 张的图库特征缓存。每次评测开始时清空应用特征缓存，按原查询清单连续检索。两轮交换 baseline 和 tuned 的执行先后。mode=off/on 在两个配置中都表示几何验证关闭/开启。在线耗时沿用公共评测器定义，模型加载另计；两轮使用相同的 36 张查询。

| 词典规模 | 初排 Top-1 | 初排 P@5 | 验证后 Top-1 | 验证后 P@5 | 基线在线耗时 ms | 调优在线耗时 ms | 耗时降幅 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 94.44% | 87.22% | 100.00% | 99.44% | 266.2 | 145.1 | 45.5% |
| 256 | 100.00% | 91.67% | 100.00% | 100.00% | 266.1 | 148.7 | 44.1% |
| 512 | 97.22% | 93.33% | 100.00% | 100.00% | 267.1 | 156.2 | 41.5% |

本次运行逐查询核对两套性能配置下全部 20 个位置的图片、验证状态、匹配数、内点数。comparison.csv 的 matches_archived_rankings 同时记录各次运行与 A 已发布排名在这些字段上是否完全一致。历史性能数字可在 results/A 查看，表内的耗时降幅仅使用本机配对复测。

各 run 目录均由项目公共 evaluate() 导出 queries.csv、rankings.csv、summary.json、config.json、environment.json。queries.csv 的 precision_at_5 是 0 至 1 的比例。每组每轮的分母为 36 张查询、180 个前五位置。

在项目根目录安装项目依赖后，先分别用 configs/experiments/k128.json、k256.json、k512.json 运行 scripts/build_gallery_index.py --config，再执行以下命令。

    python scripts/compare_ac_aligned.py results/C/aligned-retest
