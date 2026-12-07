# 每日进度与交接

仅记录真实完成的工作。代码、数据、实验和材料都计入贡献；待实现内容写在下一步中。

## 记录模板

复制下列模板添加自己的记录，保留其他人的记录。日期填实际日期，内容使用真实文件路径和运行命令。

```text
日期：YYYY-MM-DD
成员：A / B / C
分支：
本次完成：
修改文件：
运行命令：
真实验证结果：
交接给谁：
输入与输出：
大文件获取位置及版本：
接口或配置是否变化：
用时与当前阻塞：
下一步：
```

## 初始状态

- 已有：项目目录、责任划分、公共数据结构、函数签名、配置、框架检查与数据模板。
- 待完成：全部特征、词典、检索、几何验证、界面、真实数据与实验。
- 尚无真实实验指标或实际运行效果可用于报告。

## 2026-12-07 成员 C · 两候选重排

B 可调用 `verify_and_rerank(query_features, initial, index, config)`。A 的索引需在
`index.metadata["feature_cache"]` 提供从 image_id 到项目内相对 NPZ 路径的映射。
返回值保留初排分数、名次和计时，增加内点统计、验证状态、最终名次和 verification_ms。
通过验证者按内点数降序排列，同分和未通过者按初排名次排列。
默认配置要求至少 8 个内点，内点率门槛默认 0.4，可用 verification.min_inlier_ratio 调整。

从根目录运行 `python main.py --check`，然后运行
`python results/C/check_book_pairs.py data/queries/111.jpg data/gallery/221.jpg data/gallery/112.jpg`。
三张原图保存在成员 C 本地；也可传入自己的查询、不同目标和同目标照片。
人工把不同书放在第一名后，同一本书以 306/417 对内点从第二升至第一，
不同书以 17/49 对内点降至第二。关闭重排时保留原顺序，缓存缺失时返回明确状态。
两张匹配图写入 results/C/raw/。此实验只验证两候选接口；B 的实际初排、全查询集评测待联调。

## 2026-12-07 成员 C · 评测入口

使用 `evaluate(query_manifest, relevance_file, index_dir, config, output_dir)`。
索引与 B 的已保存模型默认在同一目录；如分开存放，可在配置中指定项目相对路径
`paths.model`。查询清单与 qrels 使用 data/annotations 中的列名，未列出的图库图按不相关处理，
所以每个查询应标全相关图。无相关目标的查询需至少提供一条显式负例。

每个查询只取一次初排，分别统计原顺序和验证后的顺序。开启重排的在线耗时包含初排、
再次提取查询特征及访问候选缓存、验证、排序；两组共享同一次初排耗时。
索引及模型加载单列计时。输出 queries.csv、rankings.csv、summary.json、config.json 和
environment.json，正查询空结果计零，无相关目标的查询单列。Precision@5 的分母固定为 5。

复测命令：`python results/C/check_evaluation.py data/queries/111.jpg data/gallery/221.jpg data/gallery/112.jpg`。
一张真实书封查询、两个指定候选，Top-1 从 0 变为 1，Precision@5 都是 0.2。
另已检查空候选、无相关目标及结果文件生成。这个脚本只替代 A/B 尚未实现的索引加载、
模型加载和搜索入口，其耗时不能用于正式报告。正式实验需使用真实索引、B 的搜索和完整标注。
