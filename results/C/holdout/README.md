# 成员 C 的双向匹配与缓存复测

本次实验使用 B 的直接 SIFT 初排（3627428），A 的特征模块（5112ade）和本 PR 的几何验证。四个雕像场景各有 10 张图库图及 3 张新查询图。新查询与旧样本文件不同，但来自同一拍摄序列。数据集来源为 Tanks and Temples (Knapitsch et al., 2017)。

在联合检出目录，将本目录三个 Python 脚本复制到项目根目录。解压成员 C 的 52 张图数据包，按新查询包的复测说明把 query_images 放到 data/holdout（含 manifest.csv）。从项目根目录依次运行：

1. python run_sculptures.py 生成 40 张图库图的特征缓存。
2. python validate_holdout.py 输出 results/C/holdout 下的汇总、逐查询指标和候选排名。该脚本断言开启缓存与关闭缓存的候选结果逐字段一致。
3. 将两本书的原图放入 data/negative 后运行 python check_no_target.py data/negative/111.jpg data/negative/221.jpg。

在配置的 verification 中设置 mutual_nearest 为 true 可开启双向匹配；reuse_gallery_features 为 true 可在进程内复用最多 40 个图库特征对象。两个新增选项默认关闭。summary.csv 的耗时来自本机单轮測量，online_ms 包含初排及可选验证。原版对两张书封的 20 个候选误通过 11 个，双向版误通过 0 个。全流程 TF-IDF 联调待词袋索引和编码可用后复测。
