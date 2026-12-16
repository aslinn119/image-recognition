# 公共 mAP 与倒排检索对照

## 120 张图库、36 次独立正查询

| 方法 | 初排 mAP | 前 20 张几何重排后 mAP |
|---|---:|---:|
| [B 直接 SIFT 匹配](B/comparison_summary.csv) |94.79%|未执行|
| [128 词](k128/summary.json) |83.91%|90.73%|
| [256 词](k256/summary.json) |87.58%|93.16%|
| [512 词](k512/summary.json) |88.15%|93.63%|
| [256 词倒排](k256_inverted/summary.json) |87.58%|93.16%|

同一批 36 次查询，直接匹配的 mAP 最高。256 和 512 词重排后前五查准率都为 100%，但第六名以后的相关图位置仍有差异。B 的 128 词初排与公共评测结果相同。

每个正查询的 AP 为相关图片所在各名次的查准率之和除以标注正例总数。每个目标对应 10 张图库照片。mAP 是所有正查询 AP 的算术平均。未返回的正例贡献为零，无特征正查询计零，无目标查询不计入。不可读查询沿用原接口，公共评测报错，B 单列并剔除。

公共评测 queries.csv 的 ap 对应 summary.json 的 modes.off.mAP 与 modes.on.mAP。full_rankings.csv 的 image_ids 是 JSON 数组。原 rankings.csv 仍只记录候选明细。重排只调整验证范围内的顺序，其后保留初排。B 直接匹配评测使用全部有有效匹配的结果，零匹配不返回，B 词袋评测返回全库可用图片。B 的统计沿用独立计时，勿跨脚本比较在线耗时。公共评测记录查询特征、编码、排序与按需计入的验证耗时，不计完整排名导出和模型一致性检查。

## 256 词倒排与全库扫描

[汇总表](inverted/summary.csv)和[逐次记录](inverted/details.csv)使用原 120 张训练的词典、逐级增加的同一批干扰图和相同查询向量。每档每张图预热两种方法，再交替先后顺序各测 4 次。下表时间仅含相似度计算和全量排序，不含特征提取、编码、几何验证、文件读取和建索引。每档各 144 次。

|图库张数|全库扫描 ms|倒排 ms|初排 mAP|完整排名一致率|
|---:|---:|---:|---:|---:|
|120|0.040|0.910|87.58%|100%|
|500|0.204|1.569|77.41%|100%|
|1000|0.440|2.383|74.15%|100%|
|2000|0.990|3.905|71.59%|100%|
|5000|2.888|8.807|68.81%|100%|

全库扫描用归一化向量点积。倒排按视觉词保存非零图像编号和权重，对查询非零词逐项累加。两者都保留零分图片，并列按图片编号排序。最大绝对分差低于 1.5 × 10⁻¹⁵。5000 张时，约 81.01% 的矩阵元素非零。倒排跳过的零项较少，还需遍历词表并按编号累加。此实现的全库扫描更快，保持默认 dense。该结果不代表更大、更稀疏的词典。

5000 张时，稠密矩阵为 10,240,000 字节，倒排数组为 12,445,744 字节。array_bytes 只计各结构的数组，不是进程峰值。倒排模式保留原矩阵，额外构建倒排表，本轮耗时 35.79 ms。模型文件仍保存原矩阵，加载后首次倒排查询按需建表。实测设备 i7-14650HX，Python 3.11.9，NumPy 2.4.6，OpenCV 5.1.0。

## 复现

从项目根目录执行。已有对应索引时可跳过建库。公共评测选择 retrieval.backend 为 dense 或 inverted，示例配置复用 k256 的索引。结果写入 cache，已有报告不受影响。

```powershell
python -m pip install -r requirements.txt
foreach ($k in 128,256,512) {
  python scripts/build_gallery_index.py --config "configs/experiments/k$k.json"
  python -m image_retrieval.evaluate data/annotations/queries.csv data/annotations/qrels.csv "cache/a_k$k/index" "cache/map_new/k$k" --config "configs/experiments/k$k.json"
}
python -m image_retrieval.evaluate data/annotations/queries.csv data/annotations/qrels.csv cache/a_k256/index cache/map_new/k256_inverted --config configs/experiments/k256_inverted.json
python -m image_retrieval.baseline --config configs/experiments/k128.json --output cache/map_new/B
python -m unittest discover -s tests
```

五档对照另需先按[外部图准备说明](../../scripts/scale5000/)运行 build.py，再运行下列命令。已有外部词频数据可将 SCALE_CACHE 指向含 build.json、manifest.csv 和 counts.npy 的目录。输出在 cache/inverted_comparison。

```powershell
python scripts/scale5000/compare_inverted.py
```
