# 两组 5000 张图库实验的复现方法

在仓库根目录执行。只复核已提交结果需要 Python 和 NumPy，无须训练或下载图片。

```powershell
python scripts/scale5000/audit.py
```

完整复现需安装项目依赖及 pyarrow。外部图来自 [advancedcv/Food500Cap](https://huggingface.co/datasets/advancedcv/Food500Cap/tree/1b2e0cb098ef3d58584f80bde015207c5a3d00c7/data) 的两个 test Parquet 文件，共 4938 张。按数据集使用条款获取，放入 cache/Food500Cap/data 或将 FOOD_DATA 环境变量指向包含两个文件的目录。对应[抽样清单](../../results/scale5000/manifest.csv)的 row0 从 0 起算，按文件名排序后以种子 42 打乱，排除与图库、查询和其他干扰图字节相同的文件。前 4880 张有效图作为干扰。查询不参与词典训练。

```powershell
python -m pip install -r requirements.txt
python -m pip install pyarrow
# 已有适配的 256 词索引可跳过下一行
python scripts/build_gallery_index.py --config configs/experiments/k256.json
python scripts/scale5000/build.py
python scripts/scale5000/run.py
python scripts/scale5000/offline.py
python scripts/scale5000/report.py
python scripts/scale5000/train_joint.py
python scripts/scale5000/eval_joint.py
python scripts/scale5000/check_joint.py
```

按顺序执行，确认每一步成功再继续。外部图片及特征在 cache/scale_food500_v1，新输出在 cache/scale5000_results，重复运行会更新该目录，保留仓库 results。第一部分输出五档规模实验及本地 HTML 分析。第二部分复用前一部分的清单和缓存，输出在 joint256 子目录。SIFT 长边上限 1024，每图最多抽取 300 条描述子训练。Lowe 阈值 0.75，重投影阈值 4 像素，至少 8 对内点、内点率至少 40%。测试环境及源码摘要见 [run.json](../../results/scale5000/run.json) 和 [evaluation.json](../../results/joint256/evaluation.json)。硬件和库版本可能影响计时与聚类。

[规模实验](../../results/scale5000/) · [词典训练对照](../../results/joint256/)
