# 按需几何验证

在仓库根目录运行 python -m streamlit run scripts/adaptive_app.py，首次使用选择重建索引。默认显示五张。前二十张中通过数少于显示数量时追加验证余下最多五张，再统一重排。调整显示数量后重新检索。此策略可能略过排在后面的强匹配。

queries.csv 为正式图库两轮配对测试，first 为首批数量，checked 为最终候选数。两种设置均启用双向匹配与弱匹配重试。运行 python scripts/compare_adaptive.py 后可在 results/C/adaptive/retest.csv 查看新结果。

20 和 25 子目录是独立的固定候选数实验，均用 128 词、单向匹配、四线程验证、八个 OpenCV 线程和图库特征缓存。使用公共评测器，关闭弱匹配重试。先跑 20 再跑 25，两组之间复用缓存。1.jpg、5.jpg 对应 poster_04_q03 的第一和第五名。
