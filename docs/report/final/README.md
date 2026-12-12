# 图像检索系统设计报告

刘九尔（A）、李馨瑶（B）、刘杰（C）

[Word 可编辑版](图像检索系统设计报告.docx) · [PDF 阅读版](图像检索系统设计报告.pdf)

## 复核实验

- 表 1 的增强检索开关测试见 [switch_results.txt](recheck/switch_results.txt)。两种入口均按关闭、开启、关闭的顺序测试弱匹配重试。
- 表 14 的两轮同机复测见 [paired.csv](recheck/paired.csv) 和 [环境与日志](recheck/paired.log)。历史实验与本轮计时分开统计。
- 表 15 的候选覆盖率见 [recall.csv](recheck/recall.csv)。

按项目说明安装依赖并准备默认 128 词索引和检索模型后，在仓库根目录用 PowerShell 运行以下命令。计时脚本会写入根目录的 paired.csv，请先保留已有的同名结果。

~~~powershell
$env:PYTHONPATH = "src"
python docs/report/final/recheck/switch_test.py
python docs/report/final/recheck/paired.py
~~~
