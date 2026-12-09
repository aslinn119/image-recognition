# 正式图库与查询标注

2026年12月9日，依据main图片快照`1161c7905b84fb56bf5644bc41172a985d9f6c58`补齐。标注采用图库的目标子目录和查询文件名中的目标编号；同编号表示同一目标，其他目标的图库图不相关。

| 类别 | 目标数 | 图库图片 | 查询图片 | 正例关系 |
| --- | ---: | ---: | ---: | ---: |
| book | 4 | 40 | 12 | 120 |
| package | 4 | 40 | 12 | 120 |
| poster | 4 | 40 | 12 | 120 |
| 合计 | 12 | 120 | 36 | 360 |

- `gallery.csv`：120条，字段image_id、relative_path、target_id；image_id使用项目相对路径。
- `queries.csv`：36条，字段query_id、relative_path；query_id使用不含扩展名的文件名。
- `qrels.csv`：360条，字段query_id、image_id、relevant；当前36张均为正查询，每张列全同目标10张图库图，relevant为1，未列图对按0处理。
- 原有B/C标注全部保留其含义和路径，只统一排序并补齐book记录。CSV为无BOM UTF-8，无额外索引列。
- `data/reserve/`备用照片、测试夹具和C的独立holdout均不纳入这套正式标注。
- 已检查路径覆盖、ID唯一性、图对唯一性、每查询10条正例、原有标注兼容，以及图库/查询无字节相同副本。

目标语义依据各成员上传的目录和文件编号。正式实验前应抽查照片内容是否放错目标；改变分组、增删照片或替换文件时同步更新标注并重新建库。这里不包含正式检索指标。

## 全量建库前

```powershell
git pull origin main
python -m pip install -r requirements.txt
python scripts/build_gallery_index.py
python scripts/build_gallery_index.py --load-only
```

应扫描120张图库图片。有效图片不足120张时先查看建库日志，查明损坏或无特征原因，不静默删除相关性标注。不要把data/queries用于词典训练。界面加载索引时会建立对应TF-IDF模型，旧模型应按索引一致性检查重新生成。
