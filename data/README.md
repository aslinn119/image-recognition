# 数据如何提交与共享

## 图片位置

- 图库：`data/gallery/<target_id>/图片文件`，例如`data/gallery/book01/view01.jpg`。
- 查询：`data/queries/`，应是独立拍摄的查询图片，不把查询原图同时作为图库候选。
- 标注：`data/annotations/`。示例CSV仅展示格式，不代表这些图片实际存在。

建议三人各负责4个具体目标，每个目标10至15张图库图、3张查询图。可以根据剩余时间缩减，但要如实记录规模。目标是同一物体或地标，不只是同一类别；照片包含角度、光照和背景变化。

## 清单格式

将`*.example.csv`复制为`gallery.csv`、`queries.csv`、`qrels.csv`，替换为真实数据。三种清单采用UTF-8和英文逗号。

- gallery：`image_id,relative_path,target_id`。
- queries：`query_id,relative_path`。
- qrels：`query_id,image_id,relevant`；1代表相关、0代表不相关。未列出的图像按不相关处理，因此必须确保相关图标注完整。

image_id建议直接使用唯一的规范相对路径，queries和qrels中的query_id保持一致。标注target_id用于评测，不能给检索排序泄漏答案。

每人整理自己数据的来源、目标含义和使用条件，C合并，三人交叉检查重复图及漏标。保存来源说明为`data/annotations/sources.md`。

## 大文件交接

图库和查询图默认被Git忽略。把数据打包到三人可访问的位置，再在本文件下方补充：下载链接、数据版本、目录结构、解压位置、图片数量和校验方式。不要提交私人访问凭据。示例数据模板是格式示范，不能直接拿来跑评测。

当前数据下载位置：待三人补充，尚未提供真实图库。
