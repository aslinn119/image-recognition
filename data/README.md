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

## 通过GitHub共享图片

图库`data/gallery/`、查询图`data/queries/`及标注`data/annotations/`均随仓库同步，不再忽略图片。

添加或修改后，在项目根目录执行：

```powershell
git add data/gallery data/queries data/annotations
git commit -m "data: update gallery queries and annotations"
git push origin main
```

不需要`-f`。其他成员在自己的项目根目录执行`git pull origin main`，即可获得相同的图片和相对路径。三个人分别使用自己的功能分支时，将上面的main替换为实际分支，按协作约定提交Pull Request。

本仓库已有`data/gallery/book_01/01.jpg`、`02.jpg`、`03.jpg`作为共享图库。新增目标单独建文件夹，查询图独立拍摄，并同步更新正式清单与标注；示例CSV仅展示格式，不代表已完成真实标注。

## 生成文件交接

特征缓存、词典和索引继续放在被忽略的`cache/`，各成员按运行说明生成。原始大量输出、视频和最终ZIP仍单独共享，需要时记录下载链接、版本和获取方法，不提交私人访问凭据。
