# 三人协作约定

## 分支与文件归属

从仓库默认分支创建自己的功能分支，示例：

```powershell
git clone https://github.com/aslinn119/image-recognition.git
cd image-recognition
git switch -c feature/a-features
```

A可使用 `feature/a-features`、`feature/a-index`；B可使用 `feature/b-retrieval`、`feature/b-ui`；C可使用 `feature/c-verification`、`feature/c-evaluation`。同步前先提交或妥善保存自己的改动。

| 文件或目录 | 主负责人 | 合并前复核人 |
| --- | --- | --- |
| A算法模块、`results/A/`、A报告和PPT | A | B |
| B算法及界面模块、`results/B/`、B报告和PPT | B | C |
| C验证及评测模块、`results/C/`、C报告和PPT | C | A |
| `contracts.py`、接口说明 | 提出修改的人 | 受影响的调用方 |
| `configs/default.json`、配置读取 | 修改参数的人 | 另外两人 |
| 依赖、入口、项目目录 | B协调 | A与C |
| 图片与标注 | 三人各收集4个目标，C汇总 | 交叉复核 |

只修改完成任务需要的文件。确需改公共接口时，同一次提交更新接口说明、调用方及样例，不能只改自己的函数签名。

## 提交步骤

```powershell
python main.py --check
git status --short
git add src/image_retrieval/features.py docs/PROGRESS.md
git diff --cached
git commit -m "feat(A): implement feature extraction"
git push -u origin feature/a-features
```

上面仅为A的操作示例，替换成自己的分支和实际文件。优先显式添加文件，检查暂存内容，不提交无关资料。然后在GitHub创建Pull Request，写明：完成内容、运行命令、真实验证结果、已知问题、接口是否变化，并请对应组员复核。

不要强制推送默认分支。需要更新分支时先获取远端变动，再按小组约定合并默认分支，解决自己负责文件的冲突。

## 交接内容

每次交接至少提供：代码位置、最小输入、调用方法、输出字段、参数配置、样例结果和已知问题。大文件单独共享并记录获取地址，不放到Git里反复提交。报告、CSV使用UTF-8；路径相对项目根目录，统一使用 `/` 分隔。

公共文件发生冲突时共同核对后再合并，不直接用自己的版本覆盖队友。报告每人写自己内容，C合并、B排版、A核对术语；视频A剪辑、B录制、C编写提纲并核对结果。

## 提交前检查

- 框架检查通过，自己的模块有真实样例验证，未把待实现内容描述成已完成。
- 原始实验能追溯到配置、数据清单、运行日志和统计口径。
- 图库与查询图片放在`data/gallery/`和`data/queries/`，可以正常添加；没有提交`.venv`、缓存、视频、ZIP、密码或令牌。
- README与接口说明仍与实际代码一致。

`.gitignore`不会移除以前已进入Git的文件，也不能保证误放在其他目录的大文件被排除；每次都要检查暂存内容。
