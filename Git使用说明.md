# Git 使用说明（给执行者）

> 仓库：https://github.com/fxy21638/dip-lab4-fringe-denoising （**私有**）
> 本地路径：`D:\05-个人数据\知识库\100-课程\数字图像处理\实验四`
> 基线标签：`baseline-v1`（预分析完成、实施计划就绪的状态，可随时回滚到这里）

---

## 1. 铁律

1. **不要 `git add` 原始图像和结果 BMP。** `.gitignore` 已排除，但如果你用 `git add -f` 强制加入，仓库会瞬间膨胀 100 MB。
2. **不要 `git commit` 进上层 vault 仓库。** 本目录是**独立仓库**，上层 `D:\05-个人数据\知识库` 是另一个仓库（Obsidian 笔记库），它的 `.gitignore` 已把本目录排除。请始终在本目录内执行 git 命令。
3. **不要 `git push --force`。** 除非你 100% 确定远端只有你自己的提交。
4. **改坏了先别慌**：几乎任何状态都能从 `baseline-v1` 恢复（见 §4）。

---

## 2. 日常流程（每完成一个 Task 做一次）

```powershell
cd "D:\05-个人数据\知识库\100-课程\数字图像处理\实验四"

git status                       # 先看改了什么
git add -A                       # 暂存
git commit -m "feat: Task 2 指标库 metrics.py"   # 提交，信息写清楚做了什么
git push                         # 推到 GitHub
```

**提交信息建议格式**：

| 前缀 | 用途 | 例子 |
|---|---|---|
| `feat:` | 新增功能 | `feat: Task 4 WFF 滤波器组` |
| `fix:` | 修 bug | `fix: metrics 在低梯度块上除零` |
| `tune:` | 调参 | `tune: sigma_factor 4->3, 增益 +2.1dB` |
| `docs:` | 文档 | `docs: 补 Task 4 参数扫描结果` |
| `chore:` | 杂项 | `chore: 更新 .gitignore` |

**每个 Task 至少提交一次**，不要攒到最后一次性提交 —— 那样就失去了回滚的意义。

---

## 3. 查看与对比

```powershell
git log --oneline -10            # 最近 10 次提交
git log --oneline --graph --all  # 图形化
git diff                         # 未暂存的改动
git diff --cached                # 已暂存的改动
git show <commit>                # 某次提交的具体内容
git diff baseline-v1 -- 代码/     # 和基线比代码变化
```

---

## 4. 回滚配方（按场景选）

### 场景 A：改了但还没 commit，想全部放弃

```powershell
git restore .                    # 丢弃所有未暂存的修改
git clean -fd                    # 删除新产生的未跟踪文件（⚠️ 会删掉新写的脚本，先确认）
```

只想撤一个文件：

```powershell
git restore 代码/传统方法/wff.py
```

### 场景 B：已经 commit 了，但想撤回到上一个提交

```powershell
# 保留改动、只撤销提交记录（改动回到工作区，可以继续改）
git reset --soft HEAD~1

# 连改动一起丢弃（危险，但可找回，见场景 D）
git reset --hard HEAD~1
```

### 场景 C：想整体回到基线

```powershell
# 安全做法：新建一个分支回到基线，不动当前 main
git checkout -b try-clean baseline-v1

# 或者：直接让 main 回到基线（会丢弃之后所有提交）
git reset --hard baseline-v1
git push --force-with-lease      # ⚠️ 只在确认远端没有别人的提交时用
```

**推荐用第一种**（新分支），这样原来的工作还在 `main` 上，随时能切回去比。

### 场景 D：误删了东西，想找回

```powershell
git reflog                       # 列出所有 HEAD 移动记录，找到丢之前的那个 hash
git checkout <hash> -- 路径       # 从那个状态恢复单个文件
# 或者直接 git switch -c rescue <hash>
```

`git reflog` 是最后的保险 —— 只要做过 commit，哪怕 `reset --hard` 了也能找回。

### 场景 E：想临时试一个激进改动，不想污染主线

```powershell
git switch -c exp/wff-power8     # 开实验分支
# ... 改代码、跑实验 ...
# 好用就合并：git switch main; git merge exp/wff-power8
# 不好用就丢掉：git switch main; git branch -D exp/wff-power8
```

---

## 5. 什么被忽略了，为什么

| 路径 | 原因 | 体积 |
|---|---|---|
| `高噪声激光干涉条纹图像/` | 25 个原始 BMP，**禁止修改**，且 54.7 MB | 不入库 |
| `高噪声激光干涉条纹图像.rar` | 与上面内容重复的压缩包 | 40.2 MB，不入库 |
| `结果/**/*.bmp` | 每张图每种方法一个 2.3 MB BMP，11×4 ≈ 100 MB，**可由代码重新生成** | 不入库 |

**入库的是**：代码、计划、报告、预分析脚本与图表、指标 CSV、对比图 PNG。当前仓库约 **17.5 MB / 57 个文件**。

如果你确实需要把数据也纳入版本控制（不推荐）：

```powershell
git add -f "高噪声激光干涉条纹图像"
```

---

## 6. 原始数据恢复了

数据不在仓库里，但本地有 rar 备份。校验与恢复：

```powershell
# 1. 看 数据清单.md 里的 MD5
Get-Content 数据清单.md

# 2. 若要重新解压
& "C:\Program Files\WinRAR\UnRAR.exe" x "高噪声激光干涉条纹图像.rar" .

# 3. 校验某个文件
(Get-FileHash "高噪声激光干涉条纹图像\高噪声激光干涉条纹图像\待处理图像\01.bmp" -Algorithm MD5).Hash
```

25 个文件的 MD5 清单在 [`数据清单.md`](数据清单.md)。

---

## 7. 首次配置（换机器时）

```powershell
git config --global user.name  "FXY21638"
git config --global user.email "2163833350@qq.com"
gh auth login        # 已登录可跳过；本机已登录 fxy21638
```

克隆：

```powershell
gh repo clone fxy21638/dip-lab4-fringe-denoising
```

---

## 8. 常见报错

| 报错 | 原因 | 处理 |
|---|---|---|
| `fatal: not a git repository` | 不在本目录执行 | `cd` 到 `实验四` 再试 |
| `Changes not staged for commit` 一堆 | 忘了 `git add` | `git add -A` |
| `failed to push some refs` | 远端有新提交 | 先 `git pull --rebase` 再 `push` |
| `LF will be replaced by CRLF` | Windows 换行提示，**无害** | 忽略 |
| 中文文件名显示成 `\344\273\243...` | git 默认转义 | `git config core.quotepath false`（本仓库已设） |
