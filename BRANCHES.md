# PTT 项目 Git 分支说明

## 分支一览

| 分支名     | 用途           | 说明                     |
|------------|----------------|--------------------------|
| `master`   | 主分支 / 发布  | 稳定可发布版本，受保护   |
| `develop`  | 开发集成分支   | 日常开发与集成，从 master 分出 |

## 约定

- **master**：仅接受从 `develop` 合并或 hotfix，用于打 tag 发布。
- **develop**：功能开发在此分支或从本分支拉取的 `feature/*` 上完成，合并回 develop。
- **功能分支**（可选）：从 develop 拉取，命名 `feature/简短描述`，例如 `feature/onnx-opt`。
- **修复分支**（可选）：紧急修复可从 master 拉取 `hotfix/描述`，修完后合并回 master 与 develop。

## 当前分支记录

- `master`：初始提交 `80146b3` — Initial commit: PTT BiTL-PAN + IMD for text-guided tracking
- `develop`：与 master 同步创建，用于后续开发集成

## 常用命令

```bash
# 查看所有分支
git branch -a

# 切换到开发分支
git checkout develop

# 从 develop 新建功能分支
git checkout develop && git checkout -b feature/xxx

# 合并 develop 到 master（发布时）
git checkout master && git merge develop
```
