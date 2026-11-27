# MAE-OVD · TesseraVersion

本仓库的 `main` 分支完整保存 `MAE-OVD_TesseraVersion` 文件夹的内容，原文件夹直接对应仓库根目录。原有 `master` 及其他分支保留；`main` 的历史承接原 `master`。

## 完整获取与校验

请先安装 Git 和 Git LFS，再执行：

```bash
git lfs install
git clone --branch main https://github.com/GZC-Jr/MAE-OVD.git
cd MAE-OVD
git lfs pull
sha256sum -c SHA256SUMS
```

校验成功时，64 个原始文件均应显示 `OK`。Git LFS 保存两份完整权重；只下载 Git LFS 指针不能运行模型。建议使用以上克隆方式获取完整内容。

原始快照包含 **64 个文件，共 1,391,311,460 字节**，覆盖 `configs/`、`docs/`、`maeovd/`、`scripts/`、`weights/`、`yolo_world/` 和两张示例图片。原目录中的 `__pycache__/` 与 `.pyc` 文件也按原样保存。没有省略原文件，也没有修改其内容。

| 权重文件 | 字节数 | 用途 |
| --- | ---: | --- |
| `weights/iter_500.pth` | 915,984,564 | 原始训练 checkpoint，默认推理脚本使用此文件 |
| `weights/iter_500_model_only.pth` | 474,694,135 | 原目录中的 model-only 权重 |

`SHA256SUMS` 记录每个原始文件的 SHA-256。`SNAPSHOT_MANIFEST.json` 额外记录原始目录结构、文件长度和 POSIX 权限；Git 克隆只还原 Git 支持的权限信息，不还原文件时间戳、所有者或 ACL。仓库增加的文件只有本说明、`.gitattributes` 和两份校验清单。

## 复用与单图推理

原脚本使用 `maeovd-ostrack` Conda 环境。运行需要兼容的 PyTorch、MMCV、MMEngine、MMDetection、MMYOLO、Transformers、OpenCV 和 NumPy 等依赖，并需要 CLIP ViT-B/32 文本模型。本快照保存所提供文件夹的全部内容；Conda 环境、CLIP 目录及训练数据集原本位于文件夹外，未包含在此快照中。

在已准备好上述依赖的环境中，从仓库根目录运行：

```bash
python scripts/detect_tessera_pan.py \
  --image frame_0.jpg \
  --prompts "person" \
  --checkpoint weights/iter_500.pth \
  --text-model-path /path/to/clip-vit-base-patch32 \
  --threshold 0.3 \
  --top-k 1 \
  --output prediction_reuse.jpg
```

`--text-model-path` 请换成实际 CLIP 模型目录，也可以通过 `TESSERA_TEXT_MODEL` 环境变量提供。若使用原有 GZC 工作区中的 MMYOLO 源码，可设置 `GZC_ROOT` 指向该工作区根目录。原始训练配置保留了原工作区的数据集和模型路径，迁移训练时需按目标环境调整。

本次归档校验文件完整性，不代表已在新环境重新执行模型推理。架构、权重与实现说明见 [docs/README.md](docs/README.md)。
