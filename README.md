# MAE-OVD: MAE-Powered Open-Vocabulary Detection for Anti-UAV

MAE-OVD is an open-vocabulary detection framework powered by Masked Autoencoding (MAE) for anti-UAV applications. It reuses [YOLO-World](https://github.com/AILab-CVC/YOLO-World)'s detector, CLIP, optimizer, EMA, ATSS assigner, and losses, and replaces YOLO-World's `YOLOWorldPAFPN` neck with a custom **BiTL-PAN** (Bidirectional Text-Linked Path Aggregation Network).

The repository also retains the early PTT text-guided tracking package. Its
active differentiator is the **Language-Aware Template Update Unit (LATU)** on
the `latu-final-optimization` branch. LATU is intentionally documented as a
bounded, testable template-update policy rather than as a tracking-performance
claim; see [ptt/README.md](ptt/README.md) and [docs/latu.md](docs/latu.md) for
its contract and validation scope.

The single architectural diff vs. YOLO-World v2-l 1280ft is one line in any config:

```python
model = dict(
    neck=dict(
        type='BiTLPAN',                      # was: YOLOWorldPAFPN
        guide_channels=512,
        embed_channels=[128, 256, 256],
        num_heads=[4, 8, 8],
    ),
)
```

---

## Project Structure (as-is)

```
MAE-OVD/
├── README.md                       # this file
├── pyproject.toml                  # torch / mmengine / mmdet / mmcv deps
├── root.tex                        # IEEE paper source
│
├── maeovd/                         # the only first-party package
│   ├── __init__.py
│   ├── README.md                   # 详细架构文档 (重要!)
│   └── models/
│       ├── __init__.py
│       └── necks/                  # BiTL-PAN implementation (only built module)
│           ├── __init__.py
│           └── bitl_pan.py                  # BiTLPAN (mmengine-registered) + BiTLPANCore (algorithm)
│
├── configs/
│   └── pretrain/
│       ├── v2_l_bitl_pan_smoke_subset.py     # 100-img smoke (~3 min, 1 GPU)
│       ├── v2_l_bitl_pan_obj365_2k_5ep.py    # 2k Objects365 v1 subset, 5ep (~14 min, 1 GPU)
│       ├── v2_l_bitl_pan_obj365_5ep_smoke.py # full Objects365 pipeline smoke (5ep plan, 1 GPU)
│       ├── v2_l_bitl_pan_50k_365class_50ep_2gpu.py  # 50k COCO subset, 365 classes (train ALL obj365 classes)
│       ├── v2_l_bitl_pan_50k_50ep.py         # 50k COCO-format subset, 50ep, 2 GPUs (recipe 1)
│       ├── v2_l_bitl_pan_50k_50ep_2gpu.py    # 50k COCO-format subset, 50ep, 2 GPUs (recipe 2)
│       ├── v2_l_tessera_pan_50k_50ep_2gpu.py # TesseraPAN neck, 50k COCO subset, 50ep, 2 GPUs
│       ├── v2_l_tessera_pan_50k_50ep_1gpu.py # TesseraPAN neck, 50k COCO subset, 50ep, 1 GPU
│       ├── v2_l_tessera_pan_50k_50ep_1gpu_v2.py  # TesseraPAN 1-GPU LR-scaled hotfix
│       ├── v2_l_tessera_pan_lvis_50k_50ep_2gpu.py # TesseraPAN neck, 50k LVIS subset (closed-set 1203 classes, baseline)
│       ├── v2_l_tessera_pan_lvis_2gpu.py    # TesseraPAN neck, LVIS train (full 1203 in ann; train head=M=80; eval=1203), 20ep, 2 GPUs — YOLO-World finetune_lvis protocol
│       └── v2_l_tessera_pan_lvis_1gpu.py    # TesseraPAN neck, LVIS train, 20ep, 1 GPU (LR-scaled)
│
├── tools/                          # mmengine-style training & testing
│   ├── train.py                    # main training entry; calls mmyolo.register_all_modules()
│   ├── test.py                     # test + eval entry (mirrors YOLO-World)
│   ├── dist_train.sh               # torchrun wrapper around train.py
│   ├── dist_test.sh                # torchrun wrapper around test.py
│   ├── train_50k_50ep_2gpu.sh      # canned 2-GPU 50k_50ep launcher (optional convenience wrapper)
│   └── validate_tessera_pan.py    # bit-identity check: TesseraPAN vs YOLOWorldPAFPN at epoch 0
│
├── data/                           # on-disk subsets (gitignored in real workflow)
│   ├── smoke_subset/               # 100 images, COCO format (pre-extracted; used by *_smoke_subset.py)
│   ├── obj365_2k_subset/           # 2,000 images sampled from Objects365 v1 train (annotations.json only — images live under /mnt/sdd/...)
│   ├── obj365_50k_subset/          # 50,000 images COCO-format (annotations/annotations.json + images/)
│   ├── comparison/                 # side-by-side ckpt diffs / sanity comparisons
│   ├── Objects365数据集说明.md        # Objects365 directory & format reference
│   └── LVIS数据集说明.md              # LVIS v1 directory & format reference
│
├── third_party/openai/clip-vit-base-patch32/   # local CLIP (avoid HF online)
├── weights/                        # MAE ViT-Base pretrained checkpoint (planned init for future MAE branch)
│   ├── mae_pretrain_vit_base.pth           # 328 MB — reserved for ViT-MAE init
│   └── mae_pretrain_vit_base_full.pth      # placeholder (0 bytes)
│
├── work_dirs/                      # training outputs (checkpoints, logs)
│   └── mae_ovd_v2l_50k_50ep/       # from the 50k/50ep run; contains train.log
│
├── ARCHITECTURE_COMPARISON_REPORT.md       # MAE-OVD vs YOLO-World module-by-module
├── BRANCHES.md                              # Git branch inventory
└── MAE-OVD项目对照检查报告.md                  # CN-language compliance check
```

> The legacy module folders mentioned in earlier drafts (`maeovd/models/{backbone,imd,mae}`, `maeovd/datasets`, `scripts/`, `tests/`, `docs/`) are **not yet implemented**. The current scope of the first-party code is the BiTL-PAN neck registered for mmengine (in `maeovd/models/necks/bitl_pan.py`) plus the training entry points under `tools/`.

### Class name

`BiTLPAN` is the registered mmengine name. It is a **MAE-OVD class** (paper §3.3), not a YOLO-World export. YOLO-World only ships two neck classes — `YOLOWorldPAFPN` and `YOLOWorldDualPAFPN` (see `YOLO-World/yolo_world/models/necks/__init__.py`). The `bitl_pan.py` file exposes two Python classes: `BiTLPAN` (the registered neck, owns cfg-compat kwargs and `make_divisible` / channel shaping) and `BiTLPANCore` (the pure algorithm — IR-IP + 5× T-SSG, no mmengine deps).

---

## Environment Setup

MAE-OVD's dependency stack matches YOLO-World's exactly (see `pyproject.toml`). The conda environment that ships with the right torch / mmcv / mmdet versions is **`ptt`** (a clone of `yoloworld`).

### One-time setup

```bash
# 1. Activate the env that has the right torch / mmengine / mmdet stack
conda activate ptt
which python       # should be /home/user/.conda/envs/ptt/bin/python
python --version   # 3.9.x

# 2. MAE-OVD depends on its YOLO-World sibling and vendored dependencies.
#    They live under /mnt/sdc/V4R/GZC/workspace/code; add them to PYTHONPATH.
export PYTHONPATH=/mnt/sdc/V4R/GZC/workspace/code/MAE-OVD:/mnt/sdc/V4R/GZC/workspace/code/YOLO-World:/mnt/sdc/V4R/GZC/workspace/code/YOLO-World/third_party/mmyolo:/mnt/sdc/V4R/GZC/workspace/code/YOLO-World/third_party/mmdet:${PYTHONPATH}

# 3. (Optional) editable install for IDE autocomplete
cd /mnt/sdc/V4R/GZC/workspace/code/MAE-OVD
pip install -e .

# 4. Persist the env for future shells
echo 'export PYTHONPATH=/mnt/sdc/V4R/GZC/workspace/code/MAE-OVD:/mnt/sdc/V4R/GZC/workspace/code/YOLO-World:/mnt/sdc/V4R/GZC/workspace/code/YOLO-World/third_party/mmyolo:/mnt/sdc/V4R/GZC/workspace/code/YOLO-World/third_party/mmdet:${PYTHONPATH}' >> ~/.bashrc
```

If you don't have `ptt` yet, clone it once from `yoloworld`:

```bash
conda create -n ptt --clone yoloworld
```

### Required assets (paths referenced by every config)

| Asset | Path |
|---|---|
| YOLO-World v2-l 1280ft pretrained | `/mnt/sdc/V4R/GZC/workspace/code/YOLO-World/weights/yolo_world_v2_l_obj365v1_goldg_pretrain_1280ft-9babe3f6.pth` |
| Local CLIP (ViT-B/32) | `/mnt/sdc/V4R/GZC/workspace/code/MAE-OVD/third_party/openai/clip-vit-base-patch32/` |
| MAE ViT-Base pretrained | `/mnt/sdc/V4R/GZC/workspace/code/MAE-OVD/weights/mae_pretrain_vit_base.pth` (328 MB) |
| YOLO-World class texts (365 classes) | `/mnt/sdc/V4R/GZC/workspace/code/YOLO-World/data/texts/obj365v1_class_texts.json` |
| YOLO-World class texts (1203 LVIS classes) | `/mnt/sdc/V4R/GZC/workspace/code/YOLO-World/data/texts/lvis_v1_class_texts.json` |
| Objects365 v1 train set | `/mnt/sdd/DuskDataSet/Train_dataset/Objects365/train/` |
| LVIS v1 train set | `/mnt/sdd/DuskDataSet/Train_dataset/LVIS/` (annotations + `train2017/`) |
| YOLO-World base config (inherited via `_base_`) | `/mnt/sdc/V4R/GZC/workspace/code/YOLO-World/configs/pretrain/yolo_world_v2_l_vlpan_bn_2e-3_100e_4x8gpus_obj365v1_goldg_train_1280ft_lvis_minival.py` |

---

## Quick Start

> All commands below assume the env + `PYTHONPATH` from [Environment Setup](#environment-setup).

### 1. Smoke test — 100 images, ~3 min, single GPU

Sanity-check that the model, dataloader, BiTL-PAN forward/backward, EMA hook, optimizer scheduler, and checkpoint save all work end-to-end:

```bash
cd /mnt/sdc/V4R/GZC/workspace/code/MAE-OVD
python tools/train.py configs/pretrain/v2_l_bitl_pan_smoke_subset.py \
    --work-dir ./work_dirs/smoke_test
```

Expected: loss prints every 50 iters, one checkpoint written at epoch 5, exit code 0.

### 2. Medium-scale Objects365 run — 2,000 images, ~14 min, single GPU

Confirms convergence on **real Objects365 v1** images. Observed loss drops from **119.6 → 47.5** over 5 epochs (~60% reduction), grad_norm 836 → 140:

```bash
python tools/train.py configs/pretrain/v2_l_bitl_pan_obj365_2k_5ep.py \
    --work-dir ./work_dirs/mae_ovd_v2l_2k_5ep
```

### 3. Full Objects365 pipeline smoke — 5 epochs planned, single GPU

Same as YOLO-World's full 545k-image Objects365 recipe but with the BiTL-PAN neck swap. Data root is the shared `/mnt/sdd/...` Objects365 train directory:

```bash
python tools/train.py configs/pretrain/v2_l_bitl_pan_obj365_5ep_smoke.py \
    --work-dir ./work_dirs/mae_ovd_obj365_smoke
```

### 4. 50k COCO-format subset, 50 epochs, 2 GPUs

Designed for the production 2-GPU machine. Uses a 50k-image COCO-format subset under `data/obj365_50k_subset/` and the full training pipeline (mosaic on, close-mosaic last 10 epochs).

Two config files exist for this recipe:

- `configs/pretrain/v2_l_bitl_pan_50k_50ep.py` — original config (recipe 1)
- `configs/pretrain/v2_l_bitl_pan_50k_50ep_2gpu.py` — current production run (recipe 2; identical hyper-params, explicit `num_gpus=2`, work_dir `mae_ovd_v2l_50k_50ep_2gpu`)

```bash
# recipe 2 (current production run) — 2 GPUs, 50k images, 50 epochs
bash tools/dist_train.sh configs/pretrain/v2_l_bitl_pan_50k_50ep_2gpu.py 2 \
    --work-dir ./work_dirs/mae_ovd_v2l_50k_50ep_2gpu

# recipe 1 (original) — same hyper-params, different work_dir
bash tools/dist_train.sh configs/pretrain/v2_l_bitl_pan_50k_50ep.py 2 \
    --work-dir ./work_dirs/mae_ovd_v2l_50k_50ep
```

`tools/dist_train.sh` is a thin `torchrun` wrapper around `tools/train.py` with `--launcher pytorch`. Use it whenever you need DDP.

### 5. LVIS fine-tune — 100k images, 20ep, 1-2 GPUs (TesseraPAN, YOLO-World finetune_lvis protocol)

Fine-tunes the 1280ft obj365v1 checkpoint on the LVIS train split (all 1203 categories present in `lvis_v1_train.json`, ~100k images). Mirrors `YOLO-World/configs/finetune_lvis/v2_s_stageB_lvis_finetune.py`: head trained with paper-§3.2 online vocabulary `M=80`, but evaluated on LVIS minival with the **full 1203-class vocabulary** so `AP_r` is the headline zero-shot metric (paper §4.4 / Tab.7). Head width (`num_classes=80`) is unchanged from the obj365v1 init, so EMA loads cleanly without resizing.

```bash
# recipe: 2 GPUs, LVIS train (100k imgs, all 1203 cats present), TesseraPAN, M=80, 20ep
bash tools/dist_train.sh configs/pretrain/v2_l_tessera_pan_lvis_2gpu.py 2 \
    --work-dir ./work_dirs/mae_ovd_v2l_tessera_lvis_2gpu

# recipe: 1 GPU, LVIS train (LR-scaled to batch=2)
bash tools/dist_train.sh configs/pretrain/v2_l_tessera_pan_lvis_1gpu.py 1 \
    --work-dir ./work_dirs/mae_ovd_v2l_tessera_lvis_1gpu
```

**Class-number design (paper §3.2 + §4.4 alignment):**

| Where | obj365v1 configs | LVIS configs (YOLO-World finetune_lvis) |
|---|---|---|
| `num_classes` | (inherited from base, used for eval heads only) | **1203** (full LVIS vocabulary) |
| `model.num_train_classes` | 80 | **80** (paper §3.2 default online vocabulary `M=80`) |
| `model.num_test_classes` | 1203 | **1203** (eval on full LVIS vocab; `AP_r` headline metric) |
| `bbox_head.head_module.num_classes` | 80 | **80** (matches M; ATSS + head consistent) |
| `train_cfg.assigner.num_classes` | 80 | **80** (matches head) |
| `RandomLoadText.text_path` | `obj365v1_class_texts.json` | `lvis_v1_class_texts.json` (1203 classes — sampled down to `M=80` per mosaic) |
| `RandomLoadText.num_neg_samples` | `(80, 80)` | **`(80, 80)`** (M=80) |
| `RandomLoadText.max_num_samples` | 80 | **80** (M=80) |
| `val_dataloader.class_text_path` | `lvis_v1_class_texts.json` | `lvis_v1_class_texts.json` (full 1203 for `AP_r` eval) |

The training set is `lvis_v1_train.json` (all 1203 categories present in annotations; ~100k images after `filter_empty_gt`). The `RandomLoadText` pipeline still samples `M=80` nouns per mosaic sample from the full 1203-noun pool, exactly as in `YOLO-World/configs/finetune_lvis/v2_s_stageB_lvis_finetune.py`. The `val_dataloader` keeps the **full 1203-class** vocabulary so `mmdet.LVISMetric` reports `AP / AP_r / AP_c / AP_f`. The headline metric is `AP_r` (rare-class generalization).

EMAHook's `strict_load=False` silently skips any cls-head keys whose width changed (here unchanged: 80 → 80, so the EMA copy matches cleanly).

`tools/dist_train.sh` is a thin `torchrun` wrapper around `tools/train.py` with `--launcher pytorch`. Use it whenever you need DDP.

### 6. Test / evaluate a checkpoint

```bash
# single GPU
python tools/test.py configs/pretrain/v2_l_bitl_pan_2k_5ep.py \
    work_dirs/mae_ovd_v2l_2k_5ep/epoch_5.pth \
    --work-dir ./work_dirs/test_2k_5ep

# multi-GPU
bash tools/dist_test.sh configs/pretrain/v2_l_bitl_pan_2k_5ep.py \
    work_dirs/mae_ovd_v2l_2k_5ep/epoch_5.pth 2 \
    --work-dir ./work_dirs/test_2k_5ep
```

---

## Configuration Recipes

### What every config does

Each config in `configs/pretrain/` is a thin overlay on YOLO-World's base config. The three things that vary are:

1. The **dataset** (smoke_subset / obj365_2k / obj365_50k / full obj365 / LVIS)
2. The **hyper-parameters** (`max_epochs`, `batch_size`, `close_mosaic_epochs`, `save_epoch_intervals`)
3. The **neck** (BiTLPAN or TesseraPAN) — `guide_channels=512`, `embed_channels=[128,256,256]`, `num_heads=[4,8,8]` stay constant across configs and match YOLO-World v2-l 1280ft.

### Hyper-parameter table

| Config | Imgs | Epochs | Batch/GPU | Workers | Mosaic | Close-mosaic | Save every | Est. time (1 GPU) | Est. time (2 GPU) |
|---|---:|---:|---:|---:|:---:|---:|---:|---:|---:|
| `v2_l_bitl_pan_smoke_subset.py` | 100 | 5 | 4 | 0 | off | n/a | 1 epoch | ~3 min | — |
| `v2_l_bitl_pan_obj365_2k_5ep.py` | 2,000 | 5 | 8 | 4 | off | n/a | 1 epoch | ~14 min | — |
| `v2_l_bitl_pan_obj365_5ep_smoke.py` | 545k (full) | 5 | 4 | 4 | off | n/a | 1 epoch | days | — |
| `v2_l_bitl_pan_50k_50ep.py` | 50,000 | 50 | 4 | 8 | on | 10 | 5 epochs | days | ~half |
| `v2_l_tessera_pan_50k_50ep_2gpu.py` | 50,000 | 50 | 4 | 8 | on | 10 | 2 epochs | days | ~half |
| `v2_l_tessera_pan_lvis_50k_50ep_2gpu.py` | 50,000 (LVIS) | 50 | 4 | 8 | on | 10 | 2 epochs | days | ~half |
| `v2_l_tessera_pan_lvis_2gpu.py` | ~100k (LVIS train, all 1203) | 20 | 4 | 8 | on | 2 | 2 epochs | days | ~half |
| `v2_l_tessera_pan_lvis_1gpu.py` | ~100k (LVIS train, all 1203) | 20 | 2 | 8 | on | 2 | 2 epochs | ~2× | — |

### Dataset table

| 数据集 | 配置文件 | Imgs | 类别数 | data_root |
|---|---|---:|---:|---|
| Objects365 (100-img smoke) | `v2_l_bitl_pan_smoke_subset.py` | 100 | 365 | `MAE-OVD/data/smoke_subset` |
| Objects365 (2k subset) | `v2_l_bitl_pan_obj365_2k_5ep.py` | 2,000 | 365 | `/mnt/sdd/.../Objects365/train/` |
| Objects365 (full) | `v2_l_bitl_pan_obj365_5ep_smoke.py` | 545,000 | 365 | `/mnt/sdd/.../Objects365/train/` |
| COCO2017 (50k subset) | `v2_l_bitl_pan_50k_50ep.py` | 50,000 | 80 | `MAE-OVD/data/obj365_50k_subset` |
| LVIS (50k closed-set, 1203 classes) | `v2_l_tessera_pan_lvis_50k_50ep_2gpu.py` | 50,000 | 1,203 (train head) | `/mnt/sdd/.../LVIS/` (`train2017/`) |
| **LVIS train (2 GPUs, paper §4.4 eval)** | **`v2_l_tessera_pan_lvis_2gpu.py`** | **~100,000** | **1203 (train head 80, eval 1203)** | `/mnt/sdd/.../LVIS/` (`train2017/`) |
| **LVIS train (1 GPU, paper §4.4 eval)** | **`v2_l_tessera_pan_lvis_1gpu.py`** | **~100,000** | **1203 (train head 80, eval 1203)** | `/mnt/sdd/.../LVIS/` (`train2017/`) |

For the full Objects365 directory and COCO-format details, see [data/Objects365数据集说明.md](./data/Objects365数据集说明.md).
For LVIS directory layout, see [data/LVIS数据集说明.md](./data/LVIS数据集说明.md).

---

## Architecture Overview

MAE-OVD consists of three main components (per the paper in `root.tex`):

1. **MAE-driven backbone** — Degradation-resistant representation learning for UAV-view imagery. The plan is to wrap YOLO-World's CSP-Darknet with a parallel ViT-MAE encoder (`mae_pretrain_vit_base.pth`). The first-party code for this module is **not yet in the tree**; the configs in this repo currently use YOLO-World's frozen backbone as-is.
2. **Neck (BiTL-PAN or TesseraPAN)** — Multi-scale text-visual interaction at the P3/P4/P5 level. Two first-party necks are available:
   - `BiTLPAN` ([`maeovd/models/necks/bitl_pan.py`](./maeovd/models/necks/bitl_pan.py)) — Bidirectional Text-Linked PAN. `BiTLPAN` is the mmengine-registered class, `BiTLPANCore` is the pure algorithm.
   - `TesseraPAN` ([`maeovd/models/necks/tessera_pan.py`](./maeovd/models/necks/tessera_pan.py)) — Redesigned PAN with four novel sub-modules (ToA-SAG, CMB, VLG-CSP, TIA) that all init to bit-identical output with YOLOWorldPAFPN at epoch 0, so fine-tuning can only improve.
3. **IFSD** — Implicit Feature Semantic Distillation module for semantic purification. **Not yet implemented.**

**Important:** detailed architecture, formulas, and parameter definitions live in **[maeovd/README.md](./maeovd/README.md)**.

For a module-by-module cross-comparison vs. YOLO-World, see [ARCHITECTURE_COMPARISON_REPORT.md](./ARCHITECTURE_COMPARISON_REPORT.md).

### Backbone channel layout

```
YOLO-World-v2-l Backbone:
  P3 → 256 channels → BiTL-PAN input
  P4 → 512 channels → BiTL-PAN input
  P5 → 512 channels → BiTL-PAN input
            ↓
       BiTL-PAN input : (256, 512, 512)
       BiTL-PAN output : [128, 256, 256] (embed_channels)
```

The `guide_channels=512` argument is the **CLIP text embedding dimension** (matches YOLO-World's `text_dim`); the BiTL-PAN uses the IR-IP-refined text vector to gate every T-SSG block instead of YOLO-World's per-level `MaxSigmoidCSPLayerWithTwoConv`.

---

## How the Training Pipeline Works

`tools/train.py` is a structural clone of `YOLO-World/tools/train.py` with three customizations that are required to make the BiTL-PAN config work:

1. **Calls `mmyolo.register_all_modules(init_default_scope=True)`** so transforms in the `mmyolo` scope (`MultiModalMosaic`, `YOLOv5HSVRandomAug`, `YOLOv5RandomAffine`, ...) are reachable. Without this, `mmengine.Compose` defaults to the `mmengine` parent registry and silently skips them.
2. **Imports `maeovd`** before constructing the model so `BiTLPAN` is registered into `mmyolo.MODELS`.
3. **Installs a `worker_init_fn`** on the train DataLoader that re-runs (1) inside every worker subprocess. Workers start fresh after `fork` and need to re-register the `mmyolo` scope before `Compose` can resolve transforms.

This is why you must always invoke MAE-OVD through `tools/train.py` (or `tools/dist_train.sh` → `tools/train.py`) rather than `YOLO-World/tools/train.py`.

---

## Testing

The `tests/` directory is currently a placeholder. To run sanity-checks instead, use the smoke-test config above (it exercises the full train loop in ~3 min). A future PR should add `pytest`-based unit tests for `maeovd/models/necks/bitl_pan.py`.

When tests are added:

```bash
conda activate ptt
export PYTHONPATH=/mnt/sdc/V4R/GZC/workspace/code/MAE-OVD:/mnt/sdc/V4R/GZC/workspace/code/YOLO-World:/mnt/sdc/V4R/GZC/workspace/code/YOLO-World/third_party/mmyolo:/mnt/sdc/V4R/GZC/workspace/code/YOLO-World/third_party/mmdet:${PYTHONPATH}
cd /mnt/sdc/V4R/GZC/workspace/code/MAE-OVD
pytest tests/ -v
```

---

## Reports

- [ARCHITECTURE_COMPARISON_REPORT.md](./ARCHITECTURE_COMPARISON_REPORT.md) — deep module-by-module comparison vs. YOLO-World
- [BRANCHES.md](./BRANCHES.md) — Git branch inventory
- [MAE-OVD项目对照检查报告.md](./MAE-OVD项目对照检查报告.md) — Chinese-language compliance check
- [data/Objects365数据集说明.md](./data/Objects365数据集说明.md) — Objects365 directory layout & annotation format

For detailed design documentation, see `root.tex` (IEEE paper source).
