# MAE Pretrain Backbone Enhancement for YOLO-World

This directory contains the implementation and configuration for MAE-based backbone pretraining to enhance the YOLO-World visual backbone.

## Overview

The approach:

1. **Load pretrained YOLO-World weights** as initialization
2. **MAE pretrain only the backbone + decoder** (neck/head frozen)
3. **Extract backbone weights** after pretraining
4. **Fine-tune full model** with enhanced backbone

## Files

```
MAE-OVD/
├── configs/
│   ├── pretrain/
│   │   └── mae_pretrain_v2_l_obj365.py    # MAE pretrain config
│   └── finetune/
│       └── finetune_with_mae_pretrain_v2_l.py  # Fine-tune config
├── yolo_world/
│   └── models/
│       └── detectors/
│           └── yolo_world.py              # YOLOWorldMAEPretrainDetector
├── tools/
│   ├── train_mae_pretrain.py             # MAE pretrain training script
│   └── extract_backbone.py               # Extract backbone weights
└── work_dirs/
    └── mae_pretrain_v2l_obj365/          # Output directory
```

## Workflow

### Step 1: MAE Pretrain

```bash
cd /mnt/sdc/V4R/GZC/workspace/code/MAE-OVD

# Run MAE pretraining (e.g., 30 epochs)
PYTHONPATH=".:third_party/mmyolo:$PYTHONPATH" python tools/train_mae_pretrain.py \
    --config configs/pretrain/mae_pretrain_v2_l_obj365.py \
    --work-dir work_dirs/mae_pretrain_v2l_obj365
```

### Step 2: Extract Backbone Weights

```bash
# Extract backbone weights from the pretrained checkpoint
python tools/extract_backbone.py \
    --work-dir work_dirs/mae_pretrain_v2l_obj365 \
    --output work_dirs/mae_pretrain_v2l_obj365/backbone_mae_pretrained.pth
```

### Step 3: Fine-tune with Enhanced Backbone

```bash
# Fine-tune the full model with MAE-pretrained backbone
PYTHONPATH=".:third_party/mmyolo:$PYTHONPATH" python tools/train.py \
    --config configs/finetune/finetune_with_mae_pretrain_v2_l.py \
    --work-dir work_dirs/finetune_with_mae_pretrain_v2l
```

## Key Parameters

### MAE Pretrain

| Parameter | Default | Description |
|-----------|---------|-------------|
| `mae_mask_ratio` | 0.75 | Masking ratio (75% standard for MAE) |
| `mae_patch_size` | 16 | Patch size for masking |
| `mae_lambda` | 1.0 | MAE loss weight |
| `mae_spark_style` | True | Apply SparK masking on features |
| `max_epochs` | 30 | Pretrain epochs |
| `base_lr` | 1e-3 | Learning rate |

### Fine-tune

| Parameter | Default | Description |
|-----------|---------|-------------|
| `use_mae_auxiliary` | False | Continue MAE loss during fine-tune |
| `mae_lambda` | 0.1 | Auxiliary MAE weight (if enabled) |
| `max_epochs` | 50 | Fine-tune epochs |
| `base_lr` | 5e-4 | Learning rate |

## Architecture

### YOLOWorldMAEPretrainDetector

The `YOLOWorldMAEPretrainDetector` class:

1. **Loads** YOLO-World v2-l checkpoint for backbone initialization
2. **Freezes** neck and bbox_head (only trains backbone + MAE decoder)
3. **Computes** MAE reconstruction loss on masked patches
4. **Saves** backbone weights after pretraining

### MAE Training Flow

```
Input Image
    ↓
Random Masking (75% patches)
    ↓
Masked Image
    ↓
YOLOv8CSPDarknet (backbone)
    ↓
SparK-style Feature Masking
    ↓
MAEDecoderMultiScale
    ↓
Patch Prediction
    ↓
MSE Loss (masked patches only)
```

## Notes

- The backbone is initialized from YOLO-World v2-l 1280ft checkpoint
- Only backbone and MAE decoder are trained during pretraining
- After pretraining, extract backbone weights and use them in fine-tuning
- MAE pretraining enhances visual representations under occlusion
