# MAE-OVD Training Config — v2-l, **1 GPU**, TesseraPAN, LVIS train.
# ─────────────────────────────────────────────────────────────────────
# Single-GPU LR-scaled variant of v2_l_tessera_pan_lvis_2gpu.py.
# All hyperparameters and structure inherit from the 2-GPU config;
# only batch_size and lr are halved (linear-scaling rule).
#
# Diff vs. 2-GPU config:
#   - train_batch_size_per_gpu = 2  (was 4, halved for single-GPU mem)
#   - num_gpus = 1  (was 2)
#   - base_lr = 2.5e-4 (linear-scaled from batch=8 -> batch=2)
#   - launch via: torchrun --nproc_per_node=1 ... v2_l_tessera_pan_lvis_1gpu.py
#
# Pipeline, TesseraPAN neck, optimizer hyperparams, EMA, and warmup all
# inherit from v2_l_tessera_pan_lvis_2gpu.py unchanged.


from pathlib import Path
import os

def get_gzc_root():
    """获取 GZC 根目录"""
    if 'GZC_ROOT' in os.environ:
        return Path(os.environ['GZC_ROOT'])
    # 从当前文件推断 (向上 5 层)
    return Path(__file__).resolve().parents[5]

GZC_ROOT = get_gzc_root()
WORKSPACE_CODE = GZC_ROOT / "workspace" / "code"

_base_ = '../pretrain/v2_l_tessera_pan_lvis_2gpu.py'

# ── Single-GPU launch: batch 2, LR-scaled ───────────────────────────────
train_batch_size_per_gpu = 2
num_gpus = 1
base_lr = 2.5e-4                    # linear-scaled from batch=8 -> batch=2

# Re-declare train_dataloader to override batch_size (parent resolved to 4).
_lvis_data_root = 'workspace/data/Train_dataset/LVIS'

train_dataloader = dict(
    batch_size=train_batch_size_per_gpu,
    collate_fn=dict(type='yolow_collate'),
    dataset=dict(
        _delete_=True,
        type='ConcatDataset',
        datasets=[dict(
            type='MultiModalDataset',
            dataset=dict(
                type='YOLOv5LVISV1Dataset',
                data_root=_lvis_data_root,
                ann_file='annotations/lvis_v1_train.json',
                data_prefix=dict(img=''),
                filter_cfg=dict(filter_empty_gt=True, min_size=32),
            ),
            class_text_path=str(WORKSPACE_CODE / 'YOLO-World'/data/texts/lvis_v1_class_texts.json',
            pipeline=_base_.train_pipeline,
        )],
        ignore_keys=['classes', 'palette'],
    ),
    num_workers=8,
    persistent_workers=True,
)

# Re-declare optimizer for the halved LR; structure & paramwise_cfg inherited.
optim_wrapper = dict(
    type='OptimWrapper',
    _delete_=True,
    optimizer=dict(
        type='AdamW',
        lr=base_lr,
        weight_decay=_base_.weight_decay,
        batch_size_per_gpu=train_batch_size_per_gpu,
    ),
    clip_grad=dict(max_norm=1.0),
    constructor='YOLOWv5OptimizerConstructor',
    paramwise_cfg=dict(
        bias_decay_mult=0.0,
        norm_decay_mult=0.0,
        custom_keys=dict(
            logit_scale=dict(weight_decay=0.0),
            cls_contrasts=dict(lr_mult=0.1),
            txt_in=dict(lr_mult=0.1),
            out_proj=dict(lr_mult=0.1),
            affinity_k=dict(lr_mult=0.1),
            affinity_v=dict(lr_mult=0.1),
            txt_self=dict(lr_mult=0.1),
            fuse_low=dict(lr_mult=0.1),
            fuse_high=dict(lr_mult=0.1),
            txt_blocks=dict(lr_mult=0.1),
            scale=dict(lr_mult=0.01),
        ),
    ),
)

work_dir = './work_dirs/mae_ovd_v2l_tessera_lvis_1gpu'