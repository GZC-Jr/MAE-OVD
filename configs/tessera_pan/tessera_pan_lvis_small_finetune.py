"""Small, low-resource continuation fine-tune from the locked Tessera weight.

The 512-image LVIS minival subset is generated once by
``tools/make_lvis_minival_subset.py`` and is never used for training.  The
training arm uses one image per batch and 500 iterations; inherited detector
weights and BatchNorm statistics stay frozen while the shared classifier path
and Tessera-owned tensors adapt to LVIS.
"""

_base_ = './tessera_pan_lvis_replacement_frozen_10k.py'

repo_root = '/mnt/sdc/V4R/GZC/workspace/code/MAE-OVD'
locked_checkpoint = (
    f'{repo_root}/work_dirs/tessera_pan_finetune_recovery/release/'
    'tessera_pan_obj365_new_params_iter100_residual0p25.pth')
lvis_subset_ann = (
    f'{repo_root}/data/tessera_pan_lvis_finetune/lvis_minival_512_seed3407.json')

load_from = locked_checkpoint
max_iters = 500
# The inherited base config applies LinearLR warmup through iteration 1000;
# retaining that schedule keeps this smoke run aligned with the established
# replacement protocol.
warmup_iters = 1000

# Keep the training input contract identical to the established 1280 pipeline,
# but avoid worker processes and prefetch queues for the small GPU smoke run.
train_dataloader = dict(
    batch_size=1,
    num_workers=0,
    persistent_workers=False,
    pin_memory=False)

train_cfg = dict(max_iters=max_iters, val_interval=max_iters + 1)
val_dataloader = None
val_evaluator = None
val_cfg = None
test_dataloader = dict(
    batch_size=1,
    num_workers=0,
    persistent_workers=False,
    dataset=dict(dataset=dict(ann_file=lvis_subset_ann)))
test_evaluator = dict(ann_file=lvis_subset_ann)

default_hooks = dict(
    checkpoint=dict(
        interval=max_iters,
        max_keep_ckpts=1,
        save_last=True))

# Fixed seed keeps the smoke run reproducible without forcing unsupported
# deterministic cuBLAS kernels in the installed CUDA/PyTorch combination.
randomness = dict(seed=3407, deterministic=False)
work_dir = './work_dirs/tessera_pan_lvis_small_finetune'

experiment_protocol = dict(
    schema_version=1,
    objective='continue_locked_tessera_weight_on_lvis',
    initialization=locked_checkpoint,
    train_dataset='LVIS v1 train',
    heldout_evaluation=lvis_subset_ann,
    train_batch_size=1,
    train_iterations=max_iters,
    lr_schedule='inherited LinearLR warmup through iter 1000',
    trainable='cls_contrasts plus Tessera-owned tensors',
    inherited_detector='frozen',
    batch_norm_stats='frozen',
    seed=3407,
    input_resolution=1280)
