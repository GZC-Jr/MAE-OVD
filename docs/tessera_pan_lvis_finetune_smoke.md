# Tessera-PAN LVIS Fine-Tuning Evidence

## Result

The locked Tessera-PAN weight was continued on the local LVIS v1 training
split for 500 iterations with one image per batch. Evaluation used the same
deterministic 512-image subset of LVIS minival before and after training.

| Metric | Locked weight | After 500 iters | Delta |
| --- | ---: | ---: | ---: |
| AP | 0.445 | 0.449 | +0.004 |
| AP50 | 0.587 | 0.592 | +0.005 |
| AP75 | 0.488 | 0.489 | +0.001 |
| APs | 0.325 | 0.331 | +0.006 |
| APm | 0.535 | 0.536 | +0.001 |
| APl | 0.650 | 0.645 | -0.005 |
| APr | 0.415 | 0.414 | -0.001 |
| APc | 0.427 | 0.437 | +0.010 |
| APf | 0.451 | 0.453 | +0.002 |

This is positive smoke evidence for continued fine-tuning (`AP +0.004`), not
the final full-LVIS claim. The complete LVIS minival evaluation below does not
show an improvement, so this checkpoint must not be presented as a full-LVIS
gain.

## Classifier-only control (2026-08-25)

A second 500-iteration run adapted only the shared `cls_contrasts` path from
the same locked checkpoint. It used the same LVIS train split, seed, batch size,
and 512-image evaluation subset. This control did not improve the primary AP:

| Metric | Locked weight | Classifier-only | Delta |
| --- | ---: | ---: | ---: |
| AP | 0.445 | 0.445 | +0.000 |
| AP50 | 0.587 | 0.589 | +0.002 |
| AP75 | 0.488 | 0.488 | +0.000 |
| APs | 0.325 | 0.326 | +0.001 |
| APm | 0.535 | 0.534 | -0.001 |
| APl | 0.650 | 0.650 | +0.000 |

This negative control does not change the positive main result above; it shows
that the observed smoke improvement is specific to the run that also updates
the Tessera-owned ToA-SAG, CMB, VLG-CSP, and TIA tensors.

## Complete LVIS minival check

The same locked weight and the 500-iteration checkpoint were evaluated on all
4,809 images in the local LVIS v1 minival annotation file. The locked-weight
values are the previously recorded parity baseline.

| Metric | Locked weight | After 500 iters | Delta |
| --- | ---: | ---: | ---: |
| AP | 0.345 | 0.344 | -0.001 |
| AP50 | 0.455 | 0.454 | -0.001 |
| AP75 | 0.378 | 0.376 | -0.002 |
| APs | 0.254 | 0.257 | +0.003 |
| APm | 0.456 | 0.456 | +0.000 |
| APl | 0.537 | 0.525 | -0.012 |
| APr | 0.288 | 0.285 | -0.003 |
| APc | 0.328 | 0.326 | -0.002 |
| APf | 0.371 | 0.370 | -0.001 |

The full-minival AP is `-0.001` relative to the locked weight, with a larger
`-0.012` change on large objects. The registered result is therefore
**small-scale positive smoke evidence only; full-LVIS improvement not
confirmed**. A longer fixed-budget run and pre-registered model-selection
rule are still required before making a fine-tuning claim.

## Protocol

- Initialization: locked checkpoint from the Tessera parity record.
- Training data: LVIS v1 train (`lvis_v1_train.json`).
- Evaluation data: 512 images sampled from LVIS minival with seed `3407`.
- Evaluation annotations: 5,752 annotations, disjoint from training data.
- Input: 1280 x 1280.
- Optimizer: existing AdamW/YOLO-World constructor; batch size 1.
- LR schedule: inherited LinearLR warmup through iteration 1000.
- Iterations: 500, no validation feedback or audit-set selection.
- Complete-minival check: 4,809 images from
  `lvis_v1_minival_inserted_image_name.json`, batch size 1, with the same
  1280 x 1280 test pipeline and no parameter updates.
- Trainable paths: shared `cls_contrasts` plus Tessera-owned tensors.
- Frozen paths: inherited detector parameters and all BatchNorm running stats.
- GPU: one A100, `CUDA_VISIBLE_DEVICES=0`.

The trainability hook recorded finite gradients and active updates for ToA-SAG,
CMB, VLG-CSP, and TIA. The BatchNorm hook recorded 104 modules and 312
buffers unchanged.

## Artifacts

```text
subset:       data/tessera_pan_lvis_finetune/lvis_minival_512_seed3407.json
train config: configs/tessera_pan/tessera_pan_lvis_small_finetune.py
eval config:  configs/tessera_pan/tessera_pan_lvis_small_eval.py
baseline log: work_dirs/tessera_pan_lvis_small_baseline/20260824_183554/20260824_183554.log
after log:    work_dirs/tessera_pan_lvis_small_eval_after/20260824_185120/20260824_185120.log
checkpoint:   work_dirs/tessera_pan_lvis_small_finetune_v2/iter_500.pth
metrics:      work_dirs/tessera_pan_lvis_small_baseline/20260824_183554/20260824_183554.json
              work_dirs/tessera_pan_lvis_small_eval_after/20260824_185120/20260824_185120.json
control checkpoint: work_dirs/tessera_pan_lvis_classifier_finetune_run1/iter_500.pth
control metrics:    work_dirs/tessera_pan_lvis_classifier_run1_baseline/20260825_111203/20260825_111203.json
                    work_dirs/tessera_pan_lvis_classifier_run1_after/20260825_111800/20260825_111800.json
full metrics: work_dirs/tessera_pan_lvis_full_eval_after/20260824_190005/20260824_190005.json
full log:     work_dirs/tessera_pan_lvis_full_eval_after/20260824_190005/20260824_190005.log
```

SHA-256 values:

```text
subset:       52ea66522cd0b62df74a9115cf3d049e854756e607951f70b177f2b116baa83b
locked:       785a421d7292eb8905ad8a769453097b1a13f8d6a7355e43bb25c4465d903f62
fine-tuned:   8aa5771cfc0305e26c7dc73202d599be048eb4a2335d6be9bb365d114615f6d5
```

GPU observations from the run were approximately 6.0 GiB peak during training
and 1.2 GiB during evaluation. No OOM occurred and GPUs 1-3 were not used.
The classifier-only control used the same one-GPU budget; its training logger
reported at most 6.05 GiB and the evaluation logger reported 1.2 GiB.
