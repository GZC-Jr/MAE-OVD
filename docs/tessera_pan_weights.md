# Tessera-PAN Weight Usage

This repository retains the LVIS-tuned Tessera-PAN checkpoint selected for
UAV fine-tuning:

```text
work_dirs/tessera_pan_lvis_small_finetune_v2/iter_500.pth
```

Its SHA-256 is:

```text
8aa5771cfc0305e26c7dc73202d599be048eb4a2335d6be9bb365d114615f6d5
```

It is a complete 963-tensor detector checkpoint with all 355 TesseraPAN neck
tensors present. Its retained evaluation record is:

```text
work_dirs/tessera_pan_lvis_small_eval_after/20260824_185120/20260824_185120.json
LVIS bbox AP/AP50/AP75 = 0.449/0.592/0.489
```

The older calibrated Objects365 release remains available for historical
reproduction and visualization, but it is not an initialization accepted by
the UAV launcher.

## UAV Fine-Tuning Contract

The UAV adapters on the `uav-ovd-tessera-configs` branch must initialize from
this release file, not from the official YOLO-World file:

```text
load_from = work_dirs/tessera_pan_lvis_small_finetune_v2/iter_500.pth
vlg_residual_mode = attention_gated
vlg_residual_gain = 0.1
```

The official file is reserved for the separate `YOLOWorldPAFPN` RepVL baseline.
The two paths must be evaluated with their matching neck type; loading the
official 848-tensor file into TesseraPAN leaves its 115 new tensors
uninitialised, while loading the locked 963-tensor release file is required
before any UAV training or comparison.

The v1 UAV configs provide the matching initialization/baseline evaluation and
adapter-only probe. Do not use them to claim full detector fine-tuning: they inherit the Objects365
smoke optimizer, where `backbone`, `neck`, and `bbox_head` have
`lr_mult=0`.  The production UAV entry points are:

```text
configs/tessera_pan/tessera_pan_anti_uav_detection_full_adapt_v2.py
configs/tessera_pan/tessera_pan_webuav_detection_high_entity_full_adapt_v2.py
```

Both v2 configs use this exact LVIS checkpoint and the
`TesseraPAN(attention_gated, vlg_residual_gain=0.1)` neck, but explicitly
replace the inherited optimizer.  The image backbone, inherited neck,
Tessera-owned paths, and detection head receive non-zero layered learning
rates; the local CLIP text encoder remains frozen.  Training uses 1280 inputs,
bounded `RandomAffine`, HSV augmentation, and horizontal flip.  Evaluation
uses `score_thr=1e-6` so low-confidence UAV boxes are not discarded before
COCO computes AP.

Because the smoke parent sets `default_hooks.param_scheduler=None`, both v2
configs explicitly restore `ParamSchedulerHook`; otherwise the declared
`LinearLR` warmup would be created but never advanced.

The PTT launcher selects these v2 files by default and writes to a fresh
`work_dirs/uav_ovd/*_tessera_pan_lvis_init_v1` tree. Before training, it
requires the exact SHA-256, 963/355 tensor layout, the retained LVIS
`AP=0.449` evidence, and a non-trivial UAV Tessera baseline. `--skip-baseline`
can only reuse an already completed baseline pair; it cannot bypass the gate.
A successful run must also
retain `tessera_trainability.json` and `batch_norm_freeze.json`; the former
proves all four Tessera paths received finite gradients and changed, while the
latter proves small-batch training did not mutate BatchNorm running statistics.

## UAV Fine-Tuning Evidence (2026-08-27 to 2026-08-28)

The completed launcher runs passed the pre-training baseline gate (`mAP >=
0.050`, `AP50 >= 0.080`, and at least 80% of the official RepVL reference)
before any optimizer step. Metrics below are COCO bbox metrics from the same
1280/test-sidecar protocol; deltas are measured against the Tessera baseline,
not against a different neck implementation:

| Dataset | Tessera baseline mAP | RepVL reference mAP | Fine-tuned mAP | Delta |
|---|---:|---:|---:|---:|
| Anti-UAV | 0.056 | 0.055 | 0.128 | +0.072 |
| WebUAV high-entity | 0.063 | 0.064 | 0.123 | +0.060 |

The exact summaries and checkpoints are:

```text
work_dirs/uav_ovd/anti_uav_tessera_pan_lvis_init_v1/summary.json
work_dirs/uav_ovd/anti_uav_tessera_pan_lvis_init_v1/finetune/iter_3000.pth
work_dirs/uav_ovd/webuav_high_entity_tessera_pan_lvis_init_v1/summary.json
work_dirs/uav_ovd/webuav_high_entity_tessera_pan_lvis_init_v1/finetune/iter_7500.pth
```

Both `summary.json` files record `baseline_gate.passed=true`, the LVIS
initialization hash above, and `accuracy_improved=true`. Their accompanying
`tessera_trainability.json` files show finite gradients and parameter changes
in all four Tessera modules; `batch_norm_freeze.json` records unchanged
running statistics. The older `*_tessera_pan_full_adapt_v2` directories and
their historical Obj365-derived numbers are retained only for provenance and
must not be substituted for this LVIS-initialized result.

## Cross-domain evaluation evidence (2026-08-24)

The locked checkpoint was evaluated without further tuning on two held-out
evaluation paths. The exact MMEngine metric records are retained under
`work_dirs/tessera_pan_finetune_recovery/release/`.

### Objects365 audit3

The candidate and the official RepVL control used the same `audit3` annotation
file and the same replacement config family:

| Metric | Tessera | RepVL | Tessera - RepVL |
|---|---:|---:|---:|
| AP | 0.394 | 0.395 | -0.001 |
| AP50 | 0.502 | 0.502 | 0.000 |
| AP75 | 0.432 | 0.432 | 0.000 |
| APs | 0.307 | 0.307 | 0.000 |
| APm | 0.429 | 0.430 | -0.001 |
| APl | 0.544 | 0.545 | -0.001 |

Evidence:

```text
candidate: work_dirs/tessera_pan_finetune_recovery/release/obj365_tessera_candidate_audit3/20260823_231536/20260823_231536.json
control:   work_dirs/tessera_pan_finetune_recovery/release/obj365_repvl_control_audit3/20260823_231835/20260823_231835.json
```

### LVIS minival

The same candidate was evaluated with the official LVIS minival config. The
control values below are from the previously completed official RepVL run;
the candidate and control use the same nine LVIS metrics.

| Metric | Tessera | RepVL | Tessera - RepVL |
|---|---:|---:|---:|
| AP | 0.345 | 0.345 | 0.000 |
| AP50 | 0.455 | 0.454 | +0.001 |
| AP75 | 0.378 | 0.378 | 0.000 |
| APs | 0.254 | 0.254 | 0.000 |
| APm | 0.456 | 0.456 | 0.000 |
| APl | 0.537 | 0.537 | 0.000 |
| APr | 0.288 | 0.288 | 0.000 |
| APc | 0.328 | 0.328 | 0.000 |
| APf | 0.371 | 0.371 | 0.000 |

Evidence:

```text
candidate: work_dirs/tessera_pan_finetune_recovery/release/lvis_tessera_candidate/20260823_231258/20260823_231258.json
control:   work_dirs/tessera_pan_finetune_recovery/release/lvis_repvl_official_ddp/20260823_172253/20260823_172253.json
```

The Objects365 `audit3` split is now consumed by this one-time locked-candidate
measurement. It must not be reused as an untouched final gate for a future
multi-seed study; that study needs a fresh held-out split or an explicitly
re-registered protocol. The tracked record is
`data/tessera_pan_replacement_v1val/audit3_consumed.json`, and
`tools/run_tessera_replacement_final.sh` refuses to launch while that marker is
present.

## Supported Command

Run the audited visualization entry point from the repository root:

```bash
bash tools/run_tessera_pan_visualization.sh
```

The command uses the approved checkpoint and
`configs/tessera_pan/tessera_pan_obj365_visualization.py`. It verifies the
default checkpoint SHA-256, dumps predictions without drawing, and then checks
the label contract and semantic quality before it renders anything. A successful
run requires all of the following:

- exactly 365 Objects365 v1 prompts in the configured order;
- every prediction label in the range `[0, 364]`;
- equality between the prediction samples' `texts` and the primary prompt list;
- at least 30 score-qualified geometric matches at score >= 0.3 and IoU >= 0.5;
- matched-class accuracy >= 0.75.

The retained approved run scored 39 correct classes among 45 geometric matches
(86.7%). A failed run writes only `predictions.pkl` and `semantic_health.json`;
it never writes visualization images or a contact sheet.

To validate another Tessera-PAN checkpoint before using it, pass it explicitly:

```bash
bash tools/run_tessera_pan_visualization.sh /absolute/path/to/checkpoint.pth \
  /absolute/path/to/output_directory
```

Do not render it directly with `tools/test.py` first. The wrapper is the gate
that prevents a plausible-looking but semantically collapsed checkpoint from
being published.

## Non-Negotiable Label Contract

The checkpoint must be paired with the matching architecture and Objects365 v1
class table:

```text
architecture config: configs/tessera_pan/tessera_pan_obj365_visualization.py
prompt table:        ../YOLO-World/data/texts/obj365v1_class_texts.json
number of classes:   365
label mapping:       prediction label i -> prompt[i][0]
annotation mapping:  Objects365 category ID i + 1 -> prompt[i][0]
```

Do not replace the prompt file with COCO's 80 classes, Objects365 v2 IDs, a
reordered prompt table, or a synonym-expanded prompt list. Do not load this
checkpoint with a non-Tessera or a differently configured `TesseraPAN` neck;
the required residual mode is `attention_gated`.

For a custom inference pipeline, first run the command above successfully on
the fixed annotated reference images. Then keep the same architecture config,
the exact prompt JSON, `num_test_classes=365`, and the same index-to-prompt
mapping. This proves the display layer is not remapping labels; it does not
promise that every individual detector prediction is correct.

## Explicitly Rejected Checkpoint

The historical `tessera_pan_full_probe_4k/tessera_pan/iter_4000.pth` is not a
usable visualization weight and has been removed during cleanup. Its SHA-256
was `687391ab75461d0af3552cb2bb9228918ca460223d89b3614f29486c26b02533`.
With the same images, architecture, prompt table, and visualizer, it achieved
only 2 correct classes among 24 geometric matches (8.3%). The issue was
semantic classification collapse during training, not an index-to-name mapping
error.
