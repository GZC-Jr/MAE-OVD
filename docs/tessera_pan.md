# TesseraPAN — Design Notes

## What it is

TesseraPAN is a candidate path-aggregation neck for open-vocabulary detection,
designed as a possible replacement for RepVL-PAN in YOLO-World v2-l. Tessera
means "four" in Italian -- the neck is the composition of **four** new
sub-modules, all initialised so the epoch-0 forward output is bit-identical to
the baseline. That compatibility is proven; an accuracy advantage is not.

## The four sub-modules

### 1. ToA-SAG — Text-Oriented Spatial Anchor Gate

**Idea.** Treat text embeddings as a set of spatial anchors that visual
features get soft-assigned to.

**Mechanism.**

```
anchor_k     = anchor_proj(text.mean)                # (B, K, C, 1, 1)
affinity_k   = softmax_k(visual_to_anchor(x))       # (B, K, H, W)
mod          = sum_k anchor_k * affinity_k          # (B, C, H, W)
out          = x + scale * mod
```

**Why it helps.** Per-pixel attention in RepVL-PAN asks "what is this
spatial location?", which ignores the global semantic structure of the
text vocabulary. By aggregating text first into K semantic anchors and
then routing pixels to the nearest anchor, ToA-SAG lets the network
reason about object classes directly, not just visual features.

**Why it is safe.** `scale = 0` initially, while the anchor correction is
non-zero. This makes the initial output exactly identical to RepVL-PAN and
still gives `scale` a gradient on the first trainable step. For
`y = x + scale * mod`, `dL/dscale = <dL/dy, mod>` does not contain
`scale`. Once `scale` moves away from zero, gradients also reach
`anchor_proj` and `visual_to_anchor`. ToA-SAG runs in parallel with every
inherited `MaxSigmoidAttnBlock`.

### 2. CMB — Cross-scale Modulation Bridge

**Idea.** Adjacent feature scales exchange text-conditional context,
so the high-res branch can pull from the high-semantic branch and
vice-versa.

**Mechanism.**

```
# Resize both to the lower-res, then back-project.
gate_a = sigmoid(gate_low(text.mean))                 # per-channel gate
gate_b = sigmoid(gate_high(text.mean))
ctx_a  = high_to_low(feat_b)                          # cross-scale ctx
ctx_b  = low_to_high(feat_a)
out_a  = feat_a + scale_a * fuse([feat_a * gate_a, ctx_a])
out_b  = feat_b + scale_b * fuse([feat_b * gate_b, ctx_b])
```

**Why it helps.** RepVL-PAN propagates text information only through
the sequential CSP stack. CMB adds an explicit cross-scale channel so
the high-res branch's receptive field can benefit from low-res
semantics without an extra downsample-and-up cycle in the data path.

**Why it is safe.** Both residual scales start at zero, so CMB is an exact
identity at epoch 0. The internal branch is non-zero, which lets each scale
receive a first-step gradient. Gate weights and biases start at zero, giving
`sigmoid(0)=0.5` and its maximal derivative; after the scales move, gradients
reach all projections and text-conditioned gates.

### 3. VLG-CSP — Vision-Language Gated CSP

**Idea.** Augment the inherited `MaxSigmoidCSPLayerWithTwoConv` block
with a parallel textual self-attention stream that gates only the inherited
language-attention slice before the original `final_conv`.

**Mechanism.**

```
parts  = inherited_csp_slices(x)
attn   = inherited_MaxSigmoidAttnBlock(parts[-1], guide)
z      = TransformerEncoder(txt_in(guide))
z_pool = z.max(dim=1).values
gate   = tanh(out_proj(z_pool))                           # (B, mid, 1, 1)
attn   = attn * (1 + 0.1 * gate)
out    = inherited_final_conv(concat(parts, attn))
```

**Why it helps.** The inherited CSP only consumes text through the
`MaxSigmoidAttnBlock`, which projects text to mid_channels once and
forgets it. VLG-CSP keeps the per-token text structure alive through a
1-layer TransformerEncoder and uses max-pooling (instead of mean) to
preserve the most discriminative token's signal — critical for
multi-class detection where each token corresponds to a different class. The
bounded multiplicative gate preserves the attention slice's spatial pattern
without rescaling the visual CSP slices. The earlier text-only additive bias
shifted every location equally, while the first whole-output gated candidate
still perturbed every CSP channel; both were rejected by the development gate.

**Why it is safe.**
- `txt_in.weight` is initialised with `std=1e-3` (not zero) and
  `out_proj.weight` is zero. The non-zero `txt_in` keeps a small but
  non-trivial gradient flowing into `out_proj` from iter 1, so
  `out_proj` can leave zero smoothly instead of receiving a flat
  signal until something else perturbs it. `gate = tanh(out_proj(z_pool))`
  is exactly zero at epoch 0 because `out_proj.weight = 0`.
- The gate multiplier is exactly one at epoch 0 and remains bounded to
  `[0.9, 1.1]` with the default gain. The old additive and whole-output gated
  modes remain available only to reproduce the rejected smoke candidates.
- `VLG-CSP` subclasses `MaxSigmoidCSPLayerWithTwoConv`, so its internal
  submodule names (`main_conv / blocks / final_conv / attn_block`) are
  bit-identical to RepVL-PAN. The YOLO-World checkpoint loads unchanged.

### 4. TIA — Text-Image Affinity Aggregator

**Idea.** Replace RepVL-PAN's text-only enhancement with a
text-self-attention + cross-modal-affinity aggregator that
**aggregates multi-scale visual cues** back into the text representation.

**Mechanism.**

```
# 1) Multi-scale visual pool -> 38 visual tokens (5²+3²+2²).
v_tokens = [adaptive_max_pool2d(proj_c(x_c), ps_c).flatten(2)
            for x_c, proj_c, ps_c in zip(image_feats, proj, pool_sizes)]
v_tokens = concat(v_tokens, dim=1)                    # (B, 38, E)

# 2) Text self-attention (preserves per-class tokens).
txt_enhanced = MultiheadAttention(txt_q(text), txt_q(text), txt_in(text))

# 3) Cross-modal affinity.
attn = softmax(txt_enhanced @ K(v_tokens) / sqrt(E))
v_msg = attn @ V(v_tokens)                            # (B, L, E)

# 4) Residual.
out = text + scale * out_proj(v_msg)
```

**Why it helps.** RepVL-PAN's `ImagePoolingAttentionModule` enhances text
by attending to visual features, but it pools at a single resolution
(`pool_size=3` → 9 tokens). TIA uses **three pool sizes** (5, 3, 2 →
38 tokens) and **self-attends to the text first** so the multi-class
structure of the text is preserved before cross-modal attention.

**Why it is safe.** `out.weight` starts with `std=1e-3`, `out.bias=0`, and
`scale=0`, so `out == text` at epoch 0. The small non-zero projection gives
the zero scale a first-step gradient; upstream affinity and visual projections
receive gradients only after that boundary opens. This replaces the rejected
fixed `scale=0.01` start, which was isolated as the source of the gated
candidate's APl regression.

## Topological invariants

TesseraPAN follows the **exact same forward topology** as
`YOLOWorldPAFPN`:

1. `reduce_outs = embedding_layers(img_feats)` (Identity, like
   RepVL-PAN's reduce_layers).
2. `inner_outs = top-down path with fuse_td_blocks + up_interp`.
3. `enhanced_txt = tessera_text_anchor(txt_feats, inner_outs)`.
4. `outs = bottom-up path with fuse_bu_blocks + down_proj`.
5. `results = head_ready_proj(outs)` (Identity).

CMB is inserted between steps 1 and 2. ToA-SAG runs in parallel with each
VLG-CSP attention block. Every new correction has exactly one zero boundary,
so the full initial forward is bit-identical to RepVL-PAN while a two-step
gradient path exists for all four modules.

## Epoch-0 deviation budget

| Module     | Epoch-0 deviation from identity | Reason |
|------------|---------------------------------|--------|
| ToA-SAG    | 0 (bit-identical)               | `scale=0`, non-zero correction |
| CMB        | 0 (bit-identical)               | `scale=0`, non-zero correction |
| VLG-CSP    | 0 (bit-identical)               | `out_proj.weight=0` |
| TIA        | 0 (bit-identical)               | `scale=0`, non-zero correction |

The historical 5-epoch `TesseraParamwiseWarmup` experiment is not part of the
current evidence path. The corrected 100-iteration smoke and the 4k probe use
their explicitly recorded FP32 schedules. The pending stable replacement
protocol instead freezes inherited detector weights, trains the shared
`cls_contrasts` path and Tessera-owned tensors at fixed paired rates, and
records the exact schedule in its pre-registration manifest before training.

## Validation

Run `tests/validate_tessera_pan.py` after building the YOLO-World environment
(the command in the script header is also kept in sync with this path).
It verifies four invariants:

```
(1) ckpt load + weight match      : PASS  (240/240 shared weights match)
(2) forward bit-identical         : PASS
(3) locked Tessera ckpt load      : PASS  (963-tensor release, neck complete)
(4) real SGD branch activation    : PASS  (boundary step + upstream step)
```

Passing these checks proves checkpoint compatibility and trainability. It does
not prove an accuracy improvement. For UAV fine-tuning, use the locked release
checkpoint in `docs/tessera_pan_weights.md` with `attention_gated` and
`vlg_residual_gain=0.1`; the official YOLO-World checkpoint must only be used
with the separate RepVL baseline config. The paired Objects365 smoke protocol under
`configs/tessera_pan/` and a full fixed-budget benchmark are required before
claiming TesseraPAN is an effective replacement.

### UAV full-adaptation entry points

The earlier UAV v1 adapters inherit the Objects365 smoke optimizer, which sets
`backbone`, `neck`, and `bbox_head` to `lr_mult=0`. They are valid only for
reproducing the frozen-detector probe. Use these v2 configs for actual UAV
fine-tuning:

```text
configs/tessera_pan/tessera_pan_anti_uav_detection_full_adapt_v2.py
configs/tessera_pan/tessera_pan_webuav_detection_high_entity_full_adapt_v2.py
```

They load the 963-tensor release checkpoint above into the matching
`TesseraPAN` neck, keep the CLIP text encoder frozen, and explicitly assign
non-zero layered learning rates to the image backbone, inherited neck, new
Tessera paths, and detection head. Their evaluation sidecars use 1280 inputs
and `score_thr=1e-6`; always compare against the official RepVL baseline with
the same threshold and preprocessing.

The v2 files also explicitly restore MMEngine's `ParamSchedulerHook`. The
Objects365 smoke parent disables that hook for its frozen probe, so declaring a
`LinearLR` block alone is insufficient: without this override the optimizer
would remain at the warmup start factor for the entire UAV run.

### UAV full-adaptation result (2026-08-27 to 2026-08-28)

Both datasets were initialized from the locked LVIS checkpoint with seed `3407`
and evaluated on independent Test sidecars. Before either training job, the
Tessera baseline had to pass the non-triviality gate (`mAP >= 0.050`,
`AP50 >= 0.080`, and at least 80% of the official RepVL reference). The
baseline and fine-tuned runs use the same `score_thr=1e-6`, 1280 preprocessing,
and COCO metric implementation:

| Dataset | Tessera LVIS baseline mAP | RepVL reference mAP | Fine-tuned mAP | Delta vs Tessera baseline |
|---|---:|---:|---:|---:|
| Anti-UAV | 0.056 | 0.055 | 0.128 | +0.072 |
| WebUAV high-entity | 0.063 | 0.064 | 0.123 | +0.060 |

Both baseline gates passed. The reproducible summaries and final checkpoints
are retained under:

```text
work_dirs/uav_ovd/anti_uav_tessera_pan_lvis_init_v1/summary.json
work_dirs/uav_ovd/anti_uav_tessera_pan_lvis_init_v1/finetune/iter_3000.pth
work_dirs/uav_ovd/webuav_high_entity_tessera_pan_lvis_init_v1/summary.json
work_dirs/uav_ovd/webuav_high_entity_tessera_pan_lvis_init_v1/finetune/iter_7500.pth
```

Each `finetune/` directory also retains `tessera_trainability.json` and
`batch_norm_freeze.json`. These are single-seed fixed-budget results: they
establish valid LVIS initialization, a non-collapsed baseline, and an actual
Tessera detector update, but do not replace a multi-seed generalization study.

## Paired Objects365 smoke and audit results (2026-08-13 to 2026-08-14)

### Protocol correction

The first smoke experiment is invalid and must not be used in comparisons.
Its annotation path had two independent label defects:

1. `Objects365V1Dataset` resolves categories by exact name. Shortened names in
   the generated category table matched only 350 of 365 IDs, after which labels
   were compressed into the wrong class positions.
2. The old `unseen_annotations.json` stored Objects365 v2 category IDs while
   attaching an Objects365 v1 category table. Boxes therefore named different
   objects from the prompts even when the JSON looked structurally valid.

The visual audit was used only to diagnose the invalid protocol and its raw
images were removed during release cleanup. All AP values produced by that old
protocol are void.

The corrected protocol is generated from the label-aligned
`butian_obj_val_v1only.json` source and records its hashes in
`data/tessera_pan_smoke_v1val/protocol_manifest.json`. It uses:

- seed 3407 and disjoint image IDs/file names;
- 100 adaptation images with 1,568 instances;
- 606 development images with 10,217 instances;
- 606 later audit images with 9,943 model-valid instances, disjoint from both
  adaptation and development images;
- all 365 v1 category IDs and the exact v1 prompt order;
- the official v2-L 1280 checkpoint and 1280 x 1280 inputs;
- batch size 1, FP32, 100 iterations, and no validation feedback;
- `cls_contrasts` at LR `1e-5` in both arms;
- Tessera-only parameters at LR `1e-6`;
- frozen inherited weights and frozen BatchNorm running statistics.

### Detection metrics

Metrics are COCO bbox values at the evaluator-reported precision. The strict
pre-registered smoke rule requires every one of the six Tessera metrics to be
no lower than both the fine-tuned RepVL control and the common initial model.

| Run | AP | AP50 | AP75 | APs | APm | APl |
|---|---:|---:|---:|---:|---:|---:|
| Initial RepVL | 0.382 | 0.493 | 0.419 | 0.290 | 0.426 | 0.521 |
| Initial Tessera | 0.382 | 0.493 | 0.419 | 0.290 | 0.426 | 0.521 |
| Fine-tuned RepVL | 0.383 | 0.493 | 0.419 | 0.290 | 0.426 | 0.522 |
| Fine-tuned Tessera | 0.383 | 0.492 | 0.420 | 0.290 | 0.425 | 0.522 |
| Tessera - RepVL | 0.000 | -0.001 | +0.001 | 0.000 | -0.001 | 0.000 |
| Tessera - initial | +0.001 | -0.001 | +0.001 | 0.000 | -0.001 | +0.001 |

Initial equivalence passes, and the fine-tuned overall AP ties RepVL while
improving AP75. The strict smoke rule nevertheless fails on AP50 and APm.
This is a small, rounded difference on a short run, but it is still a failed
pre-registered gate rather than evidence that Tessera already replaces
RepVL-PAN.

### Locked candidate and untouched audit

Development-only ablations isolated the first candidate's AP50/APm regression
to its spatially constant additive VLG residual. A whole-output multiplicative
gate still regressed AP, while TIA's fixed `scale=0.01` start regressed APl.
The locked candidate therefore gates only the inherited CSP attention slice
and starts TIA with `scale=0` plus a small non-zero output branch. It passed the
same development gate exactly:

| Development run | AP | AP50 | AP75 | APs | APm | APl |
|---|---:|---:|---:|---:|---:|---:|
| Fine-tuned RepVL | 0.383 | 0.493 | 0.419 | 0.290 | 0.426 | 0.522 |
| Locked Tessera | 0.383 | 0.493 | 0.419 | 0.290 | 0.426 | 0.522 |

The candidate was then frozen and evaluated once on the untouched audit split:

| Audit run | AP | AP50 | AP75 | APs | APm | APl |
|---|---:|---:|---:|---:|---:|---:|
| Fine-tuned RepVL | 0.405 | 0.516 | 0.443 | 0.325 | 0.440 | 0.562 |
| Locked Tessera | 0.404 | 0.515 | 0.442 | 0.325 | 0.439 | 0.561 |

Only APs tied; the other five metrics were lower by 0.001. The image-disjoint
paired audit therefore failed. The audit split must not now be reused for
candidate tuning.

### Integrity evidence

- Both arms preserved all 312 BatchNorm buffers across 104 modules.
- RepVL kept 836/848 inherited tensors unchanged; only the 12 allowed
  `cls_contrasts` tensors changed.
- Tessera has the same 836/848 inherited tensors unchanged after neck-key
  remapping. Its 115 extra tensors are all owned by ToA-SAG, CMB, VLG-CSP, or
  TIA, and there are no missing or unexpected tensors.
- All four locked-candidate module groups received finite non-zero gradients.
  Parameter changes covered ToA-SAG 16/16, CMB 22/22, VLG-CSP 56/56, and TIA
  18/21 tensors. TIA's learned residual scale was `1.27e-5`, not hard-disabled.

The retained development evidence and locked candidate are under
`work_dirs/tessera_pan_release`; the historical audit verdict is retained as
`work_dirs/tessera_pan_release/evidence/historical_audit1_metric_audit.json`.

These runs establish a valid detector, exact initial compatibility, and real
trainability. They do not establish an effective replacement: the locked
candidate passed development but failed the image-disjoint audit. The next
valid accuracy step is a pre-registered, paired full Objects365/LVIS training
comparison, not further tuning against either observed 606-image split.

Efficiency is also unresolved. Tessera executes four additional attention and
cross-scale paths; isolated shape-level probes have shown roughly 3--8x
neck-side slowdown in some cases. The shared-GPU MMEngine test-loop timestamps
above are not a controlled latency benchmark, so no deployment-speed claim is
made until a forward-only paired benchmark is recorded.

## Pre-registered 4k full-model directional probe (2026-08-14)

The paired directional probe in
`configs/tessera_pan/_obj365_full_probe_common.py` completed before any audit2
result was inspected. It is not the final fixed-budget Objects365/LVIS result.
RepVL and the locked attention-slice Tessera candidate used the same official
v2-L 1280 checkpoint, complete local Objects365 v1 training file, official
stage-1 Mosaic/RandomAffine flow, batch size 1, seed 3407, FP32 optimizer,
`6.25e-5` base LR, and a 1,000-iteration linear warmup. Both arms completed
4,000 iterations successfully. All 339 inherited trainable parameter tensors
used the same LR; Tessera's 115 architecture-only tensors used `0.01x` that
LR. Its post-run trainability report marks ToA-SAG, CMB, VLG-CSP, and TIA all
active with finite gradients.

The image-disjoint `audit2_annotations.json` split contains 606 images and
10,043 model-valid instances. It is disjoint from adaptation, development,
and the already consumed audit1. The audit lock was created before either arm
was tested, and each arm was evaluated exactly once.

| Audit2 run | AP | AP50 | AP75 | APs | APm | APl |
|---|---:|---:|---:|---:|---:|---:|
| RepVL, iter 4000 | 0.039 | 0.052 | 0.041 | 0.029 | 0.060 | 0.094 |
| Tessera, iter 4000 | 0.052 | 0.068 | 0.057 | 0.032 | 0.081 | 0.116 |
| Tessera - RepVL | +0.013 | +0.016 | +0.016 | +0.003 | +0.021 | +0.022 |

The pre-registered rule, Tessera no lower than RepVL on all six evaluator
bbox metrics, passed. The retained historical result is
`work_dirs/tessera_pan_release/evidence/metric_audit2.json`. This is
directional evidence that the locked candidate can outperform the paired
control under this short full-model protocol. It does not erase the earlier
audit1 failure, prove a production replacement, or support an efficiency
claim. The next valid step is a pre-registered fixed-budget multi-seed
Objects365/LVIS comparison together with controlled forward-only latency
measurement.

## Label-audited visualization (2026-08-15)

The 4k Tessera checkpoint must not be used for qualitative visualization.
The apparent label-name failure is not a COCO/Objects365 display-table mix-up:

1. The annotation categories, dataset metainfo, 365 primary prompts, and every
   dumped sample's `texts` are identical in order.
2. Every dumped prediction label is in `[0, 364]`, and the visualizer resolves
   it through that same prompt table.
3. On four fixed, annotated `development2` images, predictions from
   `tessera_pan/iter_4000.pth` have 24 score/IoU-qualified geometric matches
   but only 2 correct classes (8.3%). `person` survives because it remains a
   strong frequent-class response, not because label zero is the only valid
   mapping.
4. Keeping the architecture, images, prompts, and visualizer unchanged while
   loading the frozen-detector 100-iteration Tessera checkpoint yields 45
   geometric matches and 39 correct classes (86.7%). The earlier released
   checkpoint recorded complete heldout AP 0.383; the calibrated recovery
   candidate now documented below records development2 AP 0.380. Both runs
   have finite gradients and parameter updates in ToA-SAG, CMB, VLG-CSP, and
   TIA.

The operational fix is therefore checkpoint rejection, not post-hoc label
renaming. Run:

```bash
bash tools/run_tessera_pan_visualization.sh
```

The canonical checkpoint path, checksum, label-contract requirements, and
custom-checkpoint validation procedure are in
[`tessera_pan_weights.md`](tessera_pan_weights.md).

The script defaults to the label-stable, calibrated recovery candidate
`work_dirs/tessera_pan_finetune_recovery/release/tessera_pan_obj365_new_params_iter100_residual0p25.pth`.
It first verifies the checkpoint checksum, then dumps predictions without
drawing, proves prompt-order equality, and requires at least 30
geometric matches plus 75% matched-class accuracy at score 0.3 and IoU 0.5.
Only a passing checkpoint is rendered. A failed checkpoint leaves its raw
prediction dump and `semantic_health.json` for diagnosis, but creates no
`images/` directory or contact sheet. The four-image config deliberately has
no COCO evaluator because scoring four predictions against all 606
development images would report a meaningless near-zero AP.

## Locked candidate cross-domain check (2026-08-24)

The calibrated 100-iteration candidate was held fixed after the development2
semantic gate and evaluated once on the Objects365 `audit3` split and once on
the standard LVIS minival benchmark. It stayed at RepVL level on both domains:

| Split | Tessera AP | RepVL AP | Other registered metrics |
|---|---:|---:|---|
| Objects365 audit3 | 0.394 | 0.395 | AP50/AP75: 0.502/0.432 for both; APs/APm/APl: 0.307/0.429/0.544 vs 0.307/0.430/0.545 |
| LVIS minival | 0.345 | 0.345 | AP50: 0.455 vs 0.454; all other AP/APs/APm/APl/APr/APc/APf values tie |

The complete metric records are cited in
[`tessera_pan_weights.md`](tessera_pan_weights.md). This is a locked-candidate
parity check, not the pending multi-seed replacement verdict. Because the
candidate measurement consumed `audit3`, the draft final protocol cannot reuse
that split as an untouched gate; a future multi-seed run needs a fresh held-out
split or an explicit re-registration.

## Pending stable Objects365/LVIS replacement protocol

The final runner now encodes the required two-domain experiment, but it has
not been pre-registered or launched. It remains conditional on the reusable
`development2` diagnostic confirming that both 4k full-model arms suffered the
pre-declared absolute stability failure.

For each of seeds 3407, 3408, and 3409, both domains train a RepVL control and
a Tessera candidate for 10,000 iterations from the same official checkpoint.
The paired arms share batch size 1, 1,000-iteration warmup, AdamW settings,
sample seed, augmentation pipeline, and `cls_contrasts` learning rate.
Inherited detector parameters have LR zero and BatchNorm statistics are
frozen. Tessera alone opens the same 115 architecture-owned tensors at
`0.01x` base LR. The Objects365 arm uses the complete local v1 train file; the
LVIS arm uses complete LVIS v1 train with the full 1,203-class prompt table.

The immutable manifest hashes both training annotations, both evaluation
annotations, all four configs, the official checkpoint, validators, and every
expected checkpoint path before training. Twelve final checkpoints, their
freeze/trainability audits, and two controlled forward-only reports must
exist before one shared irreversible audit lock can be created. The original
draft reserved image-disjoint `audit3` for the Objects365 gate, but that split
has now been consumed by the locked-candidate check above, so the draft cannot
be launched unchanged. A replacement split or explicit re-registration is
required. LVIS uses standard minival, which is image-disjoint from LVIS train
and locked to one invocation for the final protocol; it is not described as a
globally unobserved split because older experiments have evaluated the standard
minival benchmark.

The Objects365 gate covers AP/AP50/AP75/APs/APm/APl. The LVIS gate additionally
covers APr/APc/APf. In each domain every Tessera seed, the paired mean, and the
paired-bootstrap lower bound must be no lower than both the same-seed RepVL
arm and the official initial checkpoint on every registered metric. A final
verdict is possible only when both domain gates pass and both forward-only
latency/FPS/memory reports are complete. No accuracy, efficiency, or
replacement conclusion follows until those artifacts actually exist.

## Naming recap

| YOLO-World     | TesseraPAN       | Reason for rename |
| -------------- | ---------------- | ----------------- |
| `reduce_layers`| `embedding_layers` | semantic clarity |
| `upsample_layers`| `up_interp`     | clearer (interp, not conv) |
| `downsample_layers`| `down_proj`   | shorter |
| `top_down_layers`| `fuse_td_blocks` | clarifies fusion role |
| `bottom_up_layers`| `fuse_bu_blocks` | clarifies fusion role |
| `out_layers`   | `head_ready_proj` | signals "ready for head" |
| `text_enhancer`| `tessera_text_anchor` | unifies TIA + cross-modal anchoring |
| `attn_block`   | `attn_block`     | unchanged |

The four new modules are uniquely named to highlight their novelty:
**ToA-SAG**, **CMB**, **VLG-CSP**, **TIA**. None of these names appear
in RepVL-PAN, BiTL-PAN, or any prior OVD neck, making the contribution
easily identifiable.
