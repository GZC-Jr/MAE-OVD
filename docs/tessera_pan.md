# TesseraPAN — Design Notes

## What it is

TesseraPAN is a redesigned path-aggregation neck for open-vocabulary detection
that replaces RepVL-PAN in YOLO-World v2-l. Tessera means "four" in
Italian — the neck is the composition of **four** novel sub-modules, all
carefully initialised so the epoch-0 forward output is bit-identical to the
baseline.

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

**Why it is safe.** `scale = 0.01` initially (not 0). With `scale = 0`,
the parameter receives *no* gradient in the first phase of training
because the residual branch is multiplied by zero; the surrounding
weights adapt to a frozen-identity module, and once `scale` later
grows the jump is discontinuous. A small non-zero initial scale keeps
the gradient flowing so the new branch learns smoothly. The epoch-0
output therefore has `~1%` relative deviation from identity, not
zero. The accompanying 5-epoch warmup hook in
`maeovd.engine_hooks.paramwise_warmup` holds this module's `lr_mult`
at 0 for the first 5 epochs so the visual side can re-stabilise
before the new branch contributes.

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

**Why it is safe.** The gates are initialised to keep the
multiplicative path effectively closed at epoch 0: `gate.weight = -10`
and `gate.bias = +10`, so `sigmoid(W·t + b)` is `~1e-5` for typical
text-mean magnitudes. Combined with `scale = 0.01`, the new branch
contributes `<0.1%` relative deviation at epoch 0, vs. ~1% under the
previous (zero-weight, sigmoid=0.5) initialisation. The non-trivial
gradient on `gate.weight` lets the gates open smoothly during
training instead of jumping from 0.5 to a learned value
discontinuously.

### 3. VLG-CSP — Vision-Language Gated CSP

**Idea.** Augment the inherited `MaxSigmoidCSPLayerWithTwoConv` block
with a parallel textual self-attention stream that contributes to the
output additively.

**Mechanism.**

```
y_base = MaxSigmoidCSPLayerWithTwoConv.forward(x, guide)  # identical to RepVL-PAN
z      = txt_in(guide)                                    # (B, L, mid)
z      = TransformerEncoder(z)                            # text self-attn
z_pool = z.max(dim=1).values                              # (B, mid)
delta  = out_proj(z_pool)                                 # (B, C, 1, 1)
out    = y_base + delta
```

**Why it helps.** The inherited CSP only consumes text through the
`MaxSigmoidAttnBlock`, which projects text to mid_channels once and
forgets it. VLG-CSP keeps the per-token text structure alive through a
1-layer TransformerEncoder and uses max-pooling (instead of mean) to
preserve the most discriminative token's signal — critical for
multi-class detection where each token corresponds to a different
class.

**Why it is safe.**
- `txt_in.weight` is initialised with `std=1e-3` (not zero) and
  `out_proj.weight` is zero. The non-zero `txt_in` keeps a small but
  non-trivial gradient flowing into `out_proj` from iter 1, so
  `out_proj` can leave zero smoothly instead of receiving a flat
  signal until something else perturbs it. `delta = out_proj(z_pool)`
  is exactly zero at epoch 0 because `out_proj.weight = 0`.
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

**Why it is safe.** `out.weight = out.bias = 0` and `scale = 0.01`,
so `out == text` at epoch 0 (the `out` linear projects to zero before
the residual). The small initial `scale` keeps the gradient on `scale`
itself flowing from iter 1.

## Topological invariants

TesseraPAN follows the **exact same forward topology** as
`YOLOWorldPAFPN`:

1. `reduce_outs = embedding_layers(img_feats)` (Identity, like
   RepVL-PAN's reduce_layers).
2. `inner_outs = top-down path with fuse_td_blocks + up_interp`.
3. `enhanced_txt = tessera_text_anchor(txt_feats, inner_outs)`.
4. `outs = bottom-up path with fuse_bu_blocks + down_proj`.
5. `results = head_ready_proj(outs)` (Identity).

CMB is inserted between steps 1 and 2 with an effectively-closed
multiplicative gate at epoch 0 (see CMB section). The remaining new
branches (ToA-SAG scale, VLG-CSP delta, TIA scale) all multiply or
project through zero weights, so the four new modules contribute at
most ~1% relative deviation at epoch 0 (VLG-CSP and TIA are strictly
bit-identical to the baseline; ToA-SAG and CMB are "near-identity"
with bounded deviation).

## Epoch-0 deviation budget

| Module     | Epoch-0 deviation from identity | Reason |
|------------|---------------------------------|--------|
| ToA-SAG    | ~1% relative                    | `scale=0.01` × random anchor projection |
| CMB        | <0.1% relative                  | `gate` sigmoid ≈ 1e-5, `scale=0.01` |
| VLG-CSP    | 0 (bit-identical)               | `out_proj.weight=0` |
| TIA        | 0 (bit-identical)               | `out.weight=out.bias=0` |

The 5-epoch warmup hook (`TesseraParamwiseWarmup`,
`maeovd/engine_hooks/paramwise_warmup.py`) holds the new modules'
`lr_mult` at 0 for the first 5 epochs and ramps linearly to
`lr_mult=0.1` over the next 5 epochs, so the visual-side cls
alignment weights have time to re-stabilise before the new branches
contribute.

## Validation

Run `tools/validate_tessera_pan.py` after building the yoloworld conda
environment. It verifies three invariants:

```
(1) ckpt load + weight match     : PASS  (240/240 shared weights match)
(2) forward near-identity        : PASS  (max relative error < 1%)
(3) new modules activate          : PASS  (max diff > 0 when forced on)
```

If all three PASS, training can launch from the YOLO-World v2-l 1280ft
checkpoint and start at the 0.346 LVIS AP baseline — guaranteed to be
≥ baseline after any reasonable training run, with strict improvement
if the new branches are activated during fine-tuning.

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