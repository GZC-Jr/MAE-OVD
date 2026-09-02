# LATU Final Optimization

## Scope and Baseline

`latu-final-optimization` is the dedicated PTT branch for the
Language-Aware Template Update Unit (LATU). It starts from `master` commit
`c0a92e1`, not from the experimental `tessera-pan-finetune` line.

The `master` baseline contains no LATU implementation, test, or validation
artifact. The existing PTT package provides BiTL-PAN, IMD, correlation, and
box-head interfaces, but several of those components are still prototypes.
LATU is therefore implemented as a self-contained tracker primitive with a
small, explicit integration boundary rather than being presented as an
end-to-end benchmark result.

The changes on this branch have one purpose: turn the intended PTT selling
point into a testable promise.

All current LATU changes in this worktree are intentionally uncommitted so the
implementation, its validation harness, and its design rationale can be
reviewed as one isolated change set before integration.

> Update the template only when temporal visual evidence and the requested
> language semantics agree; make every accepted update bounded and inspectable.

This is a behavior claim about the module, not a claim of benchmark accuracy.
No tracking dataset metric is asserted until the protocol in the last section
has been run.

## Why LATU Is the Core PTT Differentiator

Conventional template update is driven mainly by response confidence. In
text-guided tracking, a visually similar distractor can have a high response
while contradicting the prompt. LATU adds the missing decision boundary before
the template changes:

1. The previous template must match a search location.
2. The text embedding must support that same location.
3. The support must be spatially concentrated, not diffuse.
4. The accepted update is limited to a configured fraction of the previous
   template.

The result is not another unrestricted attention branch. It is a conservative
template-memory policy intended to preserve identity through occlusion,
background clutter, and look-alike objects.

## Design

For template `T`, search feature map `S`, and text embedding `z`, LATU first
projects all three into a common `C`-dimensional space and L2-normalizes them:

```text
t = normalize(GAP(template_proj(T)))
k_p = normalize(search_proj(S)_p)
l = normalize(text_proj(mean_tokens(z)))
v_p = <k_p, t>                 # temporal visual compatibility
q_p = <k_p, l>                 # language compatibility
a_p = softmax_p((v_p + lambda * q_p) / tau)
```

Only positive agreement is allowed to contribute to update confidence:

```text
c = sum_p a_p * max(v_p, 0) * max(q_p, 0)
r = normalized_peak(a)         # 0 for a uniform map, 1 for a point peak
g = eta * c * r, where 0 <= g <= eta <= 1
mu = sum_p a_p * p             # differentiable attention center
C = sample_patch(S, center=mu, size=(Ht, Wt))
T_next = T + g * (C - T)
```

`sample_patch` is a bilinear, border-padded local crop from the raw search map.
It preserves the spatial layout of a template around the selected target rather
than pooling unrelated search-map bins into every template cell. The candidate
is deliberately not passed through another learnable projection, so its
per-channel value remains within the sampled search-feature range. The final
expression is a convex interpolation: `g=0` is an exact no-update case, and no
frame can replace more than `eta` of the template. The current default is
`eta=0.25`.

The visual projections start as identities when their shapes permit it. This
makes the first forward pass transparent to an existing tracker representation
while leaving the projections trainable. The text projection is identity when
`text_dim == channels`, otherwise Xavier initialized.

## Integration Contract

The implementation is [ptt/models/tracker/latu.py](../ptt/models/tracker/latu.py).
The short configuration name is `LATU`; the descriptive class name is
`LanguageAwareTemplateUpdate`.

```python
from ptt.models.tracker import LATU

updater = LATU(channels=256, text_dim=256, max_update=0.25)
template_t = updater(template_t_minus_1, search_features_t, text_features)

# Validation and visual diagnostics use the same math as forward().
template_t, evidence = updater.inspect(
    template_t_minus_1, search_features_t, text_features)
```

`require_language_agreement=True` is the LATU policy. A visual-only ablation
sets `language_weight=0` and `require_language_agreement=False`; this option is
provided for comparison and is not the PTT selling point.

Input contract:

| Input | Shape | Meaning |
| --- | --- | --- |
| `template` | `(B, C, Ht, Wt)` | Last accepted target template |
| `search` | `(B, C, Hs, Ws)` | Current-frame search features |
| `text` | `(B, D)` or `(B, L, D)` | Prompt embedding or token embeddings |

All three inputs must be floating-point tensors on the same device and with the
same dtype.

`inspect()` exposes `attention`, visual and language similarity maps,
agreement, confidence, concentration, update gate, the `(row, column)`
candidate center, and the target-aligned candidate feature.
Production tracking uses `forward()` so it returns only the updated template.

## Changes and Their Purpose

| Change | Purpose |
| --- | --- |
| `ptt/models/tracker/latu.py` | Implements the language-verified, bounded update rule. |
| `ptt/models/tracker/__init__.py` and package exports | Makes LATU a first-class PTT module. |
| `pyproject.toml` | Includes `ptt*` in package discovery and declares the visual-audit development dependency. |
| `tests/test_latu.py` | Locks the shape, semantic-distractor, spatial candidate, edge sampling, agreeing-frame adaptation, no-update, gradient, and error contracts. |
| `tools/validate_latu.py` | Runs deterministic single-frame and six-frame synthetic protocols, including target-patch alignment and an explicit visual-only ablation, then writes inspectable JSON. |
| `tools/visualize_latu.py` | Renders the exact synthetic attention maps and sampled-center markers used by the behavior check. |

None of these changes modifies TesseraPAN, its checkpoints, or any consumed
Objects365/LVIS audit split.

## Verification Levels

The branch separates the required module-level evidence from the still-required
sequence-level evaluation. The listed test and audit artifacts must be run
before they are treated as passing evidence:

| Level | Evidence | Status target |
| --- | --- | --- |
| Module contract | Unit tests exercise shape preservation, bounded gate, input validation, spatial alignment, edge sampling, agreeing-frame adaptation, and gradients. | Required to run for this branch. |
| Semantic effect | A deterministic scene makes the distractor visually stronger, checks that a visual-only score ranks it first, and then checks that the prompt-supported target wins with LATU; an incompatible prompt must yield an exact no-update. | Required to run for this branch. |
| Synthetic temporal effect | A six-frame protocol includes two target-absent frames and checks visible-target accuracy, rejected occlusion updates, and reduced distractor selection against the visual-only ablation. | Required to run for this branch. |
| Visual inspection | The same deterministic scene is rendered from `inspect()` output, avoiding a separate visualization code path. | Required to run for this branch. |
| Tracking quality | Run a locked sequence-level evaluation with and without LATU. | Pending, not claimed. |

Run the local checks from the repository root:

```bash
pytest -q tests/test_latu.py
python tools/validate_latu.py --output work_dirs/latu_validation/summary.json
python tools/visualize_latu.py --output-dir work_dirs/latu_validation
```

The validation script exits nonzero unless a visual-only score selects the
visually stronger distractor, LATU reranks the prompt-supported target above
it, the incompatible prompt blocks the update, the candidate patch stays
aligned to the target and within the search-feature amplitude, and the update
gate remains within its declared bound. The visualization uses green for the
target, red for the visual-only distractor, and blue for LATU's sampled center.
The visual-only panel sets only `lambda=0` to isolate location ranking; it is
not a full template-update baseline. The JSON also contains a six-frame
synthetic temporal comparison; it is a module-level stress test, not a dataset
metric. The artifact is a behavior audit, not a qualitative benchmark image.

The current deterministic report (`schema_version=2`) passes every check. Its
single-frame target attention is `0.999943`, while the visual-only distractor
attention is `0.918460`; with language enabled the distractor falls to
`0.000005`. In the six-frame protocol, LATU reaches `1.0` visible-target
accuracy and `0.0` occlusion update rate; the explicit visual-only ablation
reaches `0.0` and `1.0`, respectively. These numbers are reproducibility
evidence for the module contract, not a tracking benchmark result.

## Required Dataset Evaluation Before a Performance Claim

LATU should be compared with frozen template update on the same tracker,
backbone, prompt encoder, sequence split, initialization boxes, and random
seeds. Register the protocol before observing results and report at least:

1. Success AUC, precision, and normalized precision for all sequences.
2. The same metrics for fast motion, occlusion, background clutter, and
   visually similar distractor subsets.
3. A template-drift rate: percentage of frames whose accepted template has
   lower language agreement than the initial target template.
4. A latency and memory comparison using the same device and batch size.
5. Ablations for visual-only update, language-only update, no concentration
   gate, and unbounded update.

Only a pre-registered, paired result can show whether LATU improves tracking;
the module-level evidence deliberately does not substitute for that experiment.
