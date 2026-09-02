# PTT

PTT is the repository's early text-guided tracking package. Its core design
claim is **LATU: Language-Aware Template Update Unit**.

## Core Selling Point

LATU prevents a tracker from treating every high visual response as the same
object. Before a template is updated, the proposed location must satisfy all
three conditions:

1. It agrees with the previous target template.
2. It agrees with the requested language semantics.
3. Its evidence is spatially concentrated enough to be trusted.

The accepted update is then a bounded interpolation, not a replacement. This
makes the update path inspectable and targets identity drift from look-alike
distractors, clutter, and transient occlusion.

```python
from ptt.models.tracker import LATU

updater = LATU(channels=256, text_dim=256, max_update=0.25)
next_template = updater(previous_template, search_features, text_features)
```

`updater.inspect(...)` returns the same template together with attention,
visual-language agreement, confidence, concentration, update-gate maps, and
the target-aligned candidate center for auditing.

`require_language_agreement` remains enabled for LATU. Disabling it together
with `language_weight=0` is reserved for the visual-only comparison protocol.

The current implementation is a module-level primitive with a deterministic
single-frame and six-frame validation harness, not a claimed dataset-level
performance result. The full design, behavior checks, visualization command,
synthetic protocol, and required benchmark protocol are in
[docs/latu.md](../docs/latu.md).
