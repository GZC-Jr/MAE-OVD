# Tessera-PAN Weight Usage

This repository retains one approved Tessera-PAN checkpoint:

```text
work_dirs/tessera_pan_finetune_recovery/release/tessera_pan_obj365_new_params_iter100_residual0p25.pth
```

Its SHA-256 is:

```text
785a421d7292eb8905ad8a769453097b1a13f8d6a7355e43bb25c4465d903f62
```

It is the locked `TesseraPAN` attention-gated candidate trained for 100
iterations with the new-parameter recovery protocol and a fixed residual
calibration factor of `0.25`. It records `AP=0.380` on the fixed `development2`
split and passes the 365-class semantic gate at `39/45` matched classes
(`86.7%`). The retained evidence files record the checkpoint audit, residual
calibration report, development metrics, and semantic health report.
The source training audits additionally record finite gradients and active
updates for ToA-SAG, CMB, VLG-CSP, and TIA, with all inherited BatchNorm
statistics unchanged.
These release claims cover the Objects365 development2 and four-image semantic
checks only; the fixed-budget LVIS/audit3 replacement protocol remains pending
and must not be inferred from this checkpoint's Objects365 result.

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
