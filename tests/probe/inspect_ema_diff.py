"""Compare ``state_dict`` and ``ema_state_dict`` of a YOLO-World v7 checkpoint.

Reports, per parameter name:
    * whether the key exists in one but not the other,
    * max absolute / relative diff when both exist,
    * which module owns the parameter (cls_contrasts / reg / cls_preds /
      neck / backbone / etc).

The goal is to answer two questions:
    1. Did the EMA actually move away from the raw weights (i.e. EMA did work)?
    2. Are the largest deltas concentrated in particular modules (e.g. head
       cls_contrasts would explain a huge classifier-vs-eval mismatch)?
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, List, Tuple

import torch


def _summary(t: torch.Tensor) -> Tuple[float, float, float]:
    return (
        float(t.float().abs().max().item()),
        float(t.float().abs().mean().item()),
        float(t.float().std().item()),
    )


def _diff_stats(a: torch.Tensor,
                b: torch.Tensor) -> Tuple[float, float, float]:
    diff = (a - b).float()
    rel = diff / (b.float().abs() + 1e-6)
    return (
        float(diff.abs().max().item()),
        float(diff.abs().mean().item()),
        float(rel.abs().max().item()),
    )


def _bucket(name: str) -> str:
    if name.startswith('backbone.image_model'):
        return 'backbone.image_model'
    if name.startswith('backbone.text_model'):
        return 'backbone.text_model'
    if name.startswith('neck.tessera_text_anchor'):
        return 'neck.tessera_text_anchor'
    if name.startswith('neck.cmb_reduce'):
        return 'neck.cmb_reduce'
    if name.startswith('neck.fuse_td_blocks'):
        return 'neck.fuse_td_blocks'
    if name.startswith('neck.fuse_bu_blocks'):
        return 'neck.fuse_bu_blocks'
    if name.startswith('neck.down_proj'):
        return 'neck.down_proj'
    if name.startswith('neck.'):
        return 'neck.other'
    if name.startswith('bbox_head.head_module.cls_contrasts'):
        return 'head.cls_contrasts'
    if name.startswith('bbox_head.head_module.cls_preds'):
        return 'head.cls_preds'
    if name.startswith('bbox_head.head_module.reg_preds'):
        return 'head.reg_preds'
    if name.startswith('bbox_head.'):
        return 'head.other'
    return 'other'


def analyse(ckpt_path: str, top: int) -> None:
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(ckpt_path)

    print(f'>>> loading {ckpt_path}')
    pkg = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    if not isinstance(pkg, dict) or 'state_dict' not in pkg:
        raise SystemExit('ckpt has no state_dict')
    sd: Dict[str, torch.Tensor] = pkg['state_dict']
    has_ema = 'ema_state_dict' in pkg
    print(f'>>> top-level keys: {list(pkg.keys())}')
    print(f'>>> state_dict nkeys: {len(sd)}')
    print(f'>>> has ema_state_dict: {has_ema}')

    if not has_ema:
        print('!! EMA state_dict missing -- nothing to compare.')
        return
    ema: Dict[str, torch.Tensor] = pkg['ema_state_dict']
    print(f'>>> ema_state_dict nkeys: {len(ema)}')

    # Detect / strip DDP `module.` prefix in EMA, since DDP wraps the model
    # before the EMAHook builds its averaged copy.
    ddp_stripped = 0
    for k in list(ema.keys()):
        if k.startswith('module.'):
            ema[k[len('module.'):]] = ema.pop(k)
            ddp_stripped += 1
    print(f'>>> stripped `module.` prefix from {ddp_stripped} EMA keys')

    # Some EMA checkpoints also keep an EMA-internal counter under `steps`.
    if 'steps' in ema and 'steps' not in sd:
        print(f'>>> ema counter `steps` value: {ema["steps"]}')
        del ema['steps']

    only_sd = sorted(set(sd.keys()) - set(ema.keys()))
    only_ema = sorted(set(ema.keys()) - set(sd.keys()))
    both = sorted(set(sd.keys()) & set(ema.keys()))
    print(f'>>> only in state_dict : {len(only_sd)}')
    for k in only_sd[:5]:
        print(f'    {k}: {tuple(sd[k].shape)} {_summary(sd[k])}')
    print(f'>>> only in ema_state  : {len(only_ema)}')
    for k in only_ema[:5]:
        print(f'    {k}: {tuple(ema[k].shape)} {_summary(ema[k])}')
    print(f'>>> in both            : {len(both)}')

    rows: List[Tuple[str, float, float, float, str]] = []
    for k in both:
        a = sd[k]
        b = ema[k]
        if a.shape != b.shape:
            print(f'!! shape mismatch {k}: sd={tuple(a.shape)} '
                  f'ema={tuple(b.shape)}')
            continue
        if not a.is_floating_point():
            continue
        md, ad, rd = _diff_stats(a, b)
        rows.append((k, md, ad, rd, _bucket(k)))

    rows.sort(key=lambda r: r[1], reverse=True)
    print()
    print(f'=== top {top} by max-absolute diff ===')
    print(f'{"bucket":<22} {"max|diff|":>12} {"mean|diff|":>12} '
          f'{"max|rel|":>12}  key')
    for k, md, ad, rd, b in rows[:top]:
        print(f'{b:<22} {md:>12.5e} {ad:>12.5e} {rd:>12.3f}  {k}')

    agg: Dict[str, Dict[str, float]] = {}
    for k, md, ad, rd, b in rows:
        a = agg.setdefault(b, {'n': 0, 'sum_max': 0.0, 'sum_mean': 0.0})
        a['n'] += 1
        a['sum_max'] += md
        a['sum_mean'] += ad
    print()
    print('=== per-bucket aggregated max diff (sum of max|diff| over n params) ===')
    for b, a in sorted(agg.items(),
                       key=lambda kv: kv[1]['sum_max'],
                       reverse=True):
        print(f'  {b:<22}  n={int(a["n"]):4d}  '
              f'sum_max|diff|={a["sum_max"]:.4e}  '
              f'sum_mean|diff|={a["sum_mean"]:.4e}')

    # Headline numbers
    head_keys = [k for k, _, _, _, _ in rows
                 if k.startswith('bbox_head.head_module.cls_contrasts')]
    backbone_keys = [k for k, _, _, _, _ in rows
                     if k.startswith('backbone.image_model')]
    neck_teach = [k for k, _, _, _, _ in rows
                  if k.startswith('neck.tessera_text_anchor')]
    print()
    print('=== sanity summary ===')
    if head_keys:
        avg = sum(_diff_stats(sd[k], ema[k])[1] for k in head_keys) \
            / len(head_keys)
        print(f'  head.cls_contrasts avg mean|diff| = {avg:.4e}  '
              f'(n={len(head_keys)})')
    if backbone_keys:
        avg = sum(_diff_stats(sd[k], ema[k])[1] for k in backbone_keys) \
            / len(backbone_keys)
        print(f'  backbone.image_model avg mean|diff| = {avg:.4e}  '
              f'(n={len(backbone_keys)})')
    if neck_teach:
        avg = sum(_diff_stats(sd[k], ema[k])[1] for k in neck_teach) \
            / len(neck_teach)
        print(f'  neck.tessera_text_anchor avg mean|diff| = {avg:.4e}  '
              f'(n={len(neck_teach)})')

    # A few signature params for sanity
    for k in [
        'bbox_head.head_module.cls_contrasts.0.logit_scale',
        'bbox_head.head_module.cls_contrasts.0.bias',
        'bbox_head.head_module.cls_contrasts.0.norm.weight',
        'neck.tessera_text_anchor.scale',
        'neck.cmb_reduce.0.scale',
    ]:
        if k in sd and k in ema:
            md, ad, _ = _diff_stats(sd[k], ema[k])
            print(f'  {k}: max|diff|={md:.4e} mean|diff|={ad:.4e}')


def main(argv: List[str]) -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True)
    p.add_argument('--top', type=int, default=40)
    a = p.parse_args(argv)
    analyse(a.ckpt, a.top)


if __name__ == '__main__':
    main(sys.argv[1:])
