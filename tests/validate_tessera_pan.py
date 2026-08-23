"""Standalone validation script for TesseraPAN.

This script proves the three core invariants of TesseraPAN:

    (1) All 240 YOLO-World v2-l 1280ft neck keys load into TesseraPAN with
        zero unexpected keys and zero diff in shared weights.

    (2) TesseraPAN.forward at epoch 0 (scale=0 + zero-init weights) is
        bit-identical to YOLOWorldPAFPN.forward with the same weights.

    (3) Two real SGD steps activate every zero-boundary residual path:
        boundary parameters receive gradients at step 1, upstream branch
        parameters receive gradients at step 2, and the output changes.

Usage:
    PYTHONPATH=/mnt/sdc/V4R/GZC/workspace/code/MAE-OVD \
    /home/user/.conda/envs/yoloworld/bin/python3.9 \
    /mnt/sdc/V4R/GZC/workspace/code/MAE-OVD/tools/validate_tessera_pan.py

Exit code 0 means all three invariants hold.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

from maeovd.models.necks.tessera_pan import TesseraPAN
from yolo_world.models.necks.yolo_world_pafpn import YOLOWorldPAFPN

REPO_ROOT = Path('/mnt/sdc/V4R/GZC/workspace/code/MAE-OVD')
CKPT_PATH = Path(
    '/mnt/sdc/V4R/GZC/workspace/code/YOLO-World/weights/'
    'yolo_world_v2_l_obj365v1_goldg_pretrain_1280ft-9babe3f6.pth')

NECK_KWARGS = dict(
    in_channels=[256, 512, 512],
    out_channels=[256, 512, 512],
    guide_channels=512,
    embed_channels=[128, 256, 256],
    num_heads=[4, 8, 8],
    deepen_factor=1.0,
    widen_factor=1.0,
    num_csp_blocks=3,
)


def build_neck_pair():
    torch.manual_seed(0)
    neck_yw = YOLOWorldPAFPN(
        **NECK_KWARGS,
        block_cfg=dict(type='MaxSigmoidCSPLayerWithTwoConv'),
    )
    torch.manual_seed(0)
    neck_t = TesseraPAN(**NECK_KWARGS)
    return neck_yw, neck_t


def check_ckpt_load(neck_yw: YOLOWorldPAFPN,
                    neck_t: TesseraPAN,
                    sd: dict) -> bool:
    """(1) Verify all 240 neck keys load with zero diff in shared weights."""
    print('\n=== Check 1: checkpoint loading ===')
    neck_sd = {k[len('neck.'):]: v for k, v in sd.items()
               if k.startswith('neck.')}
    print(f'Legacy neck keys in ckpt: {len(neck_sd)}')

    r_yw = neck_yw.load_state_dict(neck_sd, strict=False)
    r_t = neck_t.load_state_dict(neck_sd, strict=False)
    print(f'YOLOWorldPAFPN: missing={len(r_yw.missing_keys)}, '
          f'unexpected={len(r_yw.unexpected_keys)}')
    print(f'TesseraPAN: missing={len(r_t.missing_keys)}, '
          f'unexpected={len(r_t.unexpected_keys)}')

    if r_yw.unexpected_keys:
        print('FAIL: YOLOWorldPAFPN has unexpected keys')
        return False
    if r_t.unexpected_keys:
        print('FAIL: TesseraPAN has unexpected keys')
        return False

    # Compare shared weights (rename YW names to Tess names for comparison).
    def remap(k):
        new = k
        for old, new_name in TesseraPAN._KEY_REMAP:
            new = new.replace(old, new_name)
        return new
    yw_remapped = {remap(k): v for k, v in neck_yw.state_dict().items()}
    t_sd = neck_t.state_dict()
    common = set(yw_remapped.keys()) & set(t_sd.keys())
    diff = sum(1 for k in common
               if not torch.allclose(yw_remapped[k].float(), t_sd[k].float()))
    print(f'Common params after remap: {len(common)}, with diff: {diff}')
    return diff == 0


def check_forward_equivalence(neck_yw: YOLOWorldPAFPN,
                              neck_t: TesseraPAN) -> bool:
    """(2) Verify exact epoch-0 equivalence at every pyramid level."""
    print('\n=== Check 2: exact epoch-0 forward equivalence ===')
    torch.manual_seed(1)
    img_feats = [
        torch.randn(2, 256, 160, 160),
        torch.randn(2, 512, 80, 80),
        torch.randn(2, 512, 40, 40),
    ]
    text_feats = torch.randn(2, 27, 512)

    with torch.no_grad():
        out_yw = neck_yw(img_feats, text_feats)
        out_t = neck_t(img_feats, text_feats)

    all_close = True
    for i, (a, b) in enumerate(zip(out_yw, out_t)):
        diff = (a - b).abs().max().item()
        ratio = diff / (b.norm().item() + 1e-9)
        ok = torch.equal(a, b)
        print(f'  P{i + 3}: |YW|={a.norm().item():.4f}, '
              f'|Tess|={b.norm().item():.4f}, |diff|_max={diff:.4e}, '
              f'rel={ratio:.4e} {"OK" if ok else "FAIL"}')
        if not ok:
            all_close = False
    return all_close


def _grad_nonzero(parameter: torch.nn.Parameter) -> bool:
    return (parameter.grad is not None
            and bool(torch.isfinite(parameter.grad).all())
            and bool(torch.count_nonzero(parameter.grad)))


def _random_projection_loss(outputs) -> torch.Tensor:
    return sum((output * torch.randn_like(output)).sum()
               for output in outputs)


def check_new_modules_activate(neck_t: TesseraPAN) -> bool:
    """(3) Verify two optimiser steps open every residual gradient path."""
    print('\n=== Check 3: trainable activation under real SGD steps ===')
    torch.manual_seed(2)
    img_feats = [
        torch.randn(1, 256, 32, 32),
        torch.randn(1, 512, 16, 16),
        torch.randn(1, 512, 8, 8),
    ]
    text_feats = torch.randn(1, 11, 512)

    new_parameters = [
        parameter for name, parameter in neck_t.named_parameters()
        if any(key in name for key in (
            'toa_sag', 'cmb_reduce', 'txt_in', 'txt_blocks', 'out_proj',
            'tessera_text_anchor'))
    ]
    optimizer = torch.optim.SGD(new_parameters, lr=1e-4)

    with torch.no_grad():
        out_init = tuple(output.clone()
                         for output in neck_t(img_feats, text_feats))

    first = neck_t(img_feats, text_feats)
    _random_projection_loss(first).backward()
    boundary = {
        'toa_scale': neck_t.fuse_td_blocks[0].toa_sag.scale,
        'cmb_scale': neck_t.cmb_reduce[0].scale,
        'vlg_out': neck_t.fuse_td_blocks[0].out_proj.weight,
        'tia_scale': neck_t.tessera_text_anchor.scale,
    }
    boundary_ok = {name: _grad_nonzero(parameter)
                   for name, parameter in boundary.items()}
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    second = neck_t(img_feats, text_feats)
    _random_projection_loss(second).backward()
    upstream = {
        'toa_anchor': neck_t.fuse_td_blocks[0].toa_sag.anchor_proj.weight,
        'cmb_gate': neck_t.cmb_reduce[0].gate_low.weight,
        'vlg_text': neck_t.fuse_td_blocks[0].txt_in.weight,
        'tia_affinity': neck_t.tessera_text_anchor.affinity_k.weight,
    }
    upstream_ok = {name: _grad_nonzero(parameter)
                   for name, parameter in upstream.items()}
    optimizer.step()

    with torch.no_grad():
        out_active = neck_t(img_feats, text_feats)
    diffs = [(a - b).abs().max().item()
             for a, b in zip(out_init, out_active)]
    output_changed = any(diff > 0 for diff in diffs)
    print(f'  first-step boundary gradients: {boundary_ok}')
    print(f'  second-step upstream gradients: {upstream_ok}')
    print(f'  output max diffs after SGD: {[round(d, 6) for d in diffs]}')
    return (all(boundary_ok.values()) and all(upstream_ok.values())
            and output_changed)


def main() -> int:
    print(f'Loading checkpoint: {CKPT_PATH}')
    ckpt = torch.load(CKPT_PATH, map_location='cpu', weights_only=False)
    sd = ckpt['state_dict'] if 'state_dict' in ckpt else ckpt
    print(f'Loaded {len(sd)} parameter tensors')

    neck_yw, neck_t = build_neck_pair()

    ok1 = check_ckpt_load(neck_yw, neck_t, sd)
    ok2 = check_forward_equivalence(neck_yw, neck_t)
    ok3 = check_new_modules_activate(neck_t)

    print('\n=== SUMMARY ===')
    print(f'  (1) ckpt load + weight match     : {"PASS" if ok1 else "FAIL"}')
    print(f'  (2) forward bit-identical         : {"PASS" if ok2 else "FAIL"}')
    print(f'  (3) trainable branch activation   : {"PASS" if ok3 else "FAIL"}')
    if ok1 and ok2 and ok3:
        print('\nAll three invariants hold. TesseraPAN is ready for detector smoke training.')
        return 0
    print('\nFAIL: at least one invariant violated.')
    return 1


if __name__ == '__main__':
    sys.exit(main())
