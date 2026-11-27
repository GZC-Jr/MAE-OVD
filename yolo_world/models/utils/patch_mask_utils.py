# Copyright (c) Tencent Inc. All rights reserved.
"""Patch masking utilities for CNN-MAE branch (no ids_restore; spatial mask only)."""
from typing import Dict, List, Optional, Tuple, Union

import torch
from torch import Tensor


def patchify(imgs: Tensor, patch_size: int = 16) -> Tensor:
    """
    Split images into non-overlapping patches.
    imgs: (N, 3, H, W)
    returns: (N, L, patch_size**2 * 3), L = (H // patch_size) * (W // patch_size)
    """
    p = patch_size
    assert imgs.shape[2] == imgs.shape[3] and imgs.shape[2] % p == 0
    h = w = imgs.shape[2] // p
    x = imgs.reshape(imgs.shape[0], 3, h, p, w, p)
    x = torch.einsum('nchpwq->nhwpqc', x)
    x = x.reshape(imgs.shape[0], h * w, p ** 2 * 3)
    return x


def _load_lvis_category_frequency_from_ann(ann_file: str) -> Dict[int, str]:
    """从 LVIS/COCO 标注 JSON 的 categories 构建 category_id -> 'r'|'c'|'f' 映射。"""
    import json
    import os
    if not ann_file or not os.path.isfile(ann_file):
        import logging
        logging.getLogger(__name__).warning(
            'category_freq_file not found or empty: %s; semantic masking will treat all as common.',
            ann_file)
        return {}
    with open(ann_file, 'r') as f:
        data = json.load(f)
    return {c['id']: c.get('frequency', 'c') for c in data.get('categories', [])}


def semantic_guided_masking_2d_from_packed(
    batch_inputs: Tensor,
    patch_size: int,
    bboxes_labels: Tensor,
    category_id_to_freq: Dict[int, str],
    mask_ratio_rare: float = 0.4,
    mask_ratio_common: float = 0.1,
    mask_ratio_frequent: float = 0.0,
    mask_ratio_background: float = 0.6,
    device: Optional[torch.device] = None,
) -> Tensor:
    """
    Semantic-guided masking when GT is packed as bboxes_labels (K, 6): [batch_idx, label, x1, y1, x2, y2].
    returns: mask (N, H_p, W_p), 1 = masked
    """
    N, _, H, W = batch_inputs.shape
    H_p = H // patch_size
    W_p = W // patch_size
    if device is None:
        device = batch_inputs.device
    freq_priority = {'r': 3, 'c': 2, 'f': 1}
    ratio_map = {'r': mask_ratio_rare, 'c': mask_ratio_common, 'f': mask_ratio_frequent}
    mask = torch.zeros(N, H_p, W_p, device=device, dtype=torch.float32)
    if bboxes_labels.numel() == 0:
        return random_masking_2d(H_p, W_p, mask_ratio_background, N, device)
    for i in range(N):
        zone_ratio = torch.full((H_p, W_p), mask_ratio_background, device=device)
        zone_prio = torch.zeros(H_p, W_p, device=device, dtype=torch.long)
        row_mask = bboxes_labels[:, 0] == i
        if row_mask.any():
            box_labels = bboxes_labels[row_mask, 1:2]
            box_coords = bboxes_labels[row_mask, 2:6]
            normalized = box_coords.max() <= 1.01
            for k in range(box_coords.shape[0]):
                x1, y1, x2, y2 = box_coords[k].tolist()
                if normalized:
                    px1 = max(0, int(x1 * W_p))
                    py1 = max(0, int(y1 * H_p))
                    px2 = min(W_p, int(x2 * W_p) + 1)
                    py2 = min(H_p, int(y2 * H_p) + 1)
                else:
                    px1 = max(0, int(x1 / W * W_p))
                    py1 = max(0, int(y1 / H * H_p))
                    px2 = min(W_p, int(x2 / W * W_p) + 1)
                    py2 = min(H_p, int(y2 / H * H_p) + 1)
                if px1 >= px2 or py1 >= py2:
                    continue
                cat_id = int(box_labels[k].item())
                freq = category_id_to_freq.get(cat_id, 'c')
                prio = freq_priority.get(freq, 0)
                r = ratio_map.get(freq, mask_ratio_common)
                for py in range(py1, py2):
                    for px in range(px1, px2):
                        if prio >= zone_prio[py, px].item():
                            zone_prio[py, px] = prio
                            zone_ratio[py, px] = r
        for py in range(H_p):
            for px in range(W_p):
                if torch.rand(1, device=device).item() < zone_ratio[py, px].item():
                    mask[i, py, px] = 1
    return mask


def semantic_guided_masking_2d(
    batch_inputs: Tensor,
    patch_size: int,
    batch_data_samples: List,
    category_id_to_freq: Dict[int, str],
    mask_ratio_rare: float = 0.4,
    mask_ratio_common: float = 0.1,
    mask_ratio_frequent: float = 0.0,
    mask_ratio_background: float = 0.6,
    device: Optional[torch.device] = None,
) -> Tensor:
    """
    按 GT 框与 LVIS 类别频率做非均匀掩码：Rare 区中等掩码，Common/Frequent 区低或零，背景高掩码。
    batch_inputs: (N, 3, H, W)
    batch_data_samples: list of DetDataSample，每项含 gt_instances.bboxes (tensor), gt_instances.labels (tensor)
    category_id_to_freq: category_id -> 'r'|'c'|'f'
    returns: mask (N, H_p, W_p), 1 = masked
    """
    N, _, H, W = batch_inputs.shape
    H_p = H // patch_size
    W_p = W // patch_size
    if device is None:
        device = batch_inputs.device
    freq_priority = {'r': 3, 'c': 2, 'f': 1}
    ratio_map = {'r': mask_ratio_rare, 'c': mask_ratio_common, 'f': mask_ratio_frequent}
    mask = torch.zeros(N, H_p, W_p, device=device, dtype=torch.float32)
    for i in range(N):
        zone_ratio = torch.full((H_p, W_p), mask_ratio_background, device=device)
        zone_prio = torch.zeros(H_p, W_p, device=device, dtype=torch.long)
        if hasattr(batch_data_samples[i], 'gt_instances'):
            gt = batch_data_samples[i].gt_instances
            bboxes = gt.bboxes.tensor if hasattr(gt.bboxes, 'tensor') else gt.bboxes
            labels = gt.labels
            if bboxes.numel() > 0:
                normalized = bboxes.max() <= 1.01
                for k in range(bboxes.shape[0]):
                    x1, y1, x2, y2 = bboxes[k].tolist()
                    if normalized:
                        px1 = max(0, int(x1 * W_p))
                        py1 = max(0, int(y1 * H_p))
                        px2 = min(W_p, int(x2 * W_p) + 1)
                        py2 = min(H_p, int(y2 * H_p) + 1)
                    else:
                        px1 = max(0, int(x1 / W * W_p))
                        py1 = max(0, int(y1 / H * H_p))
                        px2 = min(W_p, int(x2 / W * W_p) + 1)
                        py2 = min(H_p, int(y2 / H * H_p) + 1)
                    if px1 >= px2 or py1 >= py2:
                        continue
                    cat_id = int(labels[k].item()) if labels.dim() > 0 else int(labels[k])
                    freq = category_id_to_freq.get(cat_id, 'c')
                    prio = freq_priority.get(freq, 0)
                    r = ratio_map.get(freq, mask_ratio_common)
                    for py in range(py1, py2):
                        for px in range(px1, px2):
                            if prio >= zone_prio[py, px].item():
                                zone_prio[py, px] = prio
                                zone_ratio[py, px] = r
        for py in range(H_p):
            for px in range(W_p):
                if torch.rand(1, device=device).item() < zone_ratio[py, px].item():
                    mask[i, py, px] = 1
    return mask


def random_masking_2d(
    num_patches_h: int,
    num_patches_w: int,
    mask_ratio: float,
    batch_size: int,
    device: torch.device,
) -> Tensor:
    """
    Per-sample random masking; returns binary mask (0 = keep, 1 = remove).
    CNN uses spatial order, no ids_restore needed.
    returns: mask (N, H_p, W_p), H_p=num_patches_h, W_p=num_patches_w
    """
    L = num_patches_h * num_patches_w
    len_keep = int(L * (1 - mask_ratio))
    noise = torch.rand(batch_size, L, device=device)
    ids_shuffle = torch.argsort(noise, dim=1)
    # mask: 0 = keep, 1 = remove
    mask = torch.ones(batch_size, L, device=device)
    mask[:, :len_keep] = 0
    # unshuffle to spatial order (same as ids_restore in ViT, but we only need mask)
    ids_restore = torch.argsort(ids_shuffle, dim=1)
    mask = torch.gather(mask, dim=1, index=ids_restore)
    mask = mask.reshape(batch_size, num_patches_h, num_patches_w)
    return mask


def make_masked_image(
    imgs: Tensor,
    mask: Tensor,
    patch_size: int,
    fill_value: Union[float, None] = None,
) -> Tensor:
    """
    Zero out or fill masked patches in image (spatial mask).
    imgs: (N, 3, H, W)
    mask: (N, H_p, W_p), 1 = masked (to replace)
    returns: masked_imgs (N, 3, H, W)
    """
    N, _, H, W = imgs.shape
    p = patch_size
    H_p, W_p = mask.shape[1], mask.shape[2]
    if fill_value is None:
        fill_value = imgs.reshape(N, 3, -1).mean(dim=2, keepdim=True).unsqueeze(3)
    else:
        fill_value = torch.full((N, 3, 1, 1), fill_value, device=imgs.device, dtype=imgs.dtype)
    # mask per pixel: (N, H_p, W_p) -> (N, 1, H_p, W_p) -> repeat to (N, 1, H, W)
    mask_pixel = mask.unsqueeze(1).float()
    mask_pixel = torch.nn.functional.interpolate(
        mask_pixel, size=(H, W), mode='nearest'
    )
    masked_imgs = imgs * (1 - mask_pixel) + fill_value * mask_pixel
    return masked_imgs


def compute_mae_loss_on_masked_patches(
    pred: Tensor,
    target: Tensor,
    mask: Tensor,
    norm_pix: bool = False,
) -> Tensor:
    """
    MSE loss only on masked patches (mask == 1).
    pred: (N, L, P*P*3) or (N, P*P*3, H_p, W_p) - will be flattened to (N, L, D)
    target: (N, L, P*P*3) from patchify(imgs)
    mask: (N, H_p, W_p) or (N, L), 1 = masked
    """
    if pred.dim() == 4:
        N, D, H_p, W_p = pred.shape
        pred = pred.reshape(N, D, -1).permute(0, 2, 1)
    if mask.dim() == 3:
        mask = mask.reshape(mask.shape[0], -1)
    # mask: 0 = keep, 1 = remove -> we want loss on removed (mask == 1)
    if norm_pix:
        mean = target.mean(dim=-1, keepdim=True)
        var = target.var(dim=-1, keepdim=True) + 1e-6
        target = (target - mean) / var ** 0.5
    loss = (pred - target) ** 2
    loss = loss.mean(dim=-1)
    loss = (loss * mask).sum() / mask.sum().clamp(min=1)
    return loss


def downsample_mask_for_backbone(
    mask: Tensor,
    strides: Tuple[int, ...] = (8, 16, 32),
    img_size: Union[int, Tuple[int, int]] = 640,
) -> Tuple[Tensor, ...]:
    """
    Downsample/upsample patch-level mask to each backbone feature resolution.
    mask: (N, H_p, W_p) e.g. (N, 40, 40) for 640/16
    Returns list of masks (N, 1, H_i, W_i) for multiplying with features.
    Mask value 1 = masked (will be zeroed in SparK).
    """
    N, H_p, W_p = mask.shape
    if isinstance(img_size, (list, tuple)):
        img_h, img_w = img_size[0], img_size[1]
    else:
        img_h = img_w = img_size
    out = []
    for s in strides:
        h = img_h // s
        w = img_w // s
        mask_s = torch.nn.functional.interpolate(
            mask.unsqueeze(1).float(),
            size=(h, w),
            mode='nearest',
        )
        out.append(mask_s)
    return tuple(out)


def apply_spark_mask(
    img_feats: Tuple[Tensor, ...],
    mask: Tensor,
    strides: Union[Tuple[int, ...], None] = (8, 16, 32),
    img_size: Union[int, Tuple[int, int], None] = 640,
    mask_tokens: Optional[List[Tensor]] = None,
) -> Tuple[Tensor, ...]:
    """
    SparK-style: masked regions either zeroed or filled with learnable token.
    img_feats: tuple of (N, C_i, H_i, W_i) at each stride
    mask: (N, H_p, W_p), 1 = masked.
    mask_tokens: optional list of (1, C_i, 1, 1) per level; if given, use
        feat * (1 - mask_s) + mask_tokens[i] * mask_s (learnable token); else zero.
    """
    out = []
    for i, feat in enumerate(img_feats):
        _, _, h, w = feat.shape
        mask_s = torch.nn.functional.interpolate(
            mask.unsqueeze(1).float(),
            size=(h, w),
            mode='nearest',
        )
        if mask_tokens is not None and i < len(mask_tokens):
            tok = mask_tokens[i].to(feat.dtype).to(feat.device)
            out.append(feat * (1.0 - mask_s) + tok * mask_s)
        else:
            out.append(feat * (1.0 - mask_s))
    return tuple(out)
