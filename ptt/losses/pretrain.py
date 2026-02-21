"""
预训练 Loss: M_raw 与 GT Box 产生的 Binary Mask 计算 BCE.
"""
import torch
import torch.nn as nn


def pretrain_loss(m_raw, gt_mask, reduction="mean"):
    """
    m_raw: (B, 1, H, W) 原始相似度热图
    gt_mask: (B, 1, H, W) 由 GT Box 生成的二值 mask
    """
    # 占位
    raise NotImplementedError("TODO: BCE(sigmoid(m_raw), gt_mask)")
