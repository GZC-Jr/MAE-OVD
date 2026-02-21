"""
IR-IP: GAP(F5), MMA(Q=y, K,V=GAP(F5)), Y; F'_5 = y * F5.
输入 F5 (B,256,H5,W5), y (B,256). 输出 Y (B,256), F'_5 (B,256,H5,W5).
"""
import torch
import torch.nn as nn


class IRIP(nn.Module):
    """Instance-Refined Implicit Prompting. 占位，待实现 MMA + F'_5."""

    def __init__(self, feat_channels=256, text_dim=256):
        super().__init__()
        self.feat_channels = feat_channels
        self.text_dim = text_dim
        self.gap = nn.AdaptiveAvgPool2d(1)
        # TODO: MMA (Q=y, K,V=GAP(F5)) -> Y; F'_5 = y * F5

    def forward(self, f5, y):
        """
        f5: (B, 256, H5, W5), y: (B, 256)
        return: Y (B, 256), f5_prime (B, 256, H5, W5)
        """
        raise NotImplementedError("TODO: GAP + MMA + residual -> Y; y*F5 -> F'_5")
