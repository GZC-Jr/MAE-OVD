"""
T-SSG: Concat(Fi,Fj)->Conv1x1->Sigmoid->M_ij; Y->Linear->γ; F^y_i = (Fi*γ*M_ij)+Fi.
ONNX 友好：仅 Conv2d, Linear, Sigmoid, Mul, Add.
"""
import torch
import torch.nn as nn


class TSSG(nn.Module):
    """Tracking-Specific Spatial-Semantic Gating. 占位，待实现空间+通道门控."""

    def __init__(self, c_i, c_j, text_dim=256):
        super().__init__()
        self.c_i = c_i
        # 空间: Concat(Fi,Fj) -> Conv1x1 -> 1ch -> Sigmoid -> M_ij
        self.spatial_conv = nn.Conv2d(c_i + c_j, 1, 1)
        # 通道: Y -> Linear -> c_i -> γ
        self.channel_fc = nn.Linear(text_dim, c_i)

    def forward(self, f_i, f_j, y):
        """
        f_i: (B, c_i, H, W), f_j: (B, c_j, H, W), y: (B, 256)
        return: F^y_i (B, c_i, H, W)
        """
        raise NotImplementedError("TODO: align f_j, concat->M_ij; γ; (Fi*γ*M_ij)+Fi")
