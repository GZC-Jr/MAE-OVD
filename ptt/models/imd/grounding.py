"""
Semantic Grounding: M_raw = F_proj·Y_proj^T, M_A = Sigmoid(M_raw), F_target = F_fused * M_A.
"""
import torch
import torch.nn as nn


class SemanticGrounding(nn.Module):
    """占位：相似度热图 + 加权特征."""

    def __init__(self):
        super().__init__()

    def forward(self, f_proj, y_proj, f_fused):
        """
        f_proj: (B, 256, H, W), y_proj: (B, 256), f_fused: (B, 448, H, W)
        return: M_raw, M_A, F_target
        """
        raise NotImplementedError("TODO: M_raw=matmul; M_A=sigmoid; F_target=F_fused*M_A")
