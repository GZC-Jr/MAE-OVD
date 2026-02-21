"""
F^y_3, F^y_4, F^y_5 resize->20×20 Concat->F_fused (B,448,20,20);
Conv1x1->F_proj (B,256,20,20); Y->Linear->Y_proj (B,256).
"""
import torch
import torch.nn as nn


class FeatureFusion(nn.Module):
    """占位：多尺度特征 resize 后 Concat + 投影."""

    def __init__(self, channels=(64, 128, 256), fused_size=20, proj_dim=256):
        super().__init__()
        self.fused_channels = sum(channels)  # 448
        self.proj = nn.Conv2d(self.fused_channels, proj_dim, 1)
        self.y_proj = nn.Linear(proj_dim, proj_dim)
        self.fused_size = fused_size
        self.proj_dim = proj_dim

    def forward(self, f3, f4, f5, y):
        """return F_fused, F_proj, Y_proj."""
        raise NotImplementedError("TODO: resize to fused_size, concat, project")
