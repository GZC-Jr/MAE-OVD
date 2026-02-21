"""
Template Extractor: Centroid from M_A (Argmax/Soft-Argmax), 7×7 crop + MLP/Conv -> X (256×7×7).
"""
import torch
import torch.nn as nn


class TemplateExtractor(nn.Module):
    """占位：从 M_A 取中心，截取 7×7 区域，输出 X (B, 256, 7, 7)."""

    def __init__(self, in_channels=448, out_channels=256, template_size=7):
        super().__init__()
        self.template_size = template_size
        self.out_channels = out_channels
        # TODO: 2 层轻量 MLP/Conv

    def forward(self, f_target, m_a):
        """
        f_target: (B, C, H, W), m_a: (B, 1, H, W)
        return: X (B, 256, 7, 7)
        """
        raise NotImplementedError("TODO: centroid from M_A; 7×7 crop; MLP/Conv -> X")
