"""
Box Head: 响应图 -> bbox. 可复用/适配 NanoTrack BAN 的 bbox 分支.
"""
import torch
import torch.nn as nn


class BoxHead(nn.Module):
    """占位：响应图 -> 4 通道 bbox 偏移."""

    def __init__(self, in_channels=256, out_channels=4):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, response_map):
        """response_map: (B, C, H, W) -> (B, 4, H, W)"""
        raise NotImplementedError("TODO: 与 NanoTrack bbox_tower 对齐")
