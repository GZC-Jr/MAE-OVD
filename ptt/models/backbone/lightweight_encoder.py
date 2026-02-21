"""
Lightweight Encoder: 多尺度输出 F3(64), F4(128), F5(256).
可选 MobileNetV3-Small / ShuffleNetV2 多尺度适配.
"""
import torch.nn as nn


class LightweightEncoder(nn.Module):
    """占位：输出 [F3, F4, F5]，通道 64, 128, 256."""

    def __init__(self, in_channels=3, out_channels=(64, 128, 256)):
        super().__init__()
        self.out_channels = list(out_channels)

    def forward(self, x):
        raise NotImplementedError("TODO: 实现多尺度 backbone (MobileNetV3 / ShuffleNetV2)")
