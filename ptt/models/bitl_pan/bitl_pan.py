"""
BiTL-PAN: IR-IP + 3×T-SSG，top-down + bottom-up.
输入 img_feats=[F3,F4,F5], txt_embed y. 输出 F^y_3, F^y_4, F^y_5.
"""
import torch
import torch.nn as nn

from .ir_ip import IRIP
from .t_ssg import TSSG


class BiTLPAN(nn.Module):
    """双向语义增强流. 占位，待组装 IR-IP + 3×T-SSG + top-down/bottom-up."""

    def __init__(self, in_channels=(64, 128, 256), text_dim=256):
        super().__init__()
        self.in_channels = list(in_channels)
        self.text_dim = text_dim
        self.ir_ip = IRIP(feat_channels=in_channels[2], text_dim=text_dim)
        # TODO: 3×T-SSG, upsample, downsample

    def forward(self, img_feats, txt_embed):
        """
        img_feats: [F3, F4, F5], txt_embed: (B, 256)
        return: (F^y_3, F^y_4, F^y_5)
        """
        raise NotImplementedError("TODO: IR-IP -> Y,F'_5; top-down; bottom-up")
