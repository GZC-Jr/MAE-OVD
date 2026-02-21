"""
互相关: conv2d(Z_t, X)，template 作 kernel，search 作 input.
与 NanoTrack xcorr 对齐，输出 response map.
"""
import torch
import torch.nn.functional as F


def correlation(z_t, x_template):
    """
    z_t: (B, 256, 20, 20) 搜索特征
    x_template: (B, 256, 7, 7) 模板
    return: response (B, 256, 14, 14) 或等价形状，待与 NanoTrack 对齐
    """
    # 占位：F.conv2d(z_t, x_template) 风格，batch 维需 group 处理
    raise NotImplementedError("TODO: 封装 F.conv2d / xcorr_fast 与 NanoTrack 一致")
