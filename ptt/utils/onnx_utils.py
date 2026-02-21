"""
ONNX 友好检查：无 einsum、关键路径无动态 shape 等，便于 RK3588 NPU.
"""
import torch.nn as nn


def check_onnx_friendly(module):
    """
    占位：遍历 module 或 trace，检查是否含 einsum / 动态 shape 等.
    """
    # TODO: 简单检查或 torch.jit.trace 试导出
    return True
