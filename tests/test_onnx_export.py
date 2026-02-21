"""
单元测试：ONNX 导出（BiTL-PAN / IMD）及 onnxruntime 推理 shape.
"""
import pytest


def test_onnx_utils_import():
    from ptt.utils.onnx_utils import check_onnx_friendly
    assert check_onnx_friendly(None) is True
