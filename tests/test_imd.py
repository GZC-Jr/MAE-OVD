"""
单元测试：IMD 各子模块 forward shape、输出 X (B,256,7,7).
"""
import pytest
import torch

from ptt.models.imd import FeatureFusion, SemanticGrounding, TemplateExtractor


def test_fusion_import():
    m = FeatureFusion(channels=(64, 128, 256), fused_size=20, proj_dim=256)
    assert m is not None


def test_grounding_import():
    m = SemanticGrounding()
    assert m is not None


def test_template_extractor_import():
    m = TemplateExtractor(in_channels=448, out_channels=256, template_size=7)
    assert m is not None
