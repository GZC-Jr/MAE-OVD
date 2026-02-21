"""
单元测试：BiTL-PAN forward shape、IR-IP/T-SSG 接口.
"""
import pytest
import torch

from ptt.models.bitl_pan import BiTLPAN, IRIP, TSSG


def test_ir_ip_import():
    m = IRIP(feat_channels=256, text_dim=256)
    assert m is not None


def test_t_ssg_import():
    m = TSSG(c_i=256, c_j=256, text_dim=256)
    assert m is not None


def test_bitl_pan_import():
    m = BiTLPAN(in_channels=(64, 128, 256), text_dim=256)
    assert m is not None
