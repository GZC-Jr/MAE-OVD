"""Gradient-path regression tests for TesseraPAN residual modules."""
from __future__ import annotations

import torch

from maeovd.models.necks.tessera_pan import CMB, TIA, VLGCSP, ToASAG
from yolo_world.models.layers.yolo_bricks import (
    MaxSigmoidCSPLayerWithTwoConv,
)


def _grad_norm(parameter: torch.nn.Parameter) -> float:
    if parameter.grad is None:
        return 0.0
    return float(parameter.grad.abs().sum())


def _random_projection_loss(outputs) -> torch.Tensor:
    if isinstance(outputs, torch.Tensor):
        outputs = (outputs,)
    return sum((output * torch.randn_like(output)).sum()
               for output in outputs)


def _optimisation_step(module: torch.nn.Module, outputs) -> None:
    optimizer = torch.optim.SGD(module.parameters(), lr=0.05)
    _random_projection_loss(outputs).backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)


def test_toa_sag_is_exact_identity_then_activates() -> None:
    torch.manual_seed(10)
    module = ToASAG(visual_dim=8, text_dim=12, num_anchors=4)
    x = torch.randn(2, 8, 6, 6)
    text = torch.randn(2, 5, 12)

    initial = module(x, text)
    torch.testing.assert_close(initial, x, rtol=0, atol=0)
    _optimisation_step(module, initial)

    assert module.scale.abs().item() > 0
    activated = module(x, text)
    assert not torch.equal(activated, x)
    _random_projection_loss(activated).backward()
    assert _grad_norm(module.anchor_proj.weight) > 0
    assert _grad_norm(module.visual_to_anchor.weight) > 0


def test_cmb_is_exact_identity_then_activates() -> None:
    torch.manual_seed(11)
    module = CMB(c_a=8, c_b=16, text_dim=12, reduction=2)
    feat_a = torch.randn(2, 8, 8, 8)
    feat_b = torch.randn(2, 16, 4, 4)
    text = torch.randn(2, 5, 12)

    initial = module(feat_a, feat_b, text)
    torch.testing.assert_close(initial[0], feat_a, rtol=0, atol=0)
    torch.testing.assert_close(initial[1], feat_b, rtol=0, atol=0)
    _optimisation_step(module, initial)

    assert torch.count_nonzero(module.scale).item() == 2
    activated = module(feat_a, feat_b, text)
    assert not torch.equal(activated[0], feat_a)
    assert not torch.equal(activated[1], feat_b)
    _random_projection_loss(activated).backward()
    assert _grad_norm(module.fuse_low.weight) > 0
    assert _grad_norm(module.fuse_high.weight) > 0
    assert _grad_norm(module.gate_low.weight) > 0
    assert _grad_norm(module.gate_high.weight) > 0


def test_vlg_csp_matches_parent_then_activates_both_residuals() -> None:
    torch.manual_seed(12)
    module = VLGCSP(
        in_channels=16,
        out_channels=16,
        guide_channels=16,
        embed_channels=8,
        num_heads=2,
        num_blocks=1,
        add_identity=False,
        num_anchors=4,
        num_text_layers=1,
        txt_num_heads=2,
    )
    module.eval()
    x = torch.randn(2, 16, 8, 8)
    guide = torch.randn(2, 5, 16)

    with torch.no_grad():
        parent = MaxSigmoidCSPLayerWithTwoConv.forward(module, x, guide)
        initial = module(x, guide)
    torch.testing.assert_close(initial, parent, rtol=0, atol=0)

    initial = module(x, guide)
    _optimisation_step(module, initial)
    assert module.toa_sag.scale.abs().item() > 0
    assert _grad_norm(module.out_proj.weight) == 0

    activated = module(x, guide)
    assert not torch.equal(activated, parent)
    _random_projection_loss(activated).backward()
    assert _grad_norm(module.toa_sag.anchor_proj.weight) > 0
    assert _grad_norm(module.txt_in.weight) > 0
    assert any(_grad_norm(parameter) > 0
               for parameter in module.txt_blocks.parameters())


def test_vlg_csp_attention_gate_is_bounded() -> None:
    torch.manual_seed(14)
    module = VLGCSP(
        in_channels=16,
        out_channels=16,
        guide_channels=16,
        embed_channels=8,
        num_heads=2,
        num_blocks=1,
        add_identity=False,
        num_anchors=4,
        num_text_layers=1,
        txt_num_heads=2,
        residual_mode='attention_gated',
        residual_gain=0.1,
    )
    module.eval()
    with torch.no_grad():
        module.out_proj.weight.fill_(0.5)
    x = torch.randn(2, 16, 8, 8)
    guide = torch.randn(2, 5, 16)

    with torch.no_grad():
        multiplier = module.text_multiplier(guide)
        gated = module(x, guide)

    assert multiplier.shape == (2, module.mid_channels, 1, 1)
    assert multiplier.min() >= 0.9
    assert multiplier.max() <= 1.1
    assert not torch.equal(gated, MaxSigmoidCSPLayerWithTwoConv.forward(
        module, x, guide))


def test_tia_is_exact_identity_then_activates() -> None:
    torch.manual_seed(13)
    module = TIA(
        image_channels=(8, 12, 16),
        text_channels=16,
        embed_channels=8,
        pool_sizes=(3, 2, 1),
        num_heads=2,
    )
    text = torch.randn(2, 5, 16)
    image_feats = (
        torch.randn(2, 8, 8, 8),
        torch.randn(2, 12, 4, 4),
        torch.randn(2, 16, 2, 2),
    )

    initial = module(text, image_feats)
    torch.testing.assert_close(initial, text, rtol=0, atol=0)
    _optimisation_step(module, initial)

    assert module.scale.abs().item() > 0
    assert torch.count_nonzero(module.out.weight).item() > 0
    activated = module(text, image_feats)
    assert not torch.equal(activated, text)
    _random_projection_loss(activated).backward()
    assert _grad_norm(module.affinity_k.weight) > 0
    assert _grad_norm(module.affinity_v.weight) > 0
    assert _grad_norm(module.proj[0].conv.weight) > 0
