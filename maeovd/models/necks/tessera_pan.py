"""TesseraPAN: Text-as-anchor Path Aggregation Network for OVD.

Four new modules layered ON TOP of an unmodified YOLOWorldPAFPN topology,
all initialised to be **exactly identity at epoch 0** so the training starts
at the YOLO-World v2-l baseline of 0.346 LVIS AP.

Design philosophy: "text-as-anchor".
    RepVL-PAN treats text as a passive guide that the visual features query.
    TesseraPAN treats text as a set of spatial anchors that actively pull
    visual features toward the most semantically aligned anchor.

The four modules:
    * ToA-SAG (Text-Oriented Spatial Anchor Gate)
          Per-pixel soft assignment of visual tokens to K semantic anchors.
          Lives in parallel with ``MaxSigmoidAttnBlock`` (re-parameterisable).
    * CMB   (Cross-scale Modulation Bridge)
          Bi-directional message passing between adjacent scales.
    * VLG-CSP (Vision-Language Gated CSP)
          Subclass of ``MaxSigmoidCSPLayerWithTwoConv`` -- preserves all
          submodule names so the YOLO-World checkpoint keys load unchanged.
          Adds a textual self-attention stream as a residual on the CSP output.
    * TIA   (Text-Image Affinity Aggregator)
          Multi-scale visual pool -> text self-attention -> cross-modal
          attention. Replaces ``ImagePoolingAttentionModule``.

Topology: identical to ``YOLOWorldPAFPN``. All submodules are renamed to
``embedding_layers / up_interp / down_proj / fuse_td_blocks /
fuse_bu_blocks / head_ready_proj / tessera_text_anchor``. A
``load_state_dict`` hook remaps YOLO-World ckpt keys transparently.

Registered as ``TesseraPAN`` in mmengine, drop-in replacement for
``YOLOWorldPAFPN`` in any YOLO-World v2-l config (one-line diff).
"""
from __future__ import annotations

import math
from collections import OrderedDict
from typing import List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import ConvModule
from mmengine.model import BaseModule
from mmyolo.models.utils import make_divisible, make_round
from mmyolo.registry import MODELS
from torch import Tensor
from torch.nn.modules.batchnorm import _BatchNorm

from yolo_world.models.layers.yolo_bricks import MaxSigmoidCSPLayerWithTwoConv


def _validate_text_features(text: Tensor,
                            channels: int,
                            batch_size: Optional[int] = None,
                            name: str = 'text') -> None:
    """Validate the common ``(B, L, D)`` text-feature contract."""
    if text.ndim != 3:
        raise ValueError(
            f'{name} must have shape (B, L, D); got {tuple(text.shape)}')
    if text.shape[1] == 0:
        raise ValueError(f'{name} must contain at least one token')
    if text.shape[2] != channels:
        raise ValueError(
            f'{name} must have {channels} channels; got {text.shape[2]}')
    if batch_size is not None and text.shape[0] != batch_size:
        raise ValueError(
            f'{name} batch size {text.shape[0]} does not match '
            f'image batch size {batch_size}')


def _validate_image_feature(feature: Tensor,
                            channels: int,
                            name: str) -> None:
    """Validate the common ``(B, C, H, W)`` image-feature contract."""
    if feature.ndim != 4:
        raise ValueError(
            f'{name} must have shape (B, C, H, W); '
            f'got {tuple(feature.shape)}')
    if feature.shape[1] != channels:
        raise ValueError(
            f'{name} must have {channels} channels; got {feature.shape[1]}')
    if feature.shape[2] == 0 or feature.shape[3] == 0:
        raise ValueError(f'{name} must have non-empty spatial dimensions')


# ---------------------------------------------------------------------------
# Module 1: ToA-SAG (Text-Oriented Spatial Anchor Gate)
# ---------------------------------------------------------------------------
@MODELS.register_module()
class ToASAG(BaseModule):
    """Text-Oriented Spatial Anchor Gate (residual companion to MaxSigmoid).

    Per-pixel soft assignment of visual tokens to ``num_anchors`` semantic
    anchors derived from the text embedding.

    Forward:
        out = x + scale * sum_k softmax_k(visual_to_anchor(x)) * anchor_k

    Mathematical guarantee:
        ``scale = 0`` so ``out = x`` at epoch 0, regardless of random init.
        The non-zero anchor branch gives ``scale`` a gradient immediately;
        after its first update, gradients also reach the branch weights.
    """

    def __init__(self,
                 visual_dim: int,
                 text_dim: int,
                 num_anchors: int = 8,
                 init_cfg=None) -> None:
        super().__init__(init_cfg)
        self.visual_dim = int(visual_dim)
        self.text_dim = int(text_dim)
        self.num_anchors = int(num_anchors)
        if self.visual_dim <= 0 or self.text_dim <= 0:
            raise ValueError('ToA-SAG channel dimensions must be positive')
        if self.num_anchors <= 0:
            raise ValueError('ToA-SAG num_anchors must be positive')
        self.anchor_proj = nn.Linear(
            self.text_dim, self.num_anchors * self.visual_dim, bias=False)
        nn.init.normal_(self.anchor_proj.weight, mean=0.0, std=0.02)
        self.visual_to_anchor = nn.Conv2d(
            self.visual_dim, self.num_anchors, 1, bias=True)
        # The branch itself is non-zero, so ``scale`` can receive a gradient
        # while its zero value keeps the initial forward exactly unchanged.
        self.scale = nn.Parameter(torch.full((1,), 0.0))

    def residual(self, x: Tensor, text: Tensor) -> Tensor:
        """Return the gated anchor correction without the identity path."""
        # x: (B, C, H, W) ; text: (B, L, D_text)
        _validate_image_feature(x, self.visual_dim, 'x')
        _validate_text_features(text, self.text_dim, x.shape[0])
        if x.device != text.device:
            raise ValueError('x and text must be on the same device')
        batch_size, channels, height, width = x.shape
        text_pool = text.mean(dim=1)                                # (B, D_text)
        anchor = self.anchor_proj(text_pool).view(
            batch_size, self.num_anchors, self.visual_dim)
        affinity = self.visual_to_anchor(x).softmax(dim=1)          # (B, K, H, W)
        # BMM avoids materialising the former (B, K, C, H, W) product.
        mod = torch.bmm(
            anchor.transpose(1, 2), affinity.flatten(2)).view(
                batch_size, channels, height, width)
        return self.scale * mod

    def forward(self, x: Tensor, text: Tensor) -> Tensor:
        return x + self.residual(x, text)


# ---------------------------------------------------------------------------
# Module 2: CMB (Cross-scale Modulation Bridge)
# ---------------------------------------------------------------------------
@MODELS.register_module()
class CMB(BaseModule):
    """Cross-scale Modulation Bridge.

    Bi-directional message passing between two adjacent feature scales,
    gated by text-conditional channel gates. ``scale = 0`` initialisation
    guarantees ``out_a == feat_a`` and ``out_b == feat_b`` at epoch 0.
    """

    def __init__(self,
                 c_a: int,
                 c_b: int,
                 text_dim: int,
                 reduction: int = 4,
                 init_cfg=None) -> None:
        super().__init__(init_cfg)
        self.c_a = int(c_a)
        self.c_b = int(c_b)
        self.text_dim = int(text_dim)
        reduction = int(reduction)
        if self.c_a <= 0 or self.c_b <= 0 or self.text_dim <= 0:
            raise ValueError('CMB channel dimensions must be positive')
        if reduction <= 0:
            raise ValueError('CMB reduction must be positive')
        mid_a = max(self.c_a // reduction, 8)
        mid_b = max(self.c_b // reduction, 8)
        self.low_to_mid = nn.Conv2d(self.c_a, mid_a, 1, bias=False)
        self.high_to_mid = nn.Conv2d(self.c_b, mid_b, 1, bias=False)
        self.low_to_high = nn.Conv2d(self.c_a, mid_b, 1, bias=False)
        self.high_to_low = nn.Conv2d(self.c_b, mid_a, 1, bias=False)
        self.fuse_low = nn.Conv2d(mid_a * 2, self.c_a, 1, bias=False)
        self.fuse_high = nn.Conv2d(mid_b * 2, self.c_b, 1, bias=False)
        self.gate_low = nn.Linear(self.text_dim, mid_a)
        self.gate_high = nn.Linear(self.text_dim, mid_b)
        # The residual scale below already guarantees exact identity at init.
        # Start gates at sigmoid(0)=0.5, where their derivatives are maximal;
        # large constant logits would saturate and make every channel equal.
        for m in [self.gate_low, self.gate_high]:
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        # ``scale = 0`` so ``out_a == feat_a`` and ``out_b == feat_b`` at
        # epoch 0. ``TesseraParamwiseWarmup`` ramps the absolute ``lr`` of
        # new params (including this ``scale``) from 0, so ``scale`` picks
        # up gradient as soon as the warmup ends and grows smoothly
        # without disturbing the YOLO-World baseline during freeze+ramp.
        self.scale = nn.Parameter(torch.full((2,), 0.0))

    def forward(self, feat_a: Tensor, feat_b: Tensor,
                text: Tensor) -> Tuple[Tensor, Tensor]:
        # feat_a, feat_b: (B, C_i, H_i, W_i). Align spatial sizes to the
        # smaller of the two for cross-scale message passing, then
        # interpolate the fusion outputs back to native resolution.
        _validate_image_feature(feat_a, self.c_a, 'feat_a')
        _validate_image_feature(feat_b, self.c_b, 'feat_b')
        _validate_text_features(text, self.text_dim, feat_a.shape[0])
        if feat_b.shape[0] != feat_a.shape[0]:
            raise ValueError('feat_a and feat_b batch sizes must match')
        if feat_a.device != feat_b.device or feat_a.device != text.device:
            raise ValueError('CMB inputs must be on the same device')
        target_hw = (min(feat_a.shape[-2], feat_b.shape[-2]),
                     min(feat_a.shape[-1], feat_b.shape[-1]))
        feat_a_s = feat_a if feat_a.shape[-2:] == target_hw else F.interpolate(
            feat_a, size=target_hw, mode='bilinear', align_corners=False)
        feat_b_s = feat_b if feat_b.shape[-2:] == target_hw else F.interpolate(
            feat_b, size=target_hw, mode='bilinear', align_corners=False)
        text_pool = text.mean(dim=1)                                # (B, D_text)
        g_a = torch.sigmoid(
            self.gate_low(text_pool).unsqueeze(-1).unsqueeze(-1))
        g_b = torch.sigmoid(
            self.gate_high(text_pool).unsqueeze(-1).unsqueeze(-1))
        a_mid = self.low_to_mid(feat_a_s)
        b_mid = self.high_to_mid(feat_b_s)
        ctx_a = self.high_to_low(feat_b_s)
        ctx_b = self.low_to_high(feat_a_s)
        out_a = self.fuse_low(torch.cat([a_mid * g_a, ctx_a], 1))
        out_b = self.fuse_high(torch.cat([b_mid * g_b, ctx_b], 1))
        if feat_a.shape[-2:] != out_a.shape[-2:]:
            out_a = F.interpolate(out_a, size=feat_a.shape[-2:],
                                  mode='bilinear', align_corners=False)
        if feat_b.shape[-2:] != out_b.shape[-2:]:
            out_b = F.interpolate(out_b, size=feat_b.shape[-2:],
                                  mode='bilinear', align_corners=False)
        return (feat_a + self.scale[0] * out_a,
                feat_b + self.scale[1] * out_b)


# ---------------------------------------------------------------------------
# Module 3: VLG-CSP (Vision-Language Gated CSP)
#
# Subclass of MaxSigmoidCSPLayerWithTwoConv: PRESERVES all submodule names
# (``main_conv``, ``blocks``, ``final_conv``, ``attn_block``) so the
# YOLO-World checkpoint loads unchanged. Adds a textual self-attention
# stream as a residual on top.
# ---------------------------------------------------------------------------
@MODELS.register_module()
class VLGCSP(MaxSigmoidCSPLayerWithTwoConv):
    """Vision-Language Gated CSP block.

    Inherits ``MaxSigmoidCSPLayerWithTwoConv`` so the original submodule
    structure (``main_conv`` / ``blocks`` / ``final_conv`` / ``attn_block``)
    is bit-identical -- the YOLO-World checkpoint loads as-is.

    Adds:
        * ``toa_sag``: semantic-anchor routing in parallel with the inherited
          ``MaxSigmoidAttnBlock``.
        * ``txt_in`` + ``txt_blocks``: per-token self-attention over the
          multi-class text tokens.
        * A bounded text-conditioned channel gate over the inherited
          language-attention slice before ``final_conv``. Legacy whole-output
          gated and additive modes remain available for smoke reproduction.

    Mathematical guarantee (training start point = YOLO-World baseline):
        ``out_proj`` weights are init=0, so the textual contribution to the
        residual is exactly zero at epoch 0.
        Output at epoch 0 = output of inherited ``MaxSigmoidCSPLayerWithTwoConv``
        = bit-identical to RepVL-PAN's CSP block.
    """

    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 guide_channels: int,
                 embed_channels: int,
                 num_heads: int = 1,
                 expand_ratio: float = 0.5,
                 num_blocks: int = 1,
                 with_scale: bool = False,
                 add_identity: bool = True,
                 conv_cfg=None,
                 norm_cfg: dict = dict(type='BN',
                                       momentum=0.03, eps=0.001),
                 act_cfg: dict = dict(type='SiLU', inplace=True),
                 init_cfg=None,
                 use_einsum: bool = True,
                 num_anchors: int = 8,
                 num_text_layers: int = 1,
                 txt_num_heads: int = 4,
                 residual_mode: str = 'attention_gated',
                 residual_gain: float = 0.1) -> None:
        # Initialise the inherited MaxSigmoidCSPLayerWithTwoConv -- this
        # builds main_conv, blocks, final_conv, attn_block.
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            guide_channels=guide_channels,
            embed_channels=embed_channels,
            num_heads=num_heads,
            expand_ratio=expand_ratio,
            num_blocks=num_blocks,
            with_scale=with_scale,
            add_identity=add_identity,
            conv_cfg=conv_cfg,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg,
            init_cfg=init_cfg,
            use_einsum=use_einsum,
        )
        self.in_channels = int(in_channels)
        self.guide_channels = int(guide_channels)
        self.mid_channels = int(out_channels * expand_ratio)
        if residual_mode not in ('attention_gated', 'gated', 'additive'):
            raise ValueError(
                f'unknown VLG-CSP residual mode: {residual_mode!r}')
        if not math.isfinite(residual_gain) or residual_gain <= 0:
            raise ValueError(
                'VLG-CSP residual_gain must be finite and positive')
        if num_text_layers < 0:
            raise ValueError('VLG-CSP num_text_layers cannot be negative')
        if txt_num_heads <= 0 or self.mid_channels % txt_num_heads:
            raise ValueError(
                'VLG-CSP mid channels must be divisible by txt_num_heads')
        self.residual_mode = residual_mode
        self.residual_gain = float(residual_gain)

        # Parallel residual companion to the inherited attention block.
        # Its scale starts at zero, so intercepting the attention path below
        # does not change any checkpoint-loaded RepVL-PAN computation.
        self.toa_sag = ToASAG(
            visual_dim=self.mid_channels,
            text_dim=guide_channels,
            num_anchors=num_anchors)

        # ----- New textual self-attention stream (init=0 contribution) -----
        # ``txt_in`` initialised to a small std so the textual path has
        # non-degenerate activations to backprop through, but ``out_proj``
        # is zero so the final delta added to the CSP output is exactly
        # 0 at iter 0 -> output is bit-identical to inherited CSP.
        self.txt_in = nn.Linear(guide_channels, self.mid_channels,
                                bias=False)
        nn.init.normal_(self.txt_in.weight, mean=0.0, std=1e-3)
        self.txt_blocks = nn.ModuleList()
        for _ in range(num_text_layers):
            self.txt_blocks.append(
                nn.TransformerEncoderLayer(
                    d_model=self.mid_channels,
                    nhead=txt_num_heads,
                    dim_feedforward=self.mid_channels * 2,
                    dropout=0.0,
                    batch_first=True,
                    activation='gelu',
                    norm_first=False))
        # ``out_proj`` stays zero so the textual delta into the CSP output
        # is exactly zero at epoch 0 -- the visual-side weights still start
        # at the YOLO-World baseline. (Tiny txt_in is balanced by zero
        # out_proj, so net contribution = 0 at init.)
        gate_channels = (self.mid_channels
                         if residual_mode == 'attention_gated'
                         else out_channels)
        self.out_proj = nn.Linear(self.mid_channels, gate_channels, bias=False)
        nn.init.zeros_(self.out_proj.weight)

    def _text_delta(self, guide: Tensor) -> Tensor:
        """Return the pooled text projection as a broadcastable tensor."""
        _validate_text_features(guide, self.guide_channels, name='guide')
        z = self.txt_in(guide)                                      # (B, L, mid)
        for blk in self.txt_blocks:
            z = blk(z)                                              # (B, L, mid)
        z_pool = z.max(dim=1).values                                # (B, mid)
        return self.out_proj(z_pool).unsqueeze(-1).unsqueeze(-1)

    def text_multiplier(self, guide: Tensor) -> Tensor:
        """Return the bounded, identity-centred multiplicative text gate."""
        return 1.0 + self.residual_gain * torch.tanh(
            self._text_delta(guide))

    def forward(self, x: Tensor, guide: Tensor) -> Tensor:
        # Reproduce the inherited CSP forward so ToA-SAG can run in parallel
        # with MaxSigmoidAttnBlock. With toa_sag.scale=0 this is operation-for-
        # operation equivalent to MaxSigmoidCSPLayerWithTwoConv.forward.
        _validate_image_feature(x, self.in_channels, 'x')
        _validate_text_features(guide, self.guide_channels, x.shape[0], 'guide')
        if x.device != guide.device:
            raise ValueError('x and guide must be on the same device')
        x_main = self.main_conv(x)
        x_main = list(x_main.split(
            (self.mid_channels, self.mid_channels), dim=1))
        x_main.extend(block(x_main[-1]) for block in self.blocks)
        attn = self.attn_block(x_main[-1], guide)
        attn = attn + self.toa_sag.residual(x_main[-1], guide)

        # The primary mode gates only the inherited language-attention slice
        # before final_conv. The visual CSP slices remain untouched. The
        # earlier whole-output gate and additive residual are retained as
        # historical modes for reproducing rejected smoke candidates.
        if self.residual_mode == 'attention_gated':
            attn = attn * self.text_multiplier(guide)
        x_main.append(attn)
        y_base = self.final_conv(torch.cat(x_main, dim=1))

        if self.residual_mode == 'additive':
            return y_base + self._text_delta(guide)
        if self.residual_mode == 'gated':
            delta = self._text_delta(guide)
            return y_base * (1.0 + self.residual_gain * torch.tanh(delta))
        return y_base


# ---------------------------------------------------------------------------
# Module 4: TIA (Text-Image Affinity Aggregator)
# ---------------------------------------------------------------------------
@MODELS.register_module()
class TIA(BaseModule):
    """Text-Image Affinity Aggregator.

    Multi-scale visual pooling (5x5 / 3x3 / 2x2 -> 38 tokens) +
    text self-attention + cross-modal attention. Returns a
    text-enhanced feature with the same shape as the input text.

    The residual scale is zero-initialised, so ``out == text`` at epoch 0.
    The output projection starts small but non-zero, which gives ``scale`` a
    first-step gradient; after that boundary opens, gradients reach the
    affinity and visual projections.
    """

    def __init__(self,
                 image_channels: Sequence[int],
                 text_channels: int,
                 embed_channels: int = 256,
                 pool_sizes: Sequence[int] = (5, 3, 2),
                 num_heads: int = 8,
                 init_cfg=None) -> None:
        super().__init__(init_cfg)
        self.image_channels = [int(channels) for channels in image_channels]
        self.text_channels = int(text_channels)
        self.embed_channels = int(embed_channels)
        self.pool_sizes = tuple(int(size) for size in pool_sizes)
        self.num_heads = int(num_heads)
        if not self.image_channels:
            raise ValueError('TIA requires at least one image feature')
        if len(self.image_channels) != len(self.pool_sizes):
            raise ValueError(
                'TIA image_channels and pool_sizes must have equal length')
        if (self.text_channels <= 0 or self.embed_channels <= 0
                or any(channels <= 0 for channels in self.image_channels)):
            raise ValueError('TIA channel dimensions must be positive')
        if any(size <= 0 for size in self.pool_sizes):
            raise ValueError('TIA pool sizes must be positive')
        if self.num_heads <= 0 or self.embed_channels % self.num_heads:
            raise ValueError(
                'TIA embed_channels must be divisible by num_heads')
        self.proj = nn.ModuleList([
            ConvModule(c, self.embed_channels, 1, act_cfg=None)
            for c in self.image_channels])
        self.txt_q = nn.Linear(self.text_channels, self.embed_channels)
        self.txt_in = nn.Linear(self.text_channels, self.embed_channels)
        self.affinity_k = nn.Linear(self.embed_channels, self.embed_channels)
        self.affinity_v = nn.Linear(self.embed_channels, self.embed_channels)
        self.txt_self = nn.MultiheadAttention(
            self.embed_channels, self.num_heads, dropout=0.0, batch_first=True)
        self.out = nn.Linear(self.embed_channels, self.text_channels)
        nn.init.normal_(self.out.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.out.bias)
        # The non-zero branch lets the zero residual boundary receive a
        # gradient immediately while preserving the exact baseline forward.
        self.scale = nn.Parameter(torch.zeros(1))

    def forward(self, text: Tensor,
                image_feats: Sequence[Tensor]) -> Tensor:
        # text: (B, L, D_text) ; image_feats: list of 3 (B, C_i, H_i, W_i)
        _validate_text_features(text, self.text_channels)
        if len(image_feats) != len(self.proj):
            raise ValueError(
                f'TIA expected {len(self.proj)} image features; '
                f'got {len(image_feats)}')
        for index, (feature, channels) in enumerate(
                zip(image_feats, self.image_channels)):
            _validate_image_feature(feature, channels,
                                    f'image_feats[{index}]')
            if feature.shape[0] != text.shape[0]:
                raise ValueError(
                    f'image_feats[{index}] batch size does not match text')
            if feature.device != text.device:
                raise ValueError(
                    f'image_feats[{index}] and text must be on the same device')
        # 1) Multi-scale pool -> 38 visual tokens.
        tokens = []
        for x, proj, ps in zip(image_feats, self.proj, self.pool_sizes):
            t = F.adaptive_max_pool2d(proj(x), ps)
            tokens.append(t.flatten(2).transpose(1, 2))
        v_tokens = torch.cat(tokens, dim=1)
        # 2) Text self-attention.
        q_txt = self.txt_q(text)
        k_txt = q_txt
        v_txt = self.txt_in(text)
        txt_enhanced, _ = self.txt_self(
            q_txt, k_txt, v_txt, need_weights=False)
        # 3) Cross-modal affinity.
        k_v = self.affinity_k(v_tokens)
        v_v = self.affinity_v(v_tokens)
        v_msg = F.scaled_dot_product_attention(
            txt_enhanced.unsqueeze(1),
            k_v.unsqueeze(1),
            v_v.unsqueeze(1),
            dropout_p=0.0,
            is_causal=False).squeeze(1)
        # 4) Zero residual scale -> identity at init.
        delta = self.out(v_msg)
        return text + self.scale * delta


# ---------------------------------------------------------------------------
# TesseraPAN: top-level neck
# ---------------------------------------------------------------------------
@MODELS.register_module()
class TesseraPAN(BaseModule):
    """Tessera Path Aggregation Network.

    Drop-in replacement for ``YOLOWorldPAFPN`` with:
        - Renamed submodules (embedding_layers / up_interp / down_proj /
          fuse_td_blocks / fuse_bu_blocks / head_ready_proj).
        - Cross-scale Modulation Bridges (CMB) at lateral junctions.
        - VLG-CSP blocks (which inherit MaxSigmoidCSPLayerWithTwoConv,
          so ckpt keys for ``main_conv / blocks / final_conv / attn_block``
          load unchanged).
        - TIA replacing ImagePoolingAttentionModule.
        - ``load_state_dict`` auto-remaps YOLO-World ckpt keys.

    Mathematical guarantee (training start point = YOLO-World baseline):
        All new ``scale`` parameters and new zero-init weights produce
        zero correction at epoch 0. The forward output at epoch 0 is
        numerically identical to RepVL-PAN's output at epoch 0.
    """

    # Mapping: YOLO-World ckpt key -> TesseraPAN key.
    # The legacy ckpt stores neck keys with the ``neck.`` prefix.
    # ``load_state_dict`` on the neck module sees raw keys WITHOUT
    # ``neck.`` prefix, so we strip it during remap.
    _KEY_REMAP = (
        ('reduce_layers',     'embedding_layers'),
        ('upsample_layers',   'up_interp'),
        ('downsample_layers', 'down_proj'),
        ('top_down_layers',   'fuse_td_blocks'),
        ('bottom_up_layers',  'fuse_bu_blocks'),
        ('out_layers',        'head_ready_proj'),
        ('text_enhancer',     'tessera_text_anchor'),
    )

    @classmethod
    def _remap_prefixed_key(cls, key: str, prefix: str) -> str:
        """Remap only the neck's root module name below ``prefix``."""
        if not key.startswith(prefix):
            return key
        suffix = key[len(prefix):]
        root, separator, remainder = suffix.partition('.')
        for old, new in cls._KEY_REMAP:
            if root == old:
                root = new
                break
        return prefix + root + separator + remainder

    def _remap_key(self, key: str) -> str:
        # Direct neck loads may retain the detector-level ``neck.`` prefix.
        if key.startswith('neck.'):
            key = key[len('neck.'):]
        return self._remap_prefixed_key(key, prefix='')

    def __init__(self,
                 in_channels: List[int],
                 out_channels: Union[List[int], int],
                 guide_channels: int,
                 embed_channels: List[int],
                 num_heads: List[int],
                 deepen_factor: float = 1.0,
                 widen_factor: float = 1.0,
                 num_csp_blocks: int = 3,
                 freeze_all: bool = False,
                 num_anchors: int = 8,
                 pool_sizes: Sequence[int] = (5, 3, 2),
                 tia_embed: int = 256,
                 tia_num_heads: int = 8,
                 num_text_layers: int = 1,
                 txt_num_heads: int = 4,
                 vlg_residual_mode: str = 'attention_gated',
                 vlg_residual_gain: float = 0.1,
                 block_cfg: dict = dict(type='MaxSigmoidCSPLayerWithTwoConv'),
                 norm_cfg: dict = dict(type='BN',
                                       momentum=0.03, eps=0.001),
                 act_cfg: dict = dict(type='SiLU', inplace=True),
                 init_cfg: Optional[dict] = None) -> None:
        super().__init__(init_cfg=init_cfg)

        self.in_channels = [int(channels) for channels in in_channels]
        if isinstance(out_channels, (list, tuple)):
            self.out_channels = [int(channels) for channels in out_channels]
        else:
            self.out_channels = [int(out_channels)] * len(self.in_channels)
        self.guide_channels = int(guide_channels)
        self.embed_channels = [int(channels) for channels in embed_channels]
        self.num_heads = [int(heads) for heads in num_heads]
        self.deepen_factor = float(deepen_factor)
        self.widen_factor = float(widen_factor)
        self.num_csp_blocks = int(num_csp_blocks)
        self.freeze_all = bool(freeze_all)
        self.block_cfg = block_cfg
        self.norm_cfg = norm_cfg
        self.act_cfg = act_cfg
        num_levels = len(self.in_channels)
        if num_levels < 2:
            raise ValueError('TesseraPAN requires at least two feature levels')
        if len(self.out_channels) != num_levels:
            raise ValueError(
                'TesseraPAN in_channels and out_channels must have equal '
                'length')
        if len(self.embed_channels) != num_levels:
            raise ValueError(
                'TesseraPAN embed_channels must match the feature levels')
        if len(self.num_heads) != num_levels:
            raise ValueError(
                'TesseraPAN num_heads must match the feature levels')
        if (self.guide_channels <= 0
                or any(channels <= 0 for channels in self.in_channels)
                or any(channels <= 0 for channels in self.out_channels)
                or any(channels <= 0 for channels in self.embed_channels)
                or any(heads <= 0 for heads in self.num_heads)):
            raise ValueError('TesseraPAN channel/head dimensions must be positive')
        if (not math.isfinite(self.widen_factor)
                or self.widen_factor <= 0):
            raise ValueError('TesseraPAN widen_factor must be finite and positive')
        if (not math.isfinite(self.deepen_factor)
                or self.deepen_factor <= 0):
            raise ValueError(
                'TesseraPAN deepen_factor must be finite and positive')
        if self.num_csp_blocks <= 0:
            raise ValueError('TesseraPAN num_csp_blocks must be positive')

        # Keep raw channel declarations, matching BaseYOLONeck, and apply the
        # width multiplier exactly once when modules are constructed.
        self._scaled_in_channels = [
            make_divisible(channels, self.widen_factor)
            for channels in self.in_channels
        ]
        self._scaled_out_channels = [
            make_divisible(channels, self.widen_factor)
            for channels in self.out_channels
        ]

        # --- 1) embedding_layers (was reduce_layers) - Identity for YOLOv8
        self.embedding_layers = nn.ModuleList(
            nn.Identity() for _ in range(num_levels))

        # --- 2) up_interp (was upsample_layers) - nearest 2x
        self.up_interp = nn.ModuleList(
            nn.Upsample(scale_factor=2, mode='nearest')
            for _ in range(num_levels - 1))

        # --- 3) down_proj (was downsample_layers) - ConvModule stride=2 k=3
        self.down_proj = nn.ModuleList()
        for idx in range(num_levels - 1):
            self.down_proj.append(
                ConvModule(
                    self._scaled_out_channels[idx],
                    self._scaled_out_channels[idx],
                    kernel_size=3, stride=2, padding=1,
                    norm_cfg=norm_cfg, act_cfg=act_cfg))

        # --- 4) fuse_td_blocks (was top_down_layers) - VLG-CSP
        # VLG-CSP subclasses MaxSigmoidCSPLayerWithTwoConv, so the
        # internal submodule names are bit-identical to RepVL-PAN.
        self.fuse_td_blocks = nn.ModuleList()
        for idx in range(num_levels - 1, 0, -1):
            in_ch = make_divisible(
                self.in_channels[idx - 1] + self.in_channels[idx],
                self.widen_factor)
            out_ch = self._scaled_out_channels[idx - 1]
            block = VLGCSP(
                in_channels=in_ch,
                out_channels=out_ch,
                guide_channels=self.guide_channels,
                embed_channels=make_round(self.embed_channels[idx - 1],
                                          self.widen_factor),
                num_heads=make_round(self.num_heads[idx - 1],
                                     self.widen_factor),
                expand_ratio=0.5,
                num_blocks=make_round(
                    self.num_csp_blocks, self.deepen_factor),
                add_identity=False,
                norm_cfg=norm_cfg, act_cfg=act_cfg,
                num_anchors=num_anchors,
                num_text_layers=num_text_layers,
                txt_num_heads=txt_num_heads,
                residual_mode=vlg_residual_mode,
                residual_gain=vlg_residual_gain)
            self.fuse_td_blocks.append(block)

        # --- 5) fuse_bu_blocks (was bottom_up_layers) - VLG-CSP
        self.fuse_bu_blocks = nn.ModuleList()
        for idx in range(num_levels - 1):
            in_ch = make_divisible(
                self.out_channels[idx] + self.out_channels[idx + 1],
                self.widen_factor)
            out_ch = self._scaled_out_channels[idx + 1]
            block = VLGCSP(
                in_channels=in_ch,
                out_channels=out_ch,
                guide_channels=self.guide_channels,
                embed_channels=make_round(self.embed_channels[idx + 1],
                                          self.widen_factor),
                num_heads=make_round(self.num_heads[idx + 1],
                                     self.widen_factor),
                expand_ratio=0.5,
                num_blocks=make_round(
                    self.num_csp_blocks, self.deepen_factor),
                add_identity=False,
                norm_cfg=norm_cfg, act_cfg=act_cfg,
                num_anchors=num_anchors,
                num_text_layers=num_text_layers,
                txt_num_heads=txt_num_heads,
                residual_mode=vlg_residual_mode,
                residual_gain=vlg_residual_gain)
            self.fuse_bu_blocks.append(block)

        # --- 6) head_ready_proj (was out_layers) - Identity for YOLOv8
        self.head_ready_proj = nn.ModuleList(
            nn.Identity() for _ in range(num_levels))

        # --- 7) tessera_text_anchor (was text_enhancer) - TIA
        self.tessera_text_anchor = TIA(
            image_channels=self._scaled_out_channels,
            text_channels=self.guide_channels,
            embed_channels=tia_embed,
            pool_sizes=pool_sizes,
            num_heads=tia_num_heads)

        # --- 8) Cross-scale Modulation Bridges (new, scale=0)
        self.cmb_reduce = nn.ModuleList([
            CMB(c_a=self._scaled_in_channels[index],
                c_b=self._scaled_in_channels[index + 1],
                text_dim=self.guide_channels)
            for index in range(num_levels - 1)])

        if self.freeze_all:
            self._freeze_all()

        # Register a load_state_dict pre-hook so the YOLO-World ckpt
        # key remap runs *before* PyTorch's recursive descent. Pre-hooks
        # are the documented, supported extension point (vs. mutating
        # the state_dict in-place inside _load_from_state_dict, which
        # relied on the recursion order and broke under mmengine refactors).
        self._register_load_state_dict_pre_hook(
            TesseraPAN._remap_state_dict_hook)

    def _freeze_all(self) -> None:
        for module in self.modules():
            if isinstance(module, _BatchNorm):
                module.eval()
        for parameter in self.parameters():
            parameter.requires_grad = False

    def train(self, mode: bool = True):
        """Keep normalization and parameters frozen when requested."""
        super().train(mode)
        if self.freeze_all:
            self._freeze_all()
        return self

    # ------------------------------------------------------------------
    # forward: same topology as YOLOWorldPAFPN
    # ------------------------------------------------------------------
    def forward(self, img_feats: List[Tensor],
                txt_feats: Tensor) -> Tuple[Tensor, ...]:
        if len(img_feats) != len(self.in_channels):
            raise ValueError(
                f'TesseraPAN expected {len(self.in_channels)} image features; '
                f'got {len(img_feats)}')
        _validate_text_features(txt_feats, self.guide_channels,
                                name='txt_feats')
        for index, (feature, channels) in enumerate(
                zip(img_feats, self._scaled_in_channels)):
            _validate_image_feature(feature, channels,
                                    f'img_feats[{index}]')
            if feature.shape[0] != txt_feats.shape[0]:
                raise ValueError(
                    f'img_feats[{index}] batch size does not match txt_feats')
            if feature.device != txt_feats.device:
                raise ValueError(
                    f'img_feats[{index}] and txt_feats must be on the same '
                    'device')

        # 1) Reduce.
        reduce_outs = [m(f) for m, f in zip(self.embedding_layers, img_feats)]

        # 2) Cross-scale modulation bridges.
        for i in range(len(self.cmb_reduce)):
            reduce_outs[i], reduce_outs[i + 1] = self.cmb_reduce[i](
                reduce_outs[i], reduce_outs[i + 1], txt_feats)

        # 3) Top-down path.
        inner_outs = [reduce_outs[-1]]
        for idx in range(len(self.in_channels) - 1, 0, -1):
            feat_high = inner_outs[0]
            feat_low = reduce_outs[idx - 1]
            upsample_feat = self.up_interp[len(self.in_channels) - 1 - idx](
                feat_high)
            # Match BaseYOLONeck: concat upsample first, then feat_low
            # (default ``upsample_feats_cat_first=True``).
            td_in = torch.cat([upsample_feat, feat_low], 1)
            inner_out = self.fuse_td_blocks[len(self.in_channels) - 1 - idx](
                td_in, txt_feats)
            inner_outs.insert(0, inner_out)

        # 4) Text enhancement via TIA.
        enhanced_txt = self.tessera_text_anchor(txt_feats, inner_outs)

        # 5) Bottom-up path.
        outs = [inner_outs[0]]
        for idx in range(len(self.in_channels) - 1):
            feat_low = outs[-1]
            feat_high = inner_outs[idx + 1]
            downsample_feat = self.down_proj[idx](feat_low)
            bu_in = torch.cat([downsample_feat, feat_high], 1)
            out = self.fuse_bu_blocks[idx](bu_in, enhanced_txt)
            outs.append(out)

        # 6) Output projection.
        results = [m(o) for m, o in zip(self.head_ready_proj, outs)]
        return tuple(results)

    # ------------------------------------------------------------------
    # load_state_dict: strip a leading ``neck.`` and let the registered
    # pre-hook remap YOLO-World names to TesseraPAN names. The hook is
    # registered in ``__init__`` and runs once per ``load_state_dict``
    # call, before PyTorch recurses into children.
    # ------------------------------------------------------------------
    @staticmethod
    def _remap_state_dict_hook(state_dict, prefix, local_metadata,
                               strict, missing_keys, unexpected_keys,
                               error_msgs):
        """Pre-hook: rewrite YOLO-World submodule names to TesseraPAN
        names in place. The recursion in ``_load_from_state_dict`` then
        filters children by ``prefix + child_name + '.'``, so the
        rewritten names are picked up automatically by PyTorch's loader.
        """
        for key in list(state_dict.keys()):
            new_key = TesseraPAN._remap_prefixed_key(key, prefix)
            if new_key == key:
                continue
            if new_key in state_dict:
                error_msgs.append(
                    'ambiguous TesseraPAN checkpoint contains both '
                    f'{key!r} and {new_key!r}')
                continue
            state_dict[new_key] = state_dict.pop(key)

    def load_state_dict(self, state_dict, *args, **kwargs):
        # Direct ``neck.load_state_dict(sd_with_or_without_prefix)`` call.
        # Strip a leading ``neck.`` so the recursion happens under
        # module-local keys; the YW->Tessera remap itself runs inside
        # the pre-hook registered in ``__init__``.
        metadata = getattr(state_dict, '_metadata', None)
        copied_state_dict = OrderedDict(state_dict)
        if metadata is not None:
            copied_state_dict._metadata = metadata
        for key in list(copied_state_dict.keys()):
            if not key.startswith('neck.'):
                continue
            local_key = key[len('neck.') :]
            if local_key in copied_state_dict:
                raise RuntimeError(
                    'ambiguous TesseraPAN checkpoint contains both '
                    f'{key!r} and {local_key!r}')
            copied_state_dict[local_key] = copied_state_dict.pop(key)
        return super().load_state_dict(copied_state_dict, *args, **kwargs)


__all__ = [
    'TesseraPAN',
    'ToASAG',
    'CMB',
    'VLGCSP',
    'TIA',
]
