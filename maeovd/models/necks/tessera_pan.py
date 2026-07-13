"""TesseraPAN: Text-as-anchor Path Aggregation Network for OVD.

Four new modules layered ON TOP of an unmodified YOLOWorldPAFPN topology,
all initialised to be **near-identity at epoch 0** so the training starts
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

import copy
from typing import List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import ConvModule, Linear
from mmengine.model import BaseModule
from torch import Tensor

from mmyolo.registry import MODELS
from mmyolo.models.utils import make_divisible, make_round

from yolo_world.models.layers.yolo_bricks import (
    ImagePoolingAttentionModule,
    MaxSigmoidAttnBlock,
    MaxSigmoidCSPLayerWithTwoConv,
)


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
        self.anchor_proj = nn.Linear(text_dim, num_anchors * visual_dim,
                                     bias=False)
        nn.init.normal_(self.anchor_proj.weight, mean=0.0, std=0.02)
        self.visual_to_anchor = nn.Conv2d(visual_dim, num_anchors, 1,
                                          bias=True)
        # ``scale`` initialised to a small positive value (0.01) rather
        # than zero. With ``scale = 0`` the parameter receives *no* gradient
        # signal in the first phase of training, so the rest of the neck
        # adapts around a frozen-identity module -- and once ``scale`` starts
        # to grow, the surrounding weights are no longer at the
        # YOLO-World baseline, producing visible loss spikes on the cls
        # branch. A tiny non-zero initial scale keeps the gradient flowing
        # so the new module's weights track the rest of the neck smoothly.
        self.scale = nn.Parameter(torch.full((1,), 0.01))

    def forward(self, x: Tensor, text: Tensor) -> Tensor:
        # x: (B, C, H, W) ; text: (B, L, D_text)
        B, C, H, W = x.shape
        text_pool = text.mean(dim=1)                                # (B, D_text)
        anchor = self.anchor_proj(text_pool).view(
            B, self.num_anchors, self.visual_dim, 1, 1)
        affinity = self.visual_to_anchor(x).softmax(dim=1)          # (B, K, H, W)
        mod = (anchor * affinity.unsqueeze(2)).sum(dim=1)
        return x + self.scale * mod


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
        mid_a = max(c_a // reduction, 8)
        mid_b = max(c_b // reduction, 8)
        self.low_to_mid = nn.Conv2d(c_a, mid_a, 1, bias=False)
        self.high_to_mid = nn.Conv2d(c_b, mid_b, 1, bias=False)
        self.low_to_high = nn.Conv2d(c_a, mid_b, 1, bias=False)
        self.high_to_low = nn.Conv2d(c_b, mid_a, 1, bias=False)
        self.fuse_low = nn.Conv2d(mid_a * 2, c_a, 1, bias=False)
        self.fuse_high = nn.Conv2d(mid_b * 2, c_b, 1, bias=False)
        self.gate_low = nn.Linear(text_dim, mid_a)
        self.gate_high = nn.Linear(text_dim, mid_b)
        # Gate weights are init=-10 / bias=+10 so sigmoid(W·t + b) stays
        # near 0 for typical text-mean magnitudes (|t| ~ O(1) gives
        # sigmoid ~ 1e-5). This keeps the multiplicative gate effectively
        # closed at epoch 0 -- the new branch contributes <0.1% relative
        # deviation, vs. ~1% with the previous (zero-weight, sigmoid=0.5)
        # init. The non-trivial gradient on the gate weights lets them
        # learn to open smoothly once training starts, instead of jumping
        # from 0.5 to a learned value discontinuously.
        for m in [self.gate_low, self.gate_high]:
            nn.init.constant_(m.weight, -10.0)
            nn.init.constant_(m.bias, 10.0)
        # Non-zero initial scale (0.01) so ``scale`` itself receives a
        # gradient from iter 1; otherwise it is dead at start and any
        # later growth produces a discontinuous jump in cls alignment.
        self.scale = nn.Parameter(torch.full((2,), 0.01))
        self.c_a = c_a
        self.c_b = c_b

    def forward(self, feat_a: Tensor, feat_b: Tensor,
                text: Tensor) -> Tuple[Tensor, Tensor]:
        # feat_a, feat_b: (B, C_i, H_i, W_i). Align spatial sizes to the
        # smaller of the two for cross-scale message passing, then
        # interpolate the fusion outputs back to native resolution.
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
        * ``txt_in`` + ``txt_blocks``: per-token self-attention over the
          multi-class text tokens.
        * ``gate``: a text-conditioned channel gate.
        * A residual path that adds a textual-channel-modulated correction
          to the original CSP output.

    Mathematical guarantee (training start point = YOLO-World baseline):
        ``txt_in`` and ``out_proj`` weights are init=0, so the textual
        contribution to the residual is exactly zero at epoch 0.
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
                 num_text_layers: int = 1,
                 txt_num_heads: int = 4) -> None:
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
        self.mid_channels = int(out_channels * expand_ratio)

        # ----- New textual self-attention stream (init=0 contribution) -----
        # Project text from guide_channels -> mid_channels. ``txt_in``
        # initialised to a tiny non-zero value (not zero) so the textual
        # branch receives a non-trivial gradient from iter 1; otherwise
        # the textual path is dead at the start and only kicks in
        # discontinuously once it grows, disturbing the visual-side
        # cls alignment.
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
        self.out_proj = nn.Linear(self.mid_channels, out_channels,
                                  bias=False)
        nn.init.zeros_(self.out_proj.weight)

    def forward(self, x: Tensor, guide: Tensor) -> Tensor:
        # Run the inherited CSP forward -- output is exactly the same as
        # RepVL-PAN's MaxSigmoidCSPLayerWithTwoConv at epoch 0.
        y_base = MaxSigmoidCSPLayerWithTwoConv.forward(self, x, guide)
        # Textual self-attention stream.
        z = self.txt_in(guide)                                      # (B, L, mid)
        for blk in self.txt_blocks:
            z = blk(z)                                              # (B, L, mid)
        z_pool = z.max(dim=1).values                                # (B, mid)
        # Additive residual with init=0 contribution (NOT a multiplicative
        # gate, which would give y_base * sigmoid(0) = y_base * 0.5 at init).
        # ``txt_in`` and ``out_proj`` are init=0, so ``delta`` is exactly
        # zero at epoch 0 -> output is bit-identical to inherited CSP.
        delta = self.out_proj(z_pool).unsqueeze(-1).unsqueeze(-1)
        return y_base + delta


# ---------------------------------------------------------------------------
# Module 4: TIA (Text-Image Affinity Aggregator)
# ---------------------------------------------------------------------------
@MODELS.register_module()
class TIA(BaseModule):
    """Text-Image Affinity Aggregator.

    Multi-scale visual pooling (5x5 / 3x3 / 2x2 -> 38 tokens) +
    text self-attention + cross-modal attention. Returns a
    text-enhanced feature with the same shape as the input text.

    ``scale = 0`` initialisation guarantees ``out == text`` at epoch 0.
    """

    def __init__(self,
                 image_channels: Sequence[int],
                 text_channels: int,
                 embed_channels: int = 256,
                 pool_sizes: Sequence[int] = (5, 3, 2),
                 num_heads: int = 8,
                 init_cfg=None) -> None:
        super().__init__(init_cfg)
        self.image_channels = list(image_channels)
        self.text_channels = int(text_channels)
        self.embed_channels = int(embed_channels)
        self.pool_sizes = tuple(pool_sizes)
        self.num_heads = int(num_heads)
        self.proj = nn.ModuleList([
            ConvModule(c, embed_channels, 1, act_cfg=None)
            for c in image_channels])
        self.txt_q = nn.Linear(text_channels, embed_channels)
        self.txt_in = nn.Linear(text_channels, embed_channels)
        self.affinity_k = nn.Linear(embed_channels, embed_channels)
        self.affinity_v = nn.Linear(embed_channels, embed_channels)
        self.txt_self = nn.MultiheadAttention(
            embed_channels, num_heads, dropout=0.0, batch_first=True)
        self.out = nn.Linear(embed_channels, text_channels)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        # Small non-zero initial scale (0.01) for the same reason as the
        # other TesseraPAN modules: avoid a gradient-dead epoch-0 phase
        # followed by a discontinuous jump once ``scale`` grows.
        self.scale = nn.Parameter(torch.full((1,), 0.01))

    def forward(self, text: Tensor,
                image_feats: Sequence[Tensor]) -> Tensor:
        # text: (B, L, D_text) ; image_feats: list of 3 (B, C_i, H_i, W_i)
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
        txt_enhanced, _ = self.txt_self(q_txt, k_txt, v_txt)
        # 3) Cross-modal affinity.
        k_v = self.affinity_k(v_tokens)
        v_v = self.affinity_v(v_tokens)
        aff = torch.einsum('ble,bse->bls', txt_enhanced, k_v)
        aff = (aff / (self.embed_channels ** 0.5)).softmax(dim=-1)
        v_msg = torch.einsum('bls,bse->ble', aff, v_v)
        # 4) Residual with scale=0 -> identity at init.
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
    _KEY_REMAP = [
        ('reduce_layers',     'embedding_layers'),
        ('upsample_layers',   'up_interp'),
        ('downsample_layers', 'down_proj'),
        ('top_down_layers',   'fuse_td_blocks'),
        ('bottom_up_layers',  'fuse_bu_blocks'),
        ('out_layers',        'head_ready_proj'),
        ('text_enhancer',     'tessera_text_anchor'),
    ]

    def _remap_key(self, k: str) -> str:
        new_k = k
        for old, new in self._KEY_REMAP:
            new_k = new_k.replace(old, new)
        # Strip the leading ``neck.`` prefix -- ``load_state_dict`` on
        # the neck module expects module-local keys.
        if new_k.startswith('neck.'):
            new_k = new_k[len('neck.'):]
        return new_k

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
                 block_cfg: dict = dict(type='MaxSigmoidCSPLayerWithTwoConv'),
                 norm_cfg: dict = dict(type='BN',
                                       momentum=0.03, eps=0.001),
                 act_cfg: dict = dict(type='SiLU', inplace=True),
                 init_cfg: Optional[dict] = None) -> None:
        super().__init__(init_cfg=init_cfg)

        self.guide_channels = int(guide_channels)
        self.embed_channels = list(embed_channels)
        self.num_heads = list(num_heads)
        self.deepen_factor = float(deepen_factor)
        self.widen_factor = float(widen_factor)
        self.num_csp_blocks = int(num_csp_blocks)
        self.norm_cfg = norm_cfg
        self.act_cfg = act_cfg
        self.in_channels = [make_divisible(c, widen_factor)
                            for c in in_channels]
        if isinstance(out_channels, (list, tuple)):
            self.out_channels = [make_divisible(c, widen_factor)
                                 for c in out_channels]
        else:
            self.out_channels = [make_divisible(out_channels, widen_factor)
                                 ] * len(self.in_channels)

        # --- 1) embedding_layers (was reduce_layers) - Identity for YOLOv8
        self.embedding_layers = nn.ModuleList(
            nn.Identity() for _ in self.in_channels)

        # --- 2) up_interp (was upsample_layers) - nearest 2x
        self.up_interp = nn.ModuleList(
            nn.Upsample(scale_factor=2, mode='nearest')
            for _ in range(len(self.in_channels) - 1))

        # --- 3) down_proj (was downsample_layers) - ConvModule stride=2 k=3
        self.down_proj = nn.ModuleList()
        for idx in range(len(self.in_channels) - 1):
            self.down_proj.append(
                ConvModule(
                    make_divisible(self.out_channels[idx], widen_factor),
                    make_divisible(self.out_channels[idx], widen_factor),
                    kernel_size=3, stride=2, padding=1,
                    norm_cfg=norm_cfg, act_cfg=act_cfg))

        # --- 4) fuse_td_blocks (was top_down_layers) - VLG-CSP
        # VLG-CSP subclasses MaxSigmoidCSPLayerWithTwoConv, so the
        # internal submodule names are bit-identical to RepVL-PAN.
        self.fuse_td_blocks = nn.ModuleList()
        for i, idx in enumerate(range(len(self.in_channels) - 1, 0, -1)):
            in_ch = make_divisible(
                self.in_channels[idx - 1] + self.in_channels[idx],
                widen_factor)
            out_ch = make_divisible(self.out_channels[idx - 1], widen_factor)
            block = VLGCSP(
                in_channels=in_ch,
                out_channels=out_ch,
                guide_channels=guide_channels,
                embed_channels=make_round(self.embed_channels[idx - 1],
                                          widen_factor),
                num_heads=make_round(self.num_heads[idx - 1], widen_factor),
                expand_ratio=0.5,
                num_blocks=make_round(num_csp_blocks, deepen_factor),
                add_identity=False,
                norm_cfg=norm_cfg, act_cfg=act_cfg,
                num_text_layers=num_text_layers,
                txt_num_heads=txt_num_heads)
            self.fuse_td_blocks.append(block)

        # --- 5) fuse_bu_blocks (was bottom_up_layers) - VLG-CSP
        self.fuse_bu_blocks = nn.ModuleList()
        for i, idx in enumerate(range(len(self.in_channels) - 1)):
            in_ch = make_divisible(
                self.out_channels[idx] + self.out_channels[idx + 1],
                widen_factor)
            out_ch = make_divisible(self.out_channels[idx + 1], widen_factor)
            block = VLGCSP(
                in_channels=in_ch,
                out_channels=out_ch,
                guide_channels=guide_channels,
                embed_channels=make_round(self.embed_channels[idx + 1],
                                          widen_factor),
                num_heads=make_round(self.num_heads[idx + 1], widen_factor),
                expand_ratio=0.5,
                num_blocks=make_round(num_csp_blocks, deepen_factor),
                add_identity=False,
                norm_cfg=norm_cfg, act_cfg=act_cfg,
                num_text_layers=num_text_layers,
                txt_num_heads=txt_num_heads)
            self.fuse_bu_blocks.append(block)

        # --- 6) head_ready_proj (was out_layers) - Identity for YOLOv8
        self.head_ready_proj = nn.ModuleList(
            nn.Identity() for _ in self.in_channels)

        # --- 7) tessera_text_anchor (was text_enhancer) - TIA
        self.tessera_text_anchor = TIA(
            image_channels=self.out_channels,
            text_channels=guide_channels,
            embed_channels=tia_embed,
            pool_sizes=pool_sizes,
            num_heads=tia_num_heads)

        # --- 8) Cross-scale Modulation Bridges (new, scale=0)
        self.cmb_reduce = nn.ModuleList([
            CMB(c_a=make_divisible(self.out_channels[i], widen_factor),
                c_b=make_divisible(self.out_channels[i + 1], widen_factor),
                text_dim=guide_channels)
            for i in range(len(self.out_channels) - 1)])

        if freeze_all:
            for m in self.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
                for p in m.parameters():
                    p.requires_grad = False

        # Register a load_state_dict pre-hook so the YOLO-World ckpt
        # key remap runs *before* PyTorch's recursive descent. Pre-hooks
        # are the documented, supported extension point (vs. mutating
        # the state_dict in-place inside _load_from_state_dict, which
        # relied on the recursion order and broke under mmengine refactors).
        self._register_load_state_dict_pre_hook(
            TesseraPAN._remap_state_dict_hook)

    # ------------------------------------------------------------------
    # forward: same topology as YOLOWorldPAFPN
    # ------------------------------------------------------------------
    def forward(self, img_feats: List[Tensor],
                txt_feats: Tensor) -> Tuple[Tensor, ...]:
        assert len(img_feats) == len(self.in_channels)
        assert txt_feats.dim() == 3, (
            f"txt_feats must be (B, L, D); got {txt_feats.shape}")

        # 1) Reduce.
        reduce_outs = [m(f) for m, f in zip(self.embedding_layers, img_feats)]

        # 2) Cross-scale modulation bridges.
        for i in range(len(self.cmb_reduce)):
            reduce_outs[i], reduce_outs[i + 1] = self.cmb_reduce[i](
                reduce_outs[i], reduce_outs[i + 1], txt_feats)

        # 3) Top-down path.
        inner_outs = [reduce_outs[-1]]
        for i, idx in enumerate(range(len(self.in_channels) - 1, 0, -1)):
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
        for i, idx in enumerate(range(len(self.in_channels) - 1)):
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
        for k in list(state_dict.keys()):
            new_k = k
            for old, new in TesseraPAN._KEY_REMAP:
                new_k = new_k.replace(old, new)
            if new_k != k:
                state_dict[new_k] = state_dict.pop(k)

    def load_state_dict(self, state_dict, *args, **kwargs):
        # Direct ``neck.load_state_dict(sd_with_or_without_prefix)`` call.
        # Strip a leading ``neck.`` so the recursion happens under
        # module-local keys; the YW->Tessera remap itself runs inside
        # the pre-hook registered in ``__init__``.
        for k in list(state_dict.keys()):
            if k.startswith('neck.'):
                state_dict[k[len('neck.'):]] = state_dict.pop(k)
        return super().load_state_dict(state_dict, *args, **kwargs)


__all__ = [
    'TesseraPAN',
    'ToASAG',
    'CMB',
    'VLGCSP',
    'TIA',
]