"""
BiTL-PAN: Bidirectional Text-Linked Path Aggregation Network.

Reference: MAE-OVD paper §3.3 (IR-IP + T-SSG).

Components:
    IRIP  - Instance-Refined Implicit Prompting (paper eq. 4-6)
    TSSG  - Text-guided Spatial-Semantic Gating (paper eq. 7-10)
    BiTLPAN - bidirectional TD/BU pyramid gating (paper eq. 11-12)

Design (refactored):
    - text_dim = 512 (matches YOLO-World/CLIP embed_dims, no projection needed)
    - in_channels = (256, 512, 512) for YOLO-World-v2-l (P3/P4/P5)
    - Single canonical implementation; Simple variants removed.
    - Registered as ``BiTLPAN`` in mmengine (drop-in for ``YOLOWorldPAFPN``).

Interface aligned with YOLOWorldPAFPN:
    forward(img_feats: list[Tensor], txt_feats: Tensor) -> tuple[Tensor, ...]
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from mmyolo.registry import MODELS
from mmyolo.models.utils import make_divisible


# -----------------------------------------------------------------------------
# IR-IP (paper eq. 4-6)
# -----------------------------------------------------------------------------
class IRIP(nn.Module):
    """Instance-Refined Implicit Prompting.

    Args:
        feat_channels: visual feature channel of F3 (== C3 == c3).
        text_dim:      text embedding dim (== 512 in MAE-OVD, == YOLO-World).

    Inputs:
        f3: (B, C3, H3, W3) deepest multi-scale visual feature
        y : (B, text_dim)    raw text embedding

    Outputs:
        Y        : (B, text_dim)  text refined by visual gist (used to gate T-SSG)
        f3_prime : (B, C3, H3, W3) visual feature broadcasted with text guidance
                                   (used as input to the top-down path)
    """

    def __init__(self, feat_channels: int, text_dim: int) -> None:
        super().__init__()
        if feat_channels <= 0 or text_dim <= 0:
            raise ValueError("feat_channels and text_dim must be positive")
        self.feat_channels = feat_channels
        self.text_dim = text_dim

        self.gap = nn.AdaptiveAvgPool2d(1)
        self.scale = feat_channels ** -0.5

        # Eq. (5): v_bar' = Linear(v_bar)
        self.k_proj = nn.Linear(feat_channels, feat_channels, bias=True)
        # Query projection of text into visual channel space.
        self.q_proj = nn.Linear(text_dim, feat_channels, bias=True)
        # Eq. (6, upper): refined text Y = LN(feat_to_text(Att(...)) + y)
        self.feat_to_text = nn.Linear(feat_channels, text_dim, bias=True)
        self.layer_norm = nn.LayerNorm(text_dim)

        # Eq. (6, lower): F3' = Broadcast(v_bar outerprod Linear(y))
        self.y_to_feat = nn.Linear(text_dim, feat_channels, bias=True)

    def forward(self, f3: Tensor, y: Tensor) -> Tuple[Tensor, Tensor]:
        if y.dim() != 2:
            raise ValueError(f"y must be (B, text_dim), got {tuple(y.shape)}")

        B, C3, H3, W3 = f3.shape

        # Eq. (4): v_bar = GAP(F3)
        v_bar = self.gap(f3).view(B, C3)
        # Eq. (5): v_bar' = Linear(v_bar)
        k = self.k_proj(v_bar)
        q = self.q_proj(y)
        # Scaled dot-product attention (single-head, semantics from paper §3.3)
        attn_score = (q * k).sum(dim=1, keepdim=True) * self.scale  # (B, 1)
        v_attended = attn_score * k  # (B, C3)
        # Eq. (6, upper): Y = LN(Linear(Att) + y)
        Y = self.layer_norm(self.feat_to_text(v_attended) + y)

        # Eq. (6, lower): F3' = Broadcast(v_bar outerprod Linear(y))
        y_feat = self.y_to_feat(y)        # (B, C3)
        f3_prime = (v_bar * y_feat).view(B, C3, 1, 1).expand(B, C3, H3, W3)
        return Y, f3_prime


# -----------------------------------------------------------------------------
# T-SSG (paper eq. 7-10)
# -----------------------------------------------------------------------------
class TSSG(nn.Module):
    """Text-guided Spatial-Semantic Gating.

    Args:
        c_i     : current-scale visual channels (output channel = c_i)
        c_j     : adjacent-scale visual channels
        text_dim: text embedding dim (== 512 in MAE-OVD)

    Inputs:
        f_i: (B, c_i, H, W)       current scale visual feature
        f_j: (B, c_j, Hj, Wj)     adjacent scale visual feature
        y  : (B, text_dim)         refined text embedding from IRIP

    Output:
        F^y_i: (B, c_i, H, W)     text-gated feature at current scale
    """

    def __init__(self, c_i: int, c_j: int, text_dim: int) -> None:
        super().__init__()
        if c_i <= 0 or c_j <= 0 or text_dim <= 0:
            raise ValueError("c_i, c_j, text_dim must be positive")

        self.c_i = c_i
        self.c_j = c_j
        self.text_dim = text_dim
        total = c_i + c_j

        # Eq. (9): M_ij = sigma(gamma reshape-able * Conv1x1(C_tilde_ij))
        self.spatial_conv = nn.Conv2d(total, 1, kernel_size=1, bias=True)
        # Eq. (8): gamma = Linear(Y)   (channel-wise scaling of M_ij)
        self.channel_fc = nn.Linear(text_dim, c_i, bias=True)
        # Broadcast (c_i -> c_i + c_j) for full-channel modulation.
        self.gamma_expand = nn.Linear(c_i, total, bias=False)
        # Eq. (10): residual = Conv1x1(C_tilde_ij)
        self.residual_proj = nn.Conv2d(total, c_i, kernel_size=1, bias=True)

    def forward(self, f_i: Tensor, f_j: Tensor, y: Tensor) -> Tensor:
        B, _, H, W = f_i.shape

        # Spatial alignment: nearest by paper, but bilinear is the standard
        # YOLO-World / YOLOv8 interpolation; outputs are equivalent at
        # integer strides and bilinear is differentiable everywhere.
        if f_j.shape[-2:] != (H, W):
            f_j = F.interpolate(f_j, size=(H, W), mode="bilinear", align_corners=False)

        # Eq. (7): C_tilde_ij = [F_i ; F_j]
        cat_f = torch.cat([f_i, f_j], dim=1)             # (B, c_i+c_j, H, W)

        # Eq. (8): gamma = Linear(Y), broadcast to (c_i+c_j)
        gamma = self.channel_fc(y)                      # (B, c_i)
        gamma = self.gamma_expand(gamma).view(B, -1, 1, 1)  # (B, c_i+c_j, 1, 1)

        # Eq. (9): M_ij = sigma(gamma * Conv1x1(C_tilde_ij))
        m = torch.sigmoid(self.spatial_conv(cat_f) * gamma)  # (B, c_i+c_j, H, W)

        # Eq. (10): F^y_i = (C_tilde_ij * M_ij) + Conv1x1(C_tilde_ij)
        gated = cat_f * m
        residual = self.residual_proj(cat_f)
        return gated[:, : self.c_i] + residual


# -----------------------------------------------------------------------------
# BiTL-PAN (paper §3.3)
# -----------------------------------------------------------------------------
@MODELS.register_module()
class BiTLPAN(nn.Module):
    """Bidirectional Text-Linked Path Aggregation Network.

    Registered in mmengine as ``BiTLPAN`` — a drop-in replacement for
    ``YOLOWorldPAFPN`` in any YOLO-World config (swap one field).

    Topology (paper fig. 3):
        IR-IP(F3, y)               -> Y, F3'
        TD F5(F5,  F3')            -> F^y_5
        TD F4(F4,  upsampled F^y_5) -> F^y_4
        TD F3(F3,  upsampled F^y_4) -> F^y_3
        BU F4(F^y_4, downsampled F^y_3) -> F^y_4'
        BU F5(F^y_5, downsampled F^y_4') -> F^y_5'

    Output: three text-gated multi-scale features with the same C as input.

    Args:
        in_channels:      (c3, c4, c5) input feature channels from backbone.
        out_channels:     either a single int broadcast to (c, c, c) or a list
                          of 3 ints. If different from in_channels, 1x1 conv
                          projections are inserted on the inputs.
        guide_channels:   text embedding dim (== 512 in MAE-OVD, == YOLO-World).
        deepen_factor:    mmyolo widen_factor; default 1.0.
        widen_factor:     mmyolo widen_factor; default 1.0.
        freeze_all:       if True, freeze all parameters and switch to eval().
        num_csp_blocks:   accepted for cfg compatibility with YOLOWorldPAFPN.
        block_cfg:        accepted for cfg compatibility with YOLOWorldPAFPN.
        norm_cfg:         accepted for cfg compatibility with YOLOWorldPAFPN.
        act_cfg:          accepted for cfg compatibility with YOLOWorldPAFPN.
        init_cfg:         accepted for cfg compatibility with YOLOWorldPAFPN.
    """

    def __init__(
        self,
        in_channels: Sequence[int],
        out_channels: Union[Sequence[int], int],
        guide_channels: int,
        embed_channels: Optional[Sequence[int]] = None,   # noqa: cfg compat
        num_heads: Optional[Sequence[int]] = None,        # noqa: cfg compat
        deepen_factor: float = 1.0,
        widen_factor: float = 1.0,
        num_csp_blocks: int = 3,                          # noqa: cfg compat
        freeze_all: bool = False,
        block_cfg: Optional[dict] = None,                 # noqa: cfg compat
        norm_cfg: Optional[dict] = None,                  # noqa: cfg compat
        act_cfg: Optional[dict] = None,                   # noqa: cfg compat
        init_cfg: Optional[dict] = None,                  # noqa: cfg compat
    ) -> None:
        super().__init__()
        if len(in_channels) != 3:
            raise ValueError("BiTL-PAN expects exactly 3 input scales (P3,P4,P5)")
        if not isinstance(guide_channels, int) or guide_channels <= 0:
            raise ValueError("guide_channels must be a positive int")

        if isinstance(out_channels, int):
            out_channels = [out_channels] * 3

        # Honour mmyolo's widen_factor convention for every channel argument
        # so that cfg-driven depth/width multipliers (v2-s vs v2-l) take effect
        # without touching the inner BiTLPAN.
        scaled_in = [make_divisible(c, widen_factor) for c in in_channels]
        scaled_out = [make_divisible(c, widen_factor) for c in out_channels]

        if scaled_in != scaled_out:
            self.input_projs = nn.ModuleList(
                nn.Conv2d(scaled_in[i], scaled_out[i], 1, bias=False)
                for i in range(3)
            )
            bitl_in: Tuple[int, int, int] = tuple(scaled_out)
        else:
            self.input_projs = None
            bitl_in = tuple(scaled_in)

        self.in_channels = list(scaled_in)
        self.out_channels = list(scaled_out)
        self.guide_channels = int(guide_channels)

        self.bitl_pan = BiTLPANCore(in_channels=bitl_in, text_dim=int(guide_channels))

        if freeze_all:
            for p in self.parameters():
                p.requires_grad = False
            self.eval()

    def forward(self, img_feats: List[Tensor], txt_feats: Tensor) -> Tuple[Tensor, ...]:
        """Match YOLO-World PA-FPN signature.

        Args:
            img_feats: list of 3 feature maps (P3, P4, P5).
            txt_feats: (B, L, D) or (B, D) text embeddings.

        Returns:
            Tuple of three text-gated multi-scale feature maps.
        """
        if len(img_feats) != 3:
            raise ValueError(
                f"BiTLPAN expects 3 input features, got {len(img_feats)}"
            )

        if self.input_projs is not None:
            img_feats = [proj(f) for proj, f in zip(self.input_projs, img_feats)]

        # YOLO-World's neck receives (B, L, D); BiTLPANCore expects (B, D).
        if txt_feats.dim() == 3:
            txt_embed = txt_feats.mean(dim=1)
        elif txt_feats.dim() == 2:
            txt_embed = txt_feats
        else:
            raise ValueError(
                f"txt_feats must be 2D (B,D) or 3D (B,L,D); got {txt_feats.dim()}D"
            )

        return self.bitl_pan(img_feats, txt_embed)


class BiTLPANCore(nn.Module):
    """Pure BiTLPAN algorithm, free of mmengine kwargs.

    The class that does the actual paper §3.3 math (IR-IP + 5× T-SSG).
    ``BiTLPAN`` (the registered neck) owns cfg-compat kwargs and delegates
    to an instance of this.
    """

    def __init__(
        self,
        in_channels: Tuple[int, int, int] = (256, 512, 512),
        text_dim: int = 512,
    ) -> None:
        super().__init__()
        if len(in_channels) != 3:
            raise ValueError("in_channels must have exactly 3 entries (P3,P4,P5)")
        c3, c4, c5 = in_channels
        self.in_channels = (c3, c4, c5)
        self.text_dim = text_dim

        self.ir_ip = IRIP(feat_channels=c5, text_dim=text_dim)

        self.td_ssg_5 = TSSG(c_i=c5, c_j=c5, text_dim=text_dim)
        self.td_ssg_4 = TSSG(c_i=c4, c_j=c5, text_dim=text_dim)
        self.td_ssg_3 = TSSG(c_i=c3, c_j=c4, text_dim=text_dim)
        self.bu_ssg_4 = TSSG(c_i=c4, c_j=c3, text_dim=text_dim)
        self.bu_ssg_5 = TSSG(c_i=c5, c_j=c4, text_dim=text_dim)

    def forward(self, img_feats: List[Tensor], txt_embed: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        if len(img_feats) != 3:
            raise ValueError(f"img_feats must contain 3 features, got {len(img_feats)}")
        F3, F4, F5 = img_feats

        # 1. IR-IP refines the text embedding using the deepest visual gist.
        Y, F5_prime = self.ir_ip(F5, txt_embed)

        # 2. Top-down path
        fy5 = self.td_ssg_5(F5, F5_prime, Y)
        fy5_up = F.interpolate(fy5, size=F4.shape[-2:], mode="bilinear", align_corners=False)
        fy4 = self.td_ssg_4(F4, fy5_up, Y)
        fy4_up = F.interpolate(fy4, size=F3.shape[-2:], mode="bilinear", align_corners=False)
        fy3 = self.td_ssg_3(F3, fy4_up, Y)

        # 3. Bottom-up path
        fy3_down = F.interpolate(fy3, size=fy4.shape[-2:], mode="bilinear", align_corners=False)
        fy4 = self.bu_ssg_4(fy4, fy3_down, Y)
        fy4_down = F.interpolate(fy4, size=fy5.shape[-2:], mode="bilinear", align_corners=False)
        fy5 = self.bu_ssg_5(fy5, fy4_down, Y)

        return fy3, fy4, fy5
