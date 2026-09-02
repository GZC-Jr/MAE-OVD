"""Language-Aware Template Update Unit (LATU).

LATU updates a tracking template only when the current search feature is
supported by both the previous template and the language prompt.  The update
is a bounded convex interpolation, so unsupported or spatially diffuse
evidence cannot overwrite the template in one frame.
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class LanguageAwareTemplateUpdate(nn.Module):
    """Language-verified, bounded template update for text-guided tracking.

    Args:
        channels: Channel count of template and search features.
        text_dim: Channel count of a single text embedding. ``text`` can be
            shaped ``(B, text_dim)`` or ``(B, L, text_dim)``.
        max_update: Largest permitted per-frame interpolation coefficient.
        attention_temperature: Positive softmax temperature for selecting a
            search location.
        language_weight: Relative language contribution used to select the
            candidate location.
        require_language_agreement: Require positive language support before
            updating. Disable only for a visual-only ablation.

    The exposed ``forward`` method returns only the updated template for
    tracker integration. ``inspect`` returns the same template plus maps and
    scalar diagnostics for validation or visualization.
    """

    def __init__(self,
                 channels: int,
                 text_dim: int,
                 max_update: float = 0.25,
                 attention_temperature: float = 0.2,
                 language_weight: float = 1.0,
                 require_language_agreement: bool = True) -> None:
        super().__init__()
        if channels <= 0 or text_dim <= 0:
            raise ValueError('channels and text_dim must be positive')
        if not math.isfinite(max_update) or not 0.0 < max_update <= 1.0:
            raise ValueError('max_update must be finite and in (0, 1]')
        if (not math.isfinite(attention_temperature)
                or attention_temperature <= 0.0):
            raise ValueError('attention_temperature must be finite and positive')
        if not math.isfinite(language_weight) or language_weight < 0.0:
            raise ValueError('language_weight must be finite and non-negative')
        if not isinstance(require_language_agreement, bool):
            raise ValueError('require_language_agreement must be a bool')

        self.channels = int(channels)
        self.text_dim = int(text_dim)
        self.max_update = float(max_update)
        self.attention_temperature = float(attention_temperature)
        self.language_weight = float(language_weight)
        self.require_language_agreement = require_language_agreement
        self.eps = 1e-6

        # Identity-initialized visual projections preserve an already useful
        # tracker representation while allowing feature-space adaptation.
        self.search_proj = nn.Conv2d(self.channels, self.channels, 1,
                                     bias=False)
        self.template_proj = nn.Conv2d(self.channels, self.channels, 1,
                                       bias=False)
        self.text_proj = nn.Linear(self.text_dim, self.channels, bias=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Use a transparent visual initialization and a stable text mapping."""
        nn.init.dirac_(self.search_proj.weight)
        nn.init.dirac_(self.template_proj.weight)
        if self.text_dim == self.channels:
            nn.init.eye_(self.text_proj.weight)
        else:
            nn.init.xavier_uniform_(self.text_proj.weight)

    def _validate_inputs(self, template: Tensor, search: Tensor,
                         text: Tensor) -> None:
        for name, feature in (('template', template), ('search', search),
                              ('text', text)):
            if not isinstance(feature, Tensor):
                raise TypeError(f'{name} must be a torch.Tensor')
            if not feature.is_floating_point():
                raise ValueError(
                    'template, search, and text must use floating-point dtypes')
        for name, feature in (('template', template), ('search', search)):
            if feature.ndim != 4:
                raise ValueError(
                    f'{name} must have shape (B, C, H, W), got '
                    f'{tuple(feature.shape)}')
            if feature.shape[1] != self.channels:
                raise ValueError(
                    f'{name} must have {self.channels} channels, got '
                    f'{feature.shape[1]}')
            if feature.shape[-2] <= 0 or feature.shape[-1] <= 0:
                raise ValueError(f'{name} must have non-empty spatial dimensions')
        if template.shape[0] != search.shape[0]:
            raise ValueError('template and search batch sizes must match')
        if template.device != search.device or template.device != text.device:
            raise ValueError('template, search, and text must share a device')
        if template.dtype != search.dtype or template.dtype != text.dtype:
            raise ValueError('template, search, and text must share a dtype')
        if text.ndim == 2:
            if text.shape != (template.shape[0], self.text_dim):
                raise ValueError(
                    f'text must have shape (B, {self.text_dim}), got '
                    f'{tuple(text.shape)}')
        elif text.ndim == 3:
            if (text.shape[0] != template.shape[0]
                    or text.shape[1] == 0
                    or text.shape[2] != self.text_dim):
                raise ValueError(
                    f'text must have shape (B, L, {self.text_dim}) with L > 0, '
                    f'got {tuple(text.shape)}')
        else:
            raise ValueError(
                f'text must have shape (B, D) or (B, L, D), got '
                f'{tuple(text.shape)}')

    def _text_descriptor(self, text: Tensor) -> Tensor:
        if text.ndim == 3:
            text = text.mean(dim=1)
        text = self.text_proj(text)
        return F.normalize(text, dim=1, eps=self.eps).unsqueeze(-1).unsqueeze(-1)

    def _extract_candidate(self, search: Tensor, attention: Tensor,
                           output_size: Tuple[int, int]) -> Tuple[Tensor, Tensor]:
        """Sample a target-aligned search patch at the attention expectation.

        A spatial template must retain local structure. Pooling the entire
        search map into template-sized bins would update cells far from the
        selected target. Instead, a differentiable center of attention selects
        one local patch, which is sampled to the template's spatial size.
        """
        batch_size, _, search_height, search_width = search.shape
        template_height, template_width = output_size
        row_coordinates = torch.arange(
            search_height, device=search.device, dtype=search.dtype).view(
                1, 1, search_height, 1)
        column_coordinates = torch.arange(
            search_width, device=search.device, dtype=search.dtype).view(
                1, 1, 1, search_width)
        center_row = (attention * row_coordinates).sum(dim=(2, 3))
        center_column = (attention * column_coordinates).sum(dim=(2, 3))

        row_offsets = torch.arange(
            template_height, device=search.device, dtype=search.dtype)
        row_offsets = row_offsets - (template_height - 1) / 2.0
        column_offsets = torch.arange(
            template_width, device=search.device, dtype=search.dtype)
        column_offsets = column_offsets - (template_width - 1) / 2.0
        sample_rows = center_row.view(batch_size, 1, 1) + row_offsets.view(
            1, template_height, 1)
        sample_rows = sample_rows.expand(-1, -1, template_width)
        sample_columns = (center_column.view(batch_size, 1, 1)
                          + column_offsets.view(1, 1, template_width))
        sample_columns = sample_columns.expand(-1, template_height, -1)

        # These coordinates match align_corners=False pixel centers. Border
        # padding preserves a valid bounded candidate at search-map edges.
        grid = torch.stack((
            2.0 * (sample_columns + 0.5) / search_width - 1.0,
            2.0 * (sample_rows + 0.5) / search_height - 1.0,
        ), dim=-1)
        candidate = F.grid_sample(
            search, grid, mode='bilinear', padding_mode='border',
            align_corners=False)
        center = torch.cat((center_row, center_column), dim=1)
        return candidate, center

    def _update(self, template: Tensor, search: Tensor,
                text: Tensor) -> Tuple[Tensor, Dict[str, Tensor]]:
        self._validate_inputs(template, search, text)
        batch_size, _, search_height, search_width = search.shape

        template_descriptor = F.adaptive_avg_pool2d(
            self.template_proj(template), output_size=1)
        template_descriptor = F.normalize(
            template_descriptor, dim=1, eps=self.eps)
        text_descriptor = self._text_descriptor(text)
        search_key = F.normalize(self.search_proj(search), dim=1, eps=self.eps)

        visual_similarity = (search_key * template_descriptor).sum(
            dim=1, keepdim=True)
        language_similarity = (search_key * text_descriptor).sum(
            dim=1, keepdim=True)

        # A candidate must be visually compatible and language supported.
        # Negative cosine agreement is treated as no support rather than as a
        # weak signal that could slowly corrupt a template over many frames.
        visual_support = visual_similarity.clamp(min=0.0, max=1.0)
        language_support = language_similarity.clamp(min=0.0, max=1.0)
        if self.require_language_agreement:
            agreement = visual_support * language_support
        else:
            agreement = visual_support

        logits = (visual_similarity + self.language_weight * language_similarity)
        logits = logits / self.attention_temperature
        attention = torch.softmax(logits.flatten(2), dim=-1).view_as(logits)

        confidence = (attention * agreement).flatten(1).sum(
            dim=1, keepdim=True)
        num_positions = search_height * search_width
        if num_positions == 1:
            concentration = torch.ones_like(confidence)
        else:
            peak = attention.flatten(1).amax(dim=1, keepdim=True)
            concentration = ((peak * num_positions - 1.0)
                             / float(num_positions - 1)).clamp(0.0, 1.0)
        update_gate = (self.max_update * confidence * concentration).view(
            batch_size, 1, 1, 1)

        candidate, candidate_center = self._extract_candidate(
            search, attention, template.shape[-2:])
        updated_template = template + update_gate * (candidate - template)

        diagnostics = {
            'attention': attention,
            'visual_similarity': visual_similarity,
            'language_similarity': language_similarity,
            'agreement': agreement,
            'confidence': confidence,
            'concentration': concentration,
            'update_gate': update_gate,
            'candidate_center': candidate_center,
            'candidate': candidate,
        }
        return updated_template, diagnostics

    def forward(self, template: Tensor, search: Tensor, text: Tensor) -> Tensor:
        """Return the language-verified updated template."""
        updated_template, _ = self._update(template, search, text)
        return updated_template

    def inspect(self, template: Tensor, search: Tensor,
                text: Tensor) -> Tuple[Tensor, Dict[str, Tensor]]:
        """Return the update together with confidence and attention evidence."""
        return self._update(template, search, text)


# Short name used in model diagrams and tracker configuration files.
LATU = LanguageAwareTemplateUpdate


__all__ = ['LATU', 'LanguageAwareTemplateUpdate']
