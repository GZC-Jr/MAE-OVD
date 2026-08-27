"""YOLO-World detector with class-preserving text-embedding ensembles."""
from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from mmdet.structures import SampleList
from mmyolo.registry import MODELS
from torch import Tensor

from yolo_world.models.detectors.yolo_world import YOLOWorldDetector


def _is_sequence(value) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes))


def flatten_prompt_ensembles(
        texts: Sequence[Sequence[Sequence[str]]],
) -> tuple[list[list[str]], tuple[int, ...]]:
    """Flatten batched class aliases and return the shared group sizes."""

    if not _is_sequence(texts) or not texts:
        raise ValueError('prompt ensembles require a non-empty batch')
    expected_counts: tuple[int, ...] | None = None
    flattened: list[list[str]] = []
    for batch_index, class_groups in enumerate(texts):
        if not _is_sequence(class_groups) or not class_groups:
            raise ValueError(
                f'batch item {batch_index} has no prompt class groups')
        counts: list[int] = []
        sample_prompts: list[str] = []
        for class_index, aliases in enumerate(class_groups):
            if not _is_sequence(aliases) or not aliases:
                raise ValueError(
                    f'batch item {batch_index}, class {class_index} has '
                    'no aliases')
            if any(not isinstance(alias, str) or not alias
                   for alias in aliases):
                raise ValueError(
                    f'batch item {batch_index}, class {class_index} has '
                    'an invalid alias')
            counts.append(len(aliases))
            sample_prompts.extend(aliases)
        sample_counts = tuple(counts)
        if expected_counts is None:
            expected_counts = sample_counts
        elif sample_counts != expected_counts:
            raise ValueError(
                'every sample in a batch must use the same prompt groups')
        flattened.append(sample_prompts)
    assert expected_counts is not None
    return flattened, expected_counts


def average_prompt_features(features: Tensor,
                            group_sizes: Sequence[int]) -> Tensor:
    """Average aliases per class, then restore unit-length CLIP features."""

    if features.ndim != 3:
        raise ValueError(
            f'prompt features must have shape (B, L, D); got {features.shape}')
    sizes = tuple(int(size) for size in group_sizes)
    if not sizes or any(size <= 0 for size in sizes):
        raise ValueError('prompt group sizes must be positive')
    if sum(sizes) != features.shape[1]:
        raise ValueError(
            f'prompt group sizes total {sum(sizes)}, expected '
            f'{features.shape[1]}')
    grouped = [chunk.mean(dim=1) for chunk in torch.split(
        features, sizes, dim=1)]
    return F.normalize(torch.stack(grouped, dim=1), p=2, dim=-1)


@MODELS.register_module()
class PromptEnsembleYOLOWorldDetector(YOLOWorldDetector):
    """Average multiple frozen-CLIP aliases into one feature per class."""

    @staticmethod
    def _batch_texts(batch_data_samples):
        if isinstance(batch_data_samples, dict):
            return batch_data_samples.get('texts')
        if (isinstance(batch_data_samples, list) and batch_data_samples
                and hasattr(batch_data_samples[0], 'texts')):
            return [sample.texts for sample in batch_data_samples]
        return None

    @staticmethod
    def _contains_ensembles(texts) -> bool:
        return (bool(texts) and _is_sequence(texts)
                and _is_sequence(texts[0]) and bool(texts[0])
                and _is_sequence(texts[0][0]))

    def extract_feat(
            self,
            batch_inputs: Tensor,
            batch_data_samples: SampleList,
    ) -> tuple[tuple[Tensor, ...], Tensor]:
        if getattr(self, 'reparameterized', False):
            return super().extract_feat(batch_inputs, batch_data_samples)

        texts = self._batch_texts(batch_data_samples)
        if not self._contains_ensembles(texts):
            return super().extract_feat(batch_inputs, batch_data_samples)

        flattened, group_sizes = flatten_prompt_ensembles(texts)
        alias_features = self.backbone.forward_text(flattened)
        text_features = average_prompt_features(
            alias_features, group_sizes)
        image_features = self.backbone.forward_image(batch_inputs)
        if self.with_neck:
            if self.mm_neck:
                image_features = self.neck(image_features, text_features)
            else:
                image_features = self.neck(image_features)
        return image_features, text_features
