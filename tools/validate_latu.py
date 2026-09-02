#!/usr/bin/env python3
"""Deterministic behavioral validation for PTT's LATU module."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Tuple

import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ptt.models.tracker import LATU


def build_scene() -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, int], Tuple[int, int]]:
    """Return a prompt-supported target and a visually stronger distractor."""
    template = torch.zeros(1, 2, 3, 3)
    template[:, 0] = 1.0
    search = torch.zeros(1, 2, 7, 7)
    target = (2, 5)
    distractor = (5, 1)
    search[0, :, target[0], target[1]] = torch.tensor([0.6, 1.0])
    search[0, :, distractor[0], distractor[1]] = torch.tensor([1.0, -0.8])
    return template, search, target, distractor


def build_updater(language_weight: float = 1.0) -> LATU:
    return LATU(
        channels=2,
        text_dim=2,
        max_update=0.5,
        attention_temperature=0.1,
        language_weight=language_weight).eval()


def build_sequence():
    """Build a deterministic target/distractor sequence with an occlusion."""
    target_positions = ((1, 5), (2, 4), None, None, (3, 3), (4, 2))
    distractor_positions = ((5, 1), (4, 1), (3, 1), (2, 1), (1, 1), (1, 2))
    sequence = []
    for target, distractor in zip(target_positions, distractor_positions):
        search = torch.zeros(1, 2, 7, 7)
        if target is not None:
            search[0, :, target[0], target[1]] = torch.tensor([0.6, 1.0])
        search[0, :, distractor[0], distractor[1]] = torch.tensor([1.0, -0.8])
        sequence.append((search, target, distractor))
    return sequence


def run_sequence(updater: LATU, sequence, text: torch.Tensor,
                 template: torch.Tensor) -> Dict[str, object]:
    """Run one updater and return auditable frame-level synthetic metrics."""
    state = template.clone()
    records = []
    for frame_index, (search, target, distractor) in enumerate(sequence):
        previous = state
        state, evidence = updater.inspect(previous, search, text)
        index = int(evidence['attention'][0, 0].argmax().item())
        predicted = (index // search.shape[-1], index % search.shape[-1])
        records.append({
            'frame': frame_index,
            'target': None if target is None else {
                'row': target[0], 'column': target[1]},
            'distractor': {'row': distractor[0], 'column': distractor[1]},
            'predicted': {'row': predicted[0], 'column': predicted[1]},
            'target_visible': target is not None,
            'target_localized': target is not None and predicted == target,
            'selected_distractor': predicted == distractor,
            'update_gate': evidence['update_gate'].item(),
            'template_delta_l1': (state - previous).abs().sum().item(),
        })

    visible = [record for record in records if record['target_visible']]
    occluded = [record for record in records if not record['target_visible']]
    return {
        'visible_target_accuracy': (
            sum(record['target_localized'] for record in visible)
            / float(len(visible))),
        'occlusion_update_rate': sum(
            record['update_gate'] > 0.0 for record in occluded)
            / float(len(occluded)),
        'occlusion_max_update_gate': max(
            record['update_gate'] for record in occluded),
        'distractor_selection_rate': sum(
            record['selected_distractor'] for record in records)
            / float(len(records)),
        'frames': records,
    }


def run_validation() -> Tuple[Dict[str, object], Dict[str, torch.Tensor]]:
    template, search, target, distractor = build_scene()
    updater = build_updater()
    aligned, aligned_evidence = updater.inspect(
        template, search, torch.tensor([[0.0, 1.0]]))
    _, visual_only_evidence = build_updater(
        language_weight=0.0).inspect(
            template, search, torch.tensor([[0.0, 1.0]]))
    rejected, rejected_evidence = updater.inspect(
        template, search, torch.tensor([[-1.0, 0.0]]))
    sequence = build_sequence()
    sequence_text = torch.tensor([[0.0, 1.0]])
    latu_sequence = run_sequence(
        build_updater(), sequence, sequence_text, template)
    visual_only_sequence = run_sequence(
        LATU(
            channels=2,
            text_dim=2,
            max_update=0.5,
            attention_temperature=0.1,
            language_weight=0.0,
            require_language_agreement=False).eval(),
        sequence, sequence_text, template)

    target_attention = aligned_evidence['attention'][0, 0, target[0], target[1]]
    distractor_attention = aligned_evidence['attention'][0, 0, distractor[0], distractor[1]]
    visual_only_target_attention = visual_only_evidence['attention'][
        0, 0, target[0], target[1]]
    visual_only_distractor_attention = visual_only_evidence['attention'][
        0, 0, distractor[0], distractor[1]]
    aligned_gate = aligned_evidence['update_gate'].item()
    rejected_gate = rejected_evidence['update_gate'].item()
    candidate_center = aligned_evidence['candidate_center'][0]
    candidate_center_feature = aligned_evidence['candidate'][0, :, 1, 1]
    target_feature = search[0, :, target[0], target[1]]
    candidate_center_error = max(
        abs(candidate_center[0].item() - target[0]),
        abs(candidate_center[1].item() - target[1]))
    candidate_max_abs = aligned_evidence['candidate'].abs().max().item()
    search_max_abs = search.abs().max().item()
    result = {
        'schema_version': 2,
        'target': {'row': target[0], 'column': target[1]},
        'distractor': {'row': distractor[0], 'column': distractor[1]},
        'target_attention': target_attention.item(),
        'distractor_attention': distractor_attention.item(),
        'visual_only_target_attention': visual_only_target_attention.item(),
        'visual_only_distractor_attention': visual_only_distractor_attention.item(),
        'aligned_update_gate': aligned_gate,
        'incompatible_prompt_update_gate': rejected_gate,
        'aligned_template_delta_l1': (aligned - template).abs().sum().item(),
        'incompatible_prompt_template_delta_l1': (
            rejected - template).abs().sum().item(),
        'candidate_center': {
            'row': candidate_center[0].item(),
            'column': candidate_center[1].item(),
        },
        'candidate_center_error_linf': candidate_center_error,
        'candidate_center_feature': candidate_center_feature.tolist(),
        'target_feature': target_feature.tolist(),
        'candidate_max_abs': candidate_max_abs,
        'search_max_abs': search_max_abs,
        'max_update': updater.max_update,
        'synthetic_sequence': {
            'protocol': (
                'six frames; target absent on frames 2-3; visual-only '
                'ablation disables language weighting and language gate'),
            'latu': latu_sequence,
            'visual_only': visual_only_sequence,
        },
    }
    checks = {
        'target_attention_wins': target_attention > distractor_attention,
        'language_reorders_visual_distractor': (
            visual_only_distractor_attention > visual_only_target_attention
            and target_attention > distractor_attention),
        'aligned_update_is_enabled': aligned_gate > 0.0,
        'incompatible_prompt_blocks_update': rejected_gate == 0.0,
        'gate_is_bounded': 0.0 <= aligned_gate <= updater.max_update,
        'candidate_patch_is_target_aligned': (
            candidate_center_error <= 0.01
            and torch.allclose(candidate_center_feature, target_feature,
                               rtol=0.0, atol=0.01)),
        'candidate_is_not_amplified': candidate_max_abs <= search_max_abs + 1e-6,
        'rejected_template_is_unchanged': torch.equal(rejected, template),
        'sequence_latu_tracks_visible_target': (
            latu_sequence['visible_target_accuracy'] == 1.0),
        'sequence_latu_rejects_occlusion_updates': (
            latu_sequence['occlusion_update_rate'] == 0.0),
        'sequence_language_reduces_distractor_selection': (
            latu_sequence['distractor_selection_rate']
            < visual_only_sequence['distractor_selection_rate']),
    }
    result['checks'] = {name: bool(value) for name, value in checks.items()}
    result['passed'] = all(result['checks'].values())
    return result, {
        'aligned_attention': aligned_evidence['attention'][0, 0].detach(),
        'visual_only_attention': visual_only_evidence['attention'][0, 0].detach(),
        'rejected_attention': rejected_evidence['attention'][0, 0].detach(),
        'aligned_candidate_center': aligned_evidence['candidate_center'][0].detach(),
        'visual_only_candidate_center': (
            visual_only_evidence['candidate_center'][0].detach()),
        'rejected_candidate_center': rejected_evidence['candidate_center'][0].detach(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--output', type=Path,
        help='Optional JSON report path. Parent directories are created.')
    args = parser.parse_args()

    result, _ = run_validation()
    print(json.dumps(result, indent=2, sort_keys=True))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    if not result['passed']:
        raise SystemExit('LATU behavior validation failed')


if __name__ == '__main__':
    main()
