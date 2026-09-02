import pytest
import torch

from ptt.models.tracker import LATU, LanguageAwareTemplateUpdate


def _synthetic_scene():
    """A text-supported target and a visually stronger wrong distractor."""
    template = torch.zeros(1, 2, 3, 3)
    template[:, 0] = 1.0
    search = torch.zeros(1, 2, 7, 7)
    target = (2, 5)
    distractor = (5, 1)
    search[0, :, target[0], target[1]] = torch.tensor([0.6, 1.0])
    search[0, :, distractor[0], distractor[1]] = torch.tensor([1.0, -0.8])
    return template, search, target, distractor


def _identity_latu(**kwargs):
    config = {
        'channels': 2,
        'text_dim': 2,
        'max_update': 0.5,
        'attention_temperature': 0.1,
    }
    config.update(kwargs)
    module = LATU(**config)
    module.eval()
    return module


def test_latu_alias_and_forward_preserve_template_shape():
    template, search, _, _ = _synthetic_scene()
    module = _identity_latu()

    output = module(template, search, torch.tensor([[0.0, 1.0]]))

    assert isinstance(module, LanguageAwareTemplateUpdate)
    assert output.shape == template.shape
    assert torch.isfinite(output).all()


def test_latu_uses_identity_matching_projections_at_initialization():
    module = _identity_latu()
    expected_conv = torch.eye(2).view(2, 2, 1, 1)

    torch.testing.assert_close(module.search_proj.weight, expected_conv)
    torch.testing.assert_close(module.template_proj.weight, expected_conv)
    torch.testing.assert_close(module.text_proj.weight, torch.eye(2))


def test_latu_prefers_language_supported_target_over_visual_distractor():
    template, search, target, distractor = _synthetic_scene()
    module = _identity_latu()

    updated, evidence = module.inspect(
        template, search, torch.tensor([[0.0, 1.0]]))
    attention = evidence['attention'][0, 0]

    assert attention[target] > 0.99
    assert attention[target] > attention[distractor]
    assert evidence['language_similarity'][0, 0, target[0], target[1]] > 0
    assert evidence['language_similarity'][0, 0, distractor[0], distractor[1]] < 0
    assert evidence['update_gate'].item() > 0.0
    assert not torch.equal(updated, template)

    visual_only = _identity_latu(
        language_weight=0.0, require_language_agreement=False)
    _, visual_only_evidence = visual_only.inspect(
        template, search, torch.tensor([[0.0, 1.0]]))
    visual_only_attention = visual_only_evidence['attention'][0, 0]
    assert visual_only_attention[distractor] > visual_only_attention[target]


def test_latu_rejects_update_without_language_support():
    template, search, _, _ = _synthetic_scene()
    module = _identity_latu()

    updated, evidence = module.inspect(
        template, search, torch.tensor([[-1.0, 0.0]]))

    assert evidence['agreement'].max().item() == pytest.approx(0.0)
    assert evidence['update_gate'].item() == pytest.approx(0.0)
    assert torch.equal(updated, template)

    for _ in range(4):
        updated = module(updated, search, torch.tensor([[-1.0, 0.0]]))
    assert torch.equal(updated, template)


def test_latu_visual_only_ablation_disables_language_gate_explicitly():
    template, search, _, distractor = _synthetic_scene()
    module = _identity_latu(
        language_weight=0.0, require_language_agreement=False)

    updated, evidence = module.inspect(
        template, search, torch.tensor([[-1.0, 0.0]]))

    assert evidence['update_gate'].item() > 0.0
    assert evidence['attention'][0, 0][distractor] > 0.9
    assert not torch.equal(updated, template)


def test_latu_supports_token_text_and_bounded_convex_update():
    template, search, _, _ = _synthetic_scene()
    module = _identity_latu(max_update=0.25)
    text = torch.tensor([[[0.0, 1.0], [0.0, 1.0]]])

    updated, evidence = module.inspect(template, search, text)
    gate = evidence['update_gate']
    candidate = evidence['candidate']

    assert 0.0 <= gate.item() <= module.max_update
    torch.testing.assert_close(
        updated, template + gate * (candidate - template), rtol=0, atol=0)
    assert candidate.abs().max() <= search.abs().max() + 1e-6


def test_latu_extracts_a_target_aligned_candidate_patch():
    template, search, target, _ = _synthetic_scene()
    module = _identity_latu()

    _, evidence = module.inspect(template, search, torch.tensor([[0.0, 1.0]]))
    candidate = evidence['candidate'][0]
    candidate_center = evidence['candidate_center'][0]
    expected_center = torch.tensor(
        target, dtype=candidate_center.dtype, device=candidate_center.device)

    torch.testing.assert_close(
        candidate_center, expected_center, rtol=0, atol=1e-2)
    torch.testing.assert_close(
        candidate[:, 1, 1], search[0, :, target[0], target[1]],
        rtol=0, atol=1e-2)
    assert candidate[1].min() >= 0.0


def test_latu_samples_a_bounded_candidate_at_search_edges():
    template = torch.zeros(1, 2, 3, 3)
    template[:, 0] = 1.0
    search = torch.zeros(1, 2, 7, 7)
    search[0, :, 0, 0] = torch.tensor([1.0, 1.0])
    module = _identity_latu()

    _, evidence = module.inspect(template, search, torch.tensor([[0.0, 1.0]]))

    torch.testing.assert_close(
        evidence['candidate_center'][0], torch.zeros(2), rtol=0, atol=1e-2)
    assert torch.isfinite(evidence['candidate']).all()
    assert evidence['candidate'].abs().max() <= search.abs().max() + 1e-6


def test_latu_adapts_across_agreeing_frames_with_bounded_steps():
    template, _, _, distractor = _synthetic_scene()
    module = _identity_latu(max_update=0.25)
    text = torch.tensor([[0.0, 1.0]])

    for target in ((2, 5), (3, 4), (1, 3)):
        search = torch.zeros(1, 2, 7, 7)
        search[0, :, target[0], target[1]] = torch.tensor([0.6, 1.0])
        search[0, :, distractor[0], distractor[1]] = torch.tensor([1.0, -0.8])
        previous = template
        template, evidence = module.inspect(previous, search, text)

        assert evidence['update_gate'].item() > 0.0
        assert evidence['update_gate'].item() <= module.max_update
        assert torch.isfinite(template).all()
        assert not torch.equal(template, previous)


def test_latu_all_trainable_paths_receive_finite_gradients():
    template, search, _, _ = _synthetic_scene()
    template.requires_grad_()
    search.requires_grad_()
    module = _identity_latu(attention_temperature=0.5)

    updated, evidence = module.inspect(
        template, search, torch.tensor([[0.0, 1.0]]))
    loss = updated.square().mean() + evidence['confidence'].mean()
    loss.backward()

    for parameter in (
            module.search_proj.weight,
            module.template_proj.weight,
            module.text_proj.weight):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert torch.count_nonzero(parameter.grad) > 0


@pytest.mark.parametrize(
    ('template_shape', 'search_shape', 'text_shape', 'message'),
    [
        ((1, 3, 3, 3), (1, 2, 7, 7), (1, 2),
         'template must have 2 channels'),
        ((1, 2, 3, 3), (2, 2, 7, 7), (1, 2),
         'batch sizes must match'),
        ((1, 2, 3, 3), (1, 2, 7, 7), (1, 3),
         'text must have shape'),
        ((1, 2, 3, 3), (1, 2, 7, 7), (1, 0, 2),
         'text must have shape'),
    ])
def test_latu_rejects_invalid_contracts(
        template_shape, search_shape, text_shape, message):
    module = _identity_latu()

    with pytest.raises(ValueError, match=message):
        module(
            torch.zeros(template_shape),
            torch.zeros(search_shape),
            torch.zeros(text_shape))


def test_latu_rejects_non_floating_features():
    module = _identity_latu()

    with pytest.raises(ValueError, match='floating-point'):
        module(
            torch.zeros(1, 2, 3, 3, dtype=torch.long),
            torch.zeros(1, 2, 7, 7, dtype=torch.long),
            torch.zeros(1, 2, dtype=torch.long))
