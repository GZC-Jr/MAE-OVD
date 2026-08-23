from pathlib import Path

from mmengine.config import Config

REPO_ROOT = Path(__file__).resolve().parents[1]
OBJECTS365_CONFIG_PATHS = (
    REPO_ROOT / 'configs/tessera_pan/'
    'repvl_pan_obj365_replacement_frozen_10k.py',
    REPO_ROOT / 'configs/tessera_pan/'
    'tessera_pan_obj365_replacement_frozen_10k.py',
)
LVIS_CONFIG_PATHS = (
    REPO_ROOT / 'configs/tessera_pan/'
    'repvl_pan_lvis_replacement_frozen_10k.py',
    REPO_ROOT / 'configs/tessera_pan/'
    'tessera_pan_lvis_replacement_frozen_10k.py',
)
DATA_MANIFEST = (REPO_ROOT / 'data/tessera_pan_replacement_v1val/'
                 'protocol_manifest.json')


def _configs():
    return [Config.fromfile(path, import_custom_modules=False)
            for path in OBJECTS365_CONFIG_PATHS]


def _lvis_configs():
    return [Config.fromfile(path, import_custom_modules=False)
            for path in LVIS_CONFIG_PATHS]


def test_replacement_configs_default_to_reusable_development2_only():
    reference, candidate = _configs()
    development2 = (REPO_ROOT / 'data/tessera_pan_replacement_v1val/'
                    'development2_annotations.json')
    audit3 = REPO_ROOT / 'data/tessera_pan_replacement_v1val/audit3_annotations.json'

    for cfg in (reference, candidate):
        assert Path(cfg.development2_ann) == development2
        assert Path(cfg.test_dataloader.dataset.dataset.ann_file) == development2
        assert Path(cfg.test_evaluator.ann_file) == development2
        assert Path(cfg.test_dataloader.dataset.dataset.ann_file) != audit3
        assert Path(cfg.test_evaluator.ann_file) != audit3


def test_replacement_configs_lock_the_stable_10k_training_budget():
    reference, candidate = _configs()

    for cfg in (reference, candidate):
        assert cfg.replacement_protocol.status == 'draft_not_preregistered'
        assert cfg.replacement_protocol.domain == 'objects365'
        assert cfg.replacement_protocol.metric_profile == 'coco'
        assert cfg.replacement_protocol.max_iters == 10000
        assert cfg.replacement_protocol.warmup_iters == 1000
        assert cfg.replacement_protocol.batch_size == 1
        assert cfg.train_cfg.max_iters == 10000
        assert cfg.default_hooks.checkpoint.interval == 10000
        assert cfg.optim_wrapper.optimizer.lr == 1e-4
        assert cfg.randomness.seed == 3407
        assert cfg.replacement_protocol.inherited_detector == (
            'optimizer_lr_zero_and_batch_norm_stats_frozen')

    assert reference.model.neck.type == 'YOLOWorldPAFPN'
    assert candidate.model.neck.type == 'TesseraPAN'
    assert candidate.model.neck.vlg_residual_mode == 'attention_gated'
    assert candidate.model.neck.vlg_residual_gain == 0.1


def test_replacement_optimizer_freezes_inherited_paths_and_limits_tessera_keys():
    reference, candidate = _configs()
    reference_keys = reference.optim_wrapper.paramwise_cfg.custom_keys
    candidate_keys = candidate.optim_wrapper.paramwise_cfg.custom_keys

    assert reference_keys.backbone.lr_mult == 0.0
    assert reference_keys.neck.lr_mult == 0.0
    assert reference_keys.bbox_head.lr_mult == 0.0
    assert reference_keys.logit_scale.lr_mult == 0.0
    assert reference_keys.cls_contrasts.lr_mult == 0.1
    assert candidate_keys.cls_contrasts.lr_mult == 0.1
    assert candidate_keys.toa_sag.lr_mult == 0.01
    assert candidate_keys.cmb_reduce.lr_mult == 0.01
    assert candidate_keys.tessera_text_anchor.lr_mult == 0.01
    assert candidate_keys['neck.fuse_td_blocks.0.out_proj'].lr_mult == 0.01
    assert candidate_keys['neck.fuse_bu_blocks.1.out_proj'].lr_mult == 0.01
    assert 'out_proj' not in candidate_keys


def test_replacement_configs_include_trainability_and_batch_norm_audits():
    reference, candidate = _configs()
    reference_hooks = [hook.type for hook in reference.custom_hooks]
    candidate_hooks = [hook.type for hook in candidate.custom_hooks]

    assert reference_hooks == ['FreezeBatchNormStatsHook']
    assert candidate_hooks == [
        'FreezeBatchNormStatsHook',
        'TesseraTrainabilityHook',
    ]
    assert DATA_MANIFEST.is_file()


def test_lvis_replacement_configs_lock_the_paired_data_budget_and_vocab():
    reference, candidate = _lvis_configs()
    lvis_root = Path('/mnt/sdd/DuskDataSet/Train_dataset/LVIS')
    train_ann = lvis_root / 'annotations/lvis_v1_train.json'
    minival_ann = lvis_root / 'lvis_v1_minival_inserted_image_name.json'
    class_text = (REPO_ROOT.parent / 'YOLO-World/data/texts/'
                  'lvis_v1_class_texts.json')

    for cfg in (reference, candidate):
        assert cfg.replacement_protocol.status == 'draft_not_preregistered'
        assert cfg.replacement_protocol.domain == 'lvis'
        assert cfg.replacement_protocol.metric_profile == 'lvis'
        assert cfg.replacement_protocol.final_audit_split == 'lvis_v1_minival'
        assert cfg.replacement_protocol.max_iters == 10000
        assert cfg.replacement_protocol.warmup_iters == 1000
        assert cfg.replacement_protocol.batch_size == 1
        assert cfg.train_cfg.max_iters == 10000
        assert cfg.default_hooks.checkpoint.interval == 10000
        assert cfg.optim_wrapper.optimizer.lr == 1e-4
        assert cfg.randomness.seed == 3407
        assert cfg.replacement_protocol.inherited_detector == (
            'optimizer_lr_zero_and_batch_norm_stats_frozen')
        assert Path(cfg.lvis_train_ann) == train_ann
        assert Path(cfg.lvis_minival_ann) == minival_ann
        assert Path(cfg.train_dataloader.dataset.dataset.ann_file) == train_ann
        assert Path(cfg.test_dataloader.dataset.dataset.ann_file) == minival_ann
        assert Path(cfg.test_evaluator.ann_file) == minival_ann
        assert Path(cfg.train_dataloader.dataset.class_text_path) == class_text
        assert Path(cfg.test_dataloader.dataset.class_text_path) == class_text
        assert cfg.test_evaluator.type == 'mmdet.LVISMetric'
        assert cfg.model.num_train_classes == 80
        assert cfg.model.num_test_classes == 1203
        assert cfg.model.bbox_head.head_module.num_classes == 80

    assert reference.model.neck.type == 'YOLOWorldPAFPN'
    assert candidate.model.neck.type == 'TesseraPAN'
    assert candidate.model.neck.vlg_residual_mode == 'attention_gated'
    assert candidate.model.neck.vlg_residual_gain == 0.1


def test_lvis_replacement_optimizer_has_the_same_frozen_boundary():
    reference, candidate = _lvis_configs()
    reference_keys = reference.optim_wrapper.paramwise_cfg.custom_keys
    candidate_keys = candidate.optim_wrapper.paramwise_cfg.custom_keys

    for keys in (reference_keys, candidate_keys):
        assert keys.backbone.lr_mult == 0.0
        assert keys.neck.lr_mult == 0.0
        assert keys.bbox_head.lr_mult == 0.0
        assert keys.logit_scale.lr_mult == 0.0
        assert keys.cls_contrasts.lr_mult == 0.1
    assert candidate_keys.toa_sag.lr_mult == 0.01
    assert candidate_keys.cmb_reduce.lr_mult == 0.01
    assert candidate_keys.tessera_text_anchor.lr_mult == 0.01
    assert candidate_keys['neck.fuse_td_blocks.0.out_proj'].lr_mult == 0.01
    assert candidate_keys['neck.fuse_bu_blocks.1.out_proj'].lr_mult == 0.01
    assert 'out_proj' not in candidate_keys


def test_lvis_replacement_configs_include_trainability_and_batch_norm_audits():
    reference, candidate = _lvis_configs()
    assert [hook.type for hook in reference.custom_hooks] == [
        'FreezeBatchNormStatsHook']
    assert [hook.type for hook in candidate.custom_hooks] == [
        'FreezeBatchNormStatsHook',
        'TesseraTrainabilityHook',
    ]
