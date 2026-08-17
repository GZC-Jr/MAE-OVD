from pathlib import Path

from mmengine.config import Config

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = (
    REPO_ROOT / 'configs/tessera_pan/'
    'tessera_pan_obj365_new_params_finetune_2k.py')
CALIBRATION_CONFIG_PATH = (
    REPO_ROOT / 'configs/tessera_pan/'
    'tessera_pan_obj365_new_params_calibration_100.py')
DEVELOPMENT2 = (
    REPO_ROOT / 'data/tessera_pan_replacement_v1val/'
    'development2_annotations.json')

TESSERA_KEYS = {
    'toa_sag',
    'cmb_reduce',
    'tessera_text_anchor',
    'neck.fuse_td_blocks.0.txt_in',
    'neck.fuse_td_blocks.0.txt_blocks',
    'neck.fuse_td_blocks.0.out_proj',
    'neck.fuse_td_blocks.1.txt_in',
    'neck.fuse_td_blocks.1.txt_blocks',
    'neck.fuse_td_blocks.1.out_proj',
    'neck.fuse_bu_blocks.0.txt_in',
    'neck.fuse_bu_blocks.0.txt_blocks',
    'neck.fuse_bu_blocks.0.out_proj',
    'neck.fuse_bu_blocks.1.txt_in',
    'neck.fuse_bu_blocks.1.txt_blocks',
    'neck.fuse_bu_blocks.1.out_proj',
}


def _config():
    return Config.fromfile(CONFIG_PATH, import_custom_modules=False)


def test_recovery_finetune_starts_from_official_equivalent_model():
    cfg = _config()

    assert cfg.model.neck.type == 'TesseraPAN'
    assert cfg.model.neck.vlg_residual_mode == 'attention_gated'
    assert cfg.model.neck.vlg_residual_gain == 0.1
    assert Path(cfg.load_from).name == (
        'yolo_world_v2_l_obj365v1_goldg_pretrain_1280ft-9babe3f6.pth')
    assert cfg.recovery_protocol.initialization == (
        'official_yolo_world_v2_l_obj365v1_checkpoint')


def test_recovery_finetune_only_assigns_lr_to_tessera_owned_keys():
    cfg = _config()
    keys = cfg.optim_wrapper.paramwise_cfg.custom_keys

    assert set(keys) == {
        'backbone', 'neck', 'bbox_head', 'logit_scale', 'cls_contrasts',
        *TESSERA_KEYS,
    }
    for name in ('backbone', 'neck', 'bbox_head', 'logit_scale',
                 'cls_contrasts'):
        assert keys[name].lr_mult == 0.0
    for name in TESSERA_KEYS:
        assert keys[name].lr_mult == 0.01
    assert cfg.optim_wrapper.optimizer.lr == 1e-4
    assert cfg.recovery_protocol.effective_tessera_lr == 1e-6


def test_recovery_finetune_uses_reusable_validation_and_periodic_checkpoints():
    cfg = _config()

    assert cfg.train_cfg.max_iters == 2000
    assert cfg.train_cfg.val_interval == 250
    assert cfg.param_scheduler == []
    assert Path(cfg.val_dataloader.dataset.dataset.ann_file) == DEVELOPMENT2
    assert Path(cfg.val_evaluator.ann_file) == DEVELOPMENT2
    assert Path(cfg.test_dataloader.dataset.dataset.ann_file) == DEVELOPMENT2
    assert 'audit3' not in str(cfg.val_evaluator.ann_file)
    assert cfg.default_hooks.checkpoint.interval == 250
    assert cfg.default_hooks.checkpoint.save_best == 'coco/bbox_mAP'


def test_recovery_finetune_audits_batch_norm_and_all_new_modules():
    cfg = _config()

    assert [hook.type for hook in cfg.custom_hooks] == [
        'FreezeBatchNormStatsHook',
        'TesseraTrainabilityHook',
    ]


def test_conservative_calibration_reduces_only_the_nonzero_learning_rate():
    full = _config()
    calibration = Config.fromfile(
        CALIBRATION_CONFIG_PATH, import_custom_modules=False)

    assert calibration.train_cfg.max_iters == 100
    assert calibration.train_cfg.val_interval == 100
    assert calibration.optim_wrapper.optimizer.lr == 1e-5
    assert calibration.recovery_protocol.effective_tessera_lr == 1e-7
    assert (calibration.optim_wrapper.paramwise_cfg.custom_keys
            == full.optim_wrapper.paramwise_cfg.custom_keys)
    assert calibration.optim_wrapper.paramwise_cfg.custom_keys.neck.lr_mult == 0
    assert (calibration.optim_wrapper.paramwise_cfg.custom_keys
            .cls_contrasts.lr_mult == 0)
    assert (calibration.optim_wrapper.paramwise_cfg.custom_keys
            .toa_sag.lr_mult == 0.01)
