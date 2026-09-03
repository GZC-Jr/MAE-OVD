from __future__ import annotations

from pathlib import Path

from mmengine.config import Config



from pathlib import Path
import os

def get_gzc_root():
    """获取 GZC 根目录"""
    if 'GZC_ROOT' in os.environ:
        return Path(os.environ['GZC_ROOT'])
    # 从当前文件推断 (向上 4 层)
    return Path(__file__).resolve().parents[4]

GZC_ROOT = get_gzc_root()
WORKSPACE_CODE = GZC_ROOT / "workspace" / "code"

ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = ROOT / "configs" / "tessera_pan"
LOCKED_CHECKPOINT = (
    ROOT / "work_dirs/tessera_pan_lvis_small_finetune_v2/iter_500.pth"
)
LOCKED_SHA256 = (
    "8aa5771cfc0305e26c7dc73202d599be048eb4a2335d6be9bb365d114615f6d5"
)


def test_webuav_test_configs_disable_validation_loop():
    for name in (
        "tessera_pan_webuav_detection_test_v1.py",
        "tessera_pan_webuav_detection_high_entity_test_v1.py",
    ):
        cfg = Config.fromfile(
            str(CONFIG_ROOT / name), import_custom_modules=False
        )
        assert cfg.val_dataloader is None
        assert cfg.val_cfg is None
        assert cfg.val_evaluator is None
        assert cfg.test_dataloader is not None
        assert cfg.test_evaluator is not None


def test_anti_uav_config_keeps_a_complete_training_validation_contract():
    cfg = Config.fromfile(
        str(CONFIG_ROOT / "tessera_pan_anti_uav_detection_v1.py"),
        import_custom_modules=False,
    )
    assert cfg.train_dataloader is not None
    assert cfg.val_dataloader is not None
    assert cfg.val_cfg is not None
    assert cfg.val_evaluator is not None


def test_uav_tessera_configs_use_the_locked_attention_gated_checkpoint():
    for name in (
        "tessera_pan_anti_uav_detection_v1.py",
        "tessera_pan_webuav_detection_train_v1.py",
        "tessera_pan_webuav_detection_high_entity_v1.py",
        "tessera_pan_webuav_detection_pilot_v1.py",
        "tessera_pan_webuav_detection_test_v1.py",
        "tessera_pan_webuav_detection_high_entity_test_v1.py",
        "tessera_pan_webuav_detection_high_entity_head_adapt_v1.py",
    ):
        cfg = Config.fromfile(str(CONFIG_ROOT / name), import_custom_modules=False)
        assert Path(cfg.load_from) == LOCKED_CHECKPOINT
        assert Path(cfg.checkpoint) == LOCKED_CHECKPOINT
        assert cfg.model.neck.type == "TesseraPAN"
        assert cfg.model.neck.vlg_residual_mode == "attention_gated"
        assert cfg.model.neck.vlg_residual_gain == 0.1
        assert cfg.get("locked_checkpoint_sha256") == LOCKED_SHA256 or (
            cfg.get("experiment_protocol", {}).get("initialization_sha256")
            == LOCKED_SHA256
        )


def test_full_adapt_v2_configs_replace_the_inherited_frozen_optimizer():
    for name, class_count in (
        ("tessera_pan_anti_uav_detection_full_adapt_v2.py", 5),
        ("tessera_pan_webuav_detection_high_entity_full_adapt_v2.py", 18),
    ):
        cfg = Config.fromfile(
            str(CONFIG_ROOT / name), import_custom_modules=False
        )
        custom_keys = cfg.optim_wrapper.paramwise_cfg.custom_keys
        assert custom_keys["backbone.image_model"]["lr_mult"] > 0
        assert custom_keys["neck"]["lr_mult"] > 0
        assert custom_keys["bbox_head"]["lr_mult"] > 0
        assert custom_keys["backbone.text_model"]["lr_mult"] == 0
        assert cfg.default_hooks.param_scheduler["type"] == "ParamSchedulerHook"
        assert cfg.model.neck.type == "TesseraPAN"
        assert cfg.model.neck.vlg_residual_mode == "attention_gated"
        assert cfg.model.test_cfg.score_thr == 1e-6
        assert cfg.train_dataloader.dataset.pipeline[4]["type"] == (
            "YOLOv5RandomAffine"
        )
        assert cfg.train_dataloader.dataset.pipeline[5]["type"] == (
            "YOLOv5HSVRandomAug"
        )
        assert cfg.train_dataloader.dataset.pipeline[6]["type"] == (
            "mmdet.RandomFlip"
        )
        assert cfg.train_dataloader.dataset.pipeline[7]["max_num_samples"] == 80
        assert cfg.get("num_dataset_classes") == class_count


def test_baseline_configs_use_the_official_repvl_neck_and_checkpoint():
    official = (
        str(WORKSPACE_CODE / "YOLO-World/weights/yolo_world_v2_l_obj365v1_goldg_pretrain_1280ft-9babe3f6.pth")
    )
    for name in (
        "yolo_world_anti_uav_detection_v1.py",
        "yolo_world_webuav_detection_high_entity_test_v1.py",
    ):
        cfg = Config.fromfile(str(CONFIG_ROOT / name), import_custom_modules=False)
        assert Path(cfg.load_from) == Path(official)
        assert Path(cfg.checkpoint) == Path(official)
        assert cfg.model.neck.type == "YOLOWorldPAFPN"
        assert "vlg_residual_mode" not in cfg.model.neck
        assert cfg.custom_hooks == []
