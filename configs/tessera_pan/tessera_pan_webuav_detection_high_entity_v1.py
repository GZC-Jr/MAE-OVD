"""Primary TesseraPAN fine-tuning protocol for WebUAV whole-entity labels.

This configuration derives from the broader WebUAV conversion but replaces
only its training dataset.  It excludes labels inferred from full-video prose
and target-part boxes whose compact parent class would be geometrically
incorrect.  The image directory is a symlink to the immutable parent dataset.
"""


_base_ = './tessera_pan_webuav_detection_train_v1.py'


data_root = '/mnt/sdc/DuskDataSet/UAVText-PTT/webuav_train_detection_high_entity_v1'
train_ann = f'{data_root}/coco/instances_train.json'
class_text_path = f'{data_root}/vocab/webuav_class_texts.json'

# The strict subset retains the parent vocabulary's 18 class names and order,
# so the 80-way online classifier and inherited pipeline remain compatible.
train_dataloader = dict(
    dataset=dict(
        class_text_path=class_text_path,
        dataset=dict(
            data_root=data_root,
            ann_file=train_ann,
        ),
    )
)

experiment_protocol = dict(
    dataset='WebUAV-3M high-confidence whole-entity detector conversion v1',
    source_dataset='webuav_train_detection_v1',
    train_sequences=3350,
    train_images=16750,
    max_valid_frames_per_sequence=5,
    target_prompt='compact class names and aliases only',
    native_tracking_text_used_as_model_input=False,
    excluded_text_fallback_sequences=64,
    excluded_target_part_sequences=52,
    trainable='shared classifier plus TesseraPAN-owned paths',
    seed=3407,
)
work_dir = './work_dirs/tessera_pan_webuav_detection_high_entity_v1'
