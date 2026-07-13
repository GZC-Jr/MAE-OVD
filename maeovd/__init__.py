# maeovd: MAE-OVD — MAE-Powered Open-Vocabulary Detection (refactored on YOLO-World).
# This package contributes only the neck (BiTLPAN) and downstream MAE / IFSD blocks.
# Detection / training pipeline is 100% reused from yolo_world.
from .models.necks import BiTLPAN  # noqa: F401

__version__ = "0.2.0"
