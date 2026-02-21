"""
跟踪微调 Loss: 预测框与 GT 的 IoU Loss + 可选 L1；梯度回传到 Template Extractor.
"""
import torch


def track_loss(pred_bbox, gt_bbox, label_cls=None, use_l1=False):
    """
    pred_bbox: 预测框
    gt_bbox: GT 框
    label_cls: 正负样本 mask，仅对正样本算 IoU
    """
    # 占位，与 NanoTrack linear_iou 对齐
    raise NotImplementedError("TODO: IoU loss + optional L1")
