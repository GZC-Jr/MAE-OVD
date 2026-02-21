#!/usr/bin/env python3
"""
跟踪微调脚本（NanoTracker 风格，视频数据）.
Loss: IoU + 可选 L1，梯度回传到 Template Extractor.
"""
import argparse


def main():
    parser = argparse.ArgumentParser(description="PTT track finetune (video data)")
    parser.add_argument("--config", type=str, default="configs/track_finetune/default.py")
    parser.add_argument("--work-dir", type=str, default="work_dirs/track")
    args = parser.parse_args()
    # TODO: 加载 config、视频数据、BiTL-PAN+IMD+correlation+box_head、track_loss、训练
    print("TODO: track finetune with IoU + L1", args)


if __name__ == "__main__":
    main()
