#!/usr/bin/env python3
"""
预训练脚本（YOLO-World 风格，检测数据）.
Loss: M_raw 与 GT Box 的 Binary Mask 做 BCE.
"""
import argparse


def main():
    parser = argparse.ArgumentParser(description="PTT pretrain (detection data)")
    parser.add_argument("--config", type=str, default="configs/pretrain/default.py")
    parser.add_argument("--work-dir", type=str, default="work_dirs/pretrain")
    args = parser.parse_args()
    # TODO: 加载 config、数据、BiTL-PAN+IMD、pretrain_loss、训练循环
    print("TODO: pretrain with BCE(M_raw, GT_mask)", args)


if __name__ == "__main__":
    main()
