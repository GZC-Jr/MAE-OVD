#!/usr/bin/env python3
"""
导出 BiTL-PAN + IMD（+ 可选 NanoTrack）为 ONNX，用于 RK3588 NPU.
"""
import argparse


def main():
    parser = argparse.ArgumentParser(description="PTT export ONNX")
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--output", type=str, default="ptt_bitl_imd.onnx")
    parser.add_argument("--opset", type=int, default=11)
    parser.add_argument("--with-tracker", action="store_true", help="含 correlation + box_head")
    args = parser.parse_args()
    # TODO: 构建 BiTL-PAN+IMD，加载 checkpoint，torch.onnx.export
    print("TODO: export ONNX", args)


if __name__ == "__main__":
    main()
