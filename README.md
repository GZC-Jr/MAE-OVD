# PTT: BiTL-PAN + IMD for Text-Guided Tracking

PTT 在初始帧通过文本描述提炼目标模板（BiTL-PAN + IMD），与 NanoTracker 衔接做后续帧跟踪。

## 结构概览

- **ptt/models/backbone**: Lightweight Encoder (F3/F4/F5)、Text Encoder (512→256)
- **ptt/models/bitl_pan**: IR-IP、T-SSG、BiTL-PAN（双向语义增强）
- **ptt/models/imd**: FeatureFusion、SemanticGrounding、TemplateExtractor（输出 X 7×7×256）
- **ptt/models/tracker**: correlation、BoxHead（与 NanoTrack 衔接）
- **ptt/losses**: 预训练 BCE、跟踪 IoU+L1
- **ptt/utils**: ONNX 友好检查

## 环境

建议从 YOLO-World 克隆 conda 环境后安装：

```bash
conda create -n ptt --clone yoloworld
conda activate ptt
cd /mnt/sdc/V4R/GZC/PTT
pip install -e .
```

依赖与 YOLO-World 对齐（见 `pyproject.toml`），便于预训练阶段复用 MMDet 数据与配置。

## 使用

- 预训练: `python tools/train_pretrain.py --config configs/pretrain/...`
- 跟踪微调: `python tools/train_track.py --config configs/track_finetune/...`
- ONNX 导出: `python tools/export_onnx.py --checkpoint ... --output ptt.onnx`

## 测试

```bash
pytest tests/ -v
```

详细设计见 `.cursor/plans/bitl-pan_与_ptt_项目规划_*.plan.md`。
