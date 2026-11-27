# MAE-OVD Tessera-PAN 架构审计文档

本目录记录 `MAE-OVD_TesseraVersion` 中 `TesseraPAN` 与原版 YOLO-World v2-l `YOLOWorldPAFPN` 的逐代码对比。审计对象是当前目录中的代码快照，不把设计草案、旧实验版本或 checkpoint 文件大小当成架构事实。

## 结论先行

- 本次正确的原版基线是 **YOLO-World v2-l 的 `YOLOWorldPAFPN`**，不是带 `ImagePoolingAttentionModule` 的 `YOLOWorldDualPAFPN`。
- Tessera-PAN 保留三尺度 PAN 的“上采样融合 → 下采样聚合”骨架，但计算图并不完全相同：它新增两个串行 CMB、四个扩展后的 VLG-CSP、一个 TIA，并让 bottom-up 使用 TIA 增强后的局部文本分支。
- 两者共享的已解析配置相同：`in/out_channels=[256,512,512]`、`guide_channels=512`、`embed_channels=[128,256,256]`、`num_heads=[4,8,8]`、`num_csp_blocks=3`、`deepen_factor=widen_factor=1.0`。
- Neck 可学习标量从 **21,042,844** 增加到 **29,288,453**，净增 **8,245,609（+39.18%）**。旧文档中的“240/355 个参数”实际是 `state_dict` 张量条目数，不是参数标量数。
- 对“新建模块 + 成功载入原版共享权重 + 有限数值输入”的情况，所有新增分支在初始化时对外贡献为 0，因此初始前向与原版共享路径等价；这不代表任意已训练 Tessera checkpoint 仍与原版等价。
- CPU 实测也验证了上述性质：随机构造原版 neck，以 `strict=False` 映射载入 Tessera 后为 `115 missing / 0 unexpected`；对三层小尺寸输入，输出 `max_abs=[0.0, 0.0, 0.0]` 且逐元素完全相等。
- TIA 生成的 `enhanced_txt` **只用于 bottom-up 两个 VLG-CSP**。Neck 只返回三层图像特征；检测头收到的仍是 backbone 输出的原始 `txt_feats`。
- 当前快照的 CMB 文本门初始化是 `weight=0, bias=0`，所以门值为 `sigmoid(0)=0.5`；旧文档所写的 `weight=-10, bias=10` 已过时。

## 文档索引

| 文档 | 用途 |
|---|---|
| [neck_comparison_summary.md](./neck_comparison_summary.md) | 原版与 Tessera-PAN 的参数、拓扑、初始化、兼容性及 checkpoint 口径对比 |
| [tessera_pan_architecture.md](./tessera_pan_architecture.md) | 当前实现的逐算子架构说明、张量形状、公式、参数公式与训练行为 |
| [tessera_pan_flowchart.md](./tessera_pan_flowchart.md) | 分层 Mermaid 流程图集：端到端、PAN 主干、CMB、VLG-CSP、MaxSigmoid、ToA-SAG、TIA、初始化与权重加载 |
| [checkpoint_comparison.md](./checkpoint_comparison.md) | Checkpoint 版本对比：iter_100 vs iter_500 训练进度差异 |
| [weight_size_explained.md](./weight_size_explained.md) | ⭐ **权重文件大小增长原因详解**：为何 checkpoint 从 422 MB 增长到 874 MB |

## 审计依据

| 对象 | 文件 |
|---|---|
| Tessera-PAN 实现 | [`../maeovd/models/necks/tessera_pan.py`](../maeovd/models/necks/tessera_pan.py) |
| Tessera 当前解析配置 | [`../configs/tessera_pan_lvis_small_finetune.py`](../configs/tessera_pan_lvis_small_finetune.py) |
| 当前检测器调用链 | [`../yolo_world/models/detectors/yolo_world.py`](../yolo_world/models/detectors/yolo_world.py) |
| 原版 YOLO-World neck | [`../../../code/YOLO-World/yolo_world/models/necks/yolo_world_pafpn.py`](../../../code/YOLO-World/yolo_world/models/necks/yolo_world_pafpn.py) |
| 原版视觉语言算子 | [`../../../code/YOLO-World/yolo_world/models/layers/yolo_bricks.py`](../../../code/YOLO-World/yolo_world/models/layers/yolo_bricks.py) |
| 原版 v2-l 配置 | [`../../../code/YOLO-World/configs/pretrain/yolo_world_v2_l_vlpan_bn_2e-3_100e_4x8gpus_obj365v1_goldg_train_lvis_minival.py`](../../../code/YOLO-World/configs/pretrain/yolo_world_v2_l_vlpan_bn_2e-3_100e_4x8gpus_obj365v1_goldg_train_lvis_minival.py) |
| YOLOv8-l 继承参数 | [`../../../code/YOLO-World/third_party/mmyolo/configs/yolov8/yolov8_l_syncbn_fast_8xb16-500e_coco.py`](../../../code/YOLO-World/third_party/mmyolo/configs/yolov8/yolov8_l_syncbn_fast_8xb16-500e_coco.py) |

## 计数口径

- **可学习标量**：`sum(p.numel() for p in module.parameters())` 对应的理论值。
- **参数张量数**：`named_parameters()` 中张量的数量。
- **state 条目数**：`state_dict()` 的键数，包含 BN 的 `running_mean`、`running_var` 和 `num_batches_tracked`。
- **state 元素数**：所有 state 张量的元素总数。
- **checkpoint 文件大小**：还可能包含优化器状态、配置、消息中心和元数据，不能直接当作模型参数显存。

审计日期：2026-09-26。
