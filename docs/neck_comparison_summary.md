# YOLO-World v2-l 与 Tessera-PAN Neck 完整对比

## 1. 对比范围与基线判定

本报告比较以下两个当前代码对象：

1. 原版 YOLO-World v2-l 配置实例化出的 `YOLOWorldPAFPN`。
2. `MAE-OVD_TesseraVersion` 当前配置实例化出的 `TesseraPAN`。

原版 v2-l 配置明确写的是 `type='YOLOWorldPAFPN'`，而不是 `YOLOWorldDualPAFPN`。因此：

- 原版 v2-l baseline 没有 `text_enhancer`，也没有 `ImagePoolingAttentionModule`。
- Tessera 的 TIA 对本基线而言是新增步骤，不是对 baseline 中已有模块的一对一替换。
- `_KEY_REMAP` 中的 `text_enhancer -> tessera_text_anchor` 是兼容钩子的一条规则，不能反向证明 baseline 含有 `text_enhancer`。

证据位置：

- 原版配置：`workspace/code/YOLO-World/configs/pretrain/yolo_world_v2_l_vlpan_bn_2e-3_100e_4x8gpus_obj365v1_goldg_train_lvis_minival.py:21-45`
- 原版 neck：`workspace/code/YOLO-World/yolo_world/models/necks/yolo_world_pafpn.py:15-146`
- Dual 变体：同文件 `149-235`
- Tessera：`workspace/scratch/MAE-OVD_TesseraVersion/maeovd/models/necks/tessera_pan.py:517-874`

## 2. 一页结论

| 维度 | 原版 YOLO-World v2-l | Tessera-PAN | 实际变化 |
|---|---:|---:|---|
| Neck 类型 | `YOLOWorldPAFPN` | `TesseraPAN` | 替换顶层实现 |
| 三尺度 PAN 骨架 | top-down + bottom-up | top-down + bottom-up | 骨架保留 |
| 融合块 | 4 个 `MaxSigmoidCSPLayerWithTwoConv` | 4 个 `VLGCSP` | 继承原块并增加 ToA-SAG 与文本门控流 |
| PAN 前跨尺度交互 | 无 | 2 个串行 CMB | 新增 |
| top-down 后文本增强 | 无 | 1 个 TIA | 新增，仅供 bottom-up 使用 |
| Head 接收的文本 | 原始 `txt_feats` | 仍是原始 `txt_feats` | 不变 |
| 可学习标量 | 21,042,844 | 29,288,453 | **+8,245,609（+39.18%）** |
| 参数张量数 | 126 | 241 | +115 |
| `state_dict` 条目数 | 240 | 355 | +115 |
| `state_dict` 元素数 | 21,064,130 | 29,309,739 | +8,245,609 |
| 约 FP32 state payload | 80.35 MiB | 111.81 MiB | +31.45 MiB |

最关键的语义变化不是简单“重命名”：

- `CMB` 在 PAN 前让相邻尺度双向交换信息。
- top-down 仍由原始文本引导。
- `TIA` 用 top-down 的三尺度视觉特征生成一个 neck 内部的 `enhanced_txt`。
- bottom-up 改由 `enhanced_txt` 引导。
- 检测头仍与原始文本做对比学习，不会直接看到 `enhanced_txt`。

## 3. 已解析配置参数对比

### 3.1 共享参数

| 参数 | 原版已解析值 | Tessera 已解析值 | 说明 |
|---|---|---|---|
| `in_channels` | `[256, 512, 512]` | `[256, 512, 512]` | P3/P4/P5 输入通道 |
| `out_channels` | `[256, 512, 512]` | `[256, 512, 512]` | P3/P4/P5 输出通道 |
| `guide_channels` | `512` | `512` | 文本 token 维度 D |
| `embed_channels` | `[128, 256, 256]` | `[128, 256, 256]` | MaxSigmoid 视觉/文本对齐维度 |
| `num_heads` | `[4, 8, 8]` | `[4, 8, 8]` | 每个尺度的 MaxSigmoid 头数 |
| `deepen_factor` | `1.0` | `1.0` | 3 个 CSP bottleneck 不缩放 |
| `widen_factor` | `1.0` | `1.0` | 通道不缩放 |
| `num_csp_blocks` | `3` | `3` | 每个融合块 3 个串联 bottleneck |
| `freeze_all` | `False` | `False` | 构造器级全冻结关闭 |
| `norm_cfg` | BN, momentum 0.03, eps 0.001 | 相同 | 继承视觉路径一致 |
| `act_cfg` | SiLU inplace | 相同 | 继承视觉路径一致 |
| `block_cfg.type` | `MaxSigmoidCSPLayerWithTwoConv` | 同样写入配置 | 语义并不相同，见下文 |

这些值来自 v2-l 对 YOLOv8-l 基础配置的合并结果；`in_channels/out_channels` 并非原版局部配置中显式重复书写，而是从 YOLOv8-l base 继承。

### 3.2 Tessera 新增参数

| 参数 | 当前值 | 作用 | 约束 |
|---|---:|---|---|
| `num_anchors` | 8 | 每个 VLG-CSP 中 ToA-SAG 的语义锚点数 K | `> 0` |
| `pool_sizes` | `(5, 3, 2)` | TIA 对 T3/T4/T5 的池化边长 | 数量必须等于尺度数且均 `> 0` |
| `tia_embed` | 256 | TIA 内部维度 E | `> 0` 且能被 TIA heads 整除 |
| `tia_num_heads` | 8 | TIA 文本自注意力头数 | `256 % 8 == 0` |
| `num_text_layers` | 1 | 每个 VLG-CSP 的 TransformerEncoder 层数 | `>= 0` |
| `txt_num_heads` | 4 | VLG 文本 Transformer 头数 | 必须整除 M=128/256 |
| `vlg_residual_mode` | `attention_gated` | 只门控 MaxSigmoid/ToA 注意力切片 | 还支持 `gated`、`additive` |
| `vlg_residual_gain` | 0.1 | `1 + gain*tanh(delta)` 的幅度 | 有限且 `> 0` |

### 3.3 `block_cfg` 的重要差别

原版会复制 `block_cfg`，补入通道、heads 等参数，然后调用 `MODELS.build(block_cfg)`；所以 `block_cfg` 真正决定融合块类型和其附加选项。

当前 Tessera 构造器虽然接收并保存 `block_cfg`，但创建融合块时直接调用 `VLGCSP(...)`，没有读取 `block_cfg.type` 或其中的其他字段。因此它目前只是配置兼容字段；修改它不会改变实际融合块。`use_einsum`、`with_scale` 等原版可经 `block_cfg` 控制的选项，在 Tessera 顶层也没有暴露，当前实际采用 `VLGCSP` 的默认值。

## 4. 前向拓扑逐步对比

| 顺序 | 原版 `YOLOWorldPAFPN` | `TesseraPAN` | 差异 |
|---:|---|---|---|
| 1 | `reduce_layers(P3,P4,P5)` | `embedding_layers(P3,P4,P5)` | 当前配置均为 Identity，仅重命名 |
| 2 | 无 | `CMB(P3,P4,text)` 后再 `CMB(P4,P5,text)` | 新增；第二个 CMB 读取第一个 CMB 已更新的 P4 |
| 3 | P5→P4→P3 top-down | 同样的 P5→P4→P3 | 融合块从 MaxSigmoid-CSP 改为 VLG-CSP |
| 4 | 无 | `enhanced_txt=TIA(txt,[T3,T4,T5])` | 新增 |
| 5 | P3→P4→P5 bottom-up，均用原始文本 | 同样 P3→P4→P5，但用 `enhanced_txt` | guide 改变 |
| 6 | `out_layers` | `head_ready_proj` | 当前配置均为 Identity，仅重命名 |
| 7 | 返回 `(O3,O4,O5)` | 返回 `(O3,O4,O5)` | 输出契约不变 |

所以准确说法是：**PAN 的尺度连接骨架相同，完整计算图不同。**

## 5. 模块名与权重根键对应

| 原版根名 | Tessera 根名 | 参数兼容程度 |
|---|---|---|
| `reduce_layers` | `embedding_layers` | 都是 Identity，无 state |
| `upsample_layers` | `up_interp` | 都是 nearest ×2，无 state |
| `downsample_layers` | `down_proj` | Conv-BN-SiLU 的共享参数可直接映射 |
| `top_down_layers` | `fuse_td_blocks` | VLG-CSP 继承的 `main_conv/blocks/final_conv/attn_block` 可映射；新增参数缺失 |
| `bottom_up_layers` | `fuse_bu_blocks` | 同上 |
| `out_layers` | `head_ready_proj` | 都是 Identity，无 state |
| `text_enhancer` | `tessera_text_anchor` | v2-l baseline 无此根；Dual 内部结构也不与 TIA 一一同名 |
| 无 | `cmb_reduce` | 全新 |

## 6. 精确参数清单

### 6.1 原版 Neck

| 子模块 | 参数张量 | state 条目 | 可学习标量 | state 元素 |
|---|---:|---:|---:|---:|
| `reduce_layers` | 0 | 0 | 0 | 0 |
| `upsample_layers` | 0 | 0 | 0 | 0 |
| `downsample_layers` | 6 | 12 | 2,950,656 | 2,952,194 |
| `top_down_layers` | 60 | 114 | 7,070,348 | 7,078,814 |
| `bottom_up_layers` | 60 | 114 | 11,021,840 | 11,033,122 |
| `out_layers` | 0 | 0 | 0 | 0 |
| **合计** | **126** | **240** | **21,042,844** | **21,064,130** |

`state 元素 - 可学习标量 = 21,286`，全部来自 38 个 BatchNorm 的 running statistics 和计数器。

### 6.2 Tessera Neck

| 子模块 | 参数张量 | state 条目 | 可学习标量 | state 元素 |
|---|---:|---:|---:|---:|
| `embedding_layers` | 0 | 0 | 0 | 0 |
| `up_interp` | 0 | 0 | 0 | 0 |
| `down_proj` | 6 | 12 | 2,950,656 | 2,952,194 |
| `fuse_td_blocks` | 96 | 150 | 9,584,414 | 9,592,880 |
| `fuse_bu_blocks` | 96 | 150 | 14,570,530 | 14,581,812 |
| `head_ready_proj` | 0 | 0 | 0 | 0 |
| `cmb_reduce` | 22 | 22 | 1,065,412 | 1,065,412 |
| `tessera_text_anchor` | 21 | 21 | 1,117,441 | 1,117,441 |
| **合计** | **241** | **355** | **29,288,453** | **29,309,739** |

Tessera 沿用相同的 38 个 BN，因此 state buffer 仍是 21,286 个元素；所有新增模块参数都属于可学习参数，没有新增 running-stat buffer。

### 6.3 净增参数按功能归因

| 新功能 | 新增可学习标量 | 占总增量 |
|---|---:|---:|
| 4 个 VLG-CSP 的 ToA-SAG | 3,677,220 | 44.60% |
| 4 个 VLG-CSP 的文本 Transformer 与门投影 | 2,385,536 | 28.93% |
| 2 个 CMB | 1,065,412 | 12.92% |
| 1 个 TIA | 1,117,441 | 13.55% |
| **合计** | **8,245,609** | **100%** |

四个融合块中，`M=256` 的块有 3 个，`M=128` 的块有 1 个。默认 `attention_gated` 模式下，每个块的新增量为：

```text
ToA-SAG(K,M,D) = K*M*D + K*M + K + 1
文本流(M,D)    = D*M + (8*M^2 + 11*M) + M^2
                = 9*M^2 + (D+11)*M

K=8, D=512:
M=256: 1,050,633 + 723,712 = 1,774,345
M=128:   525,321 + 214,400 =   739,721
总计: 3*1,774,345 + 739,721 = 6,062,756
```

若将 `vlg_residual_mode` 改成 `gated` 或 `additive`，`out_proj` 会从 `M→M` 改成 `M→2M`，每个融合块会再增加 `M²` 个参数；上表只对应当前已解析配置。

## 7. 初始化等价与第一步梯度

| 新分支 | 关键初始化 | 初始对外输出 | 第一次反传时直接有梯度的边界 | 第一次反传时被零边界挡住的内部参数 |
|---|---|---|---|---|
| ToA-SAG | `scale=0` | correction 为 0 | `scale` | `anchor_proj`、`visual_to_anchor` |
| CMB | `scale=[0,0]`；gate W/b=0 | 两输出等于输入 | 两个 `scale` | 6 个卷积与两个 gate Linear |
| VLG 文本门 | `out_proj.weight=0` | multiplier=1 | `out_proj.weight` | `txt_in`、Transformer |
| TIA | `scale=0`；`out.weight~N(0,1e-3)` | 输出等于原文本 | `scale` | `proj`、文本注意力、affinity、`out` |

因此“所有新参数从第一个反传就同时更新”是不正确的。设计采用的是**零边界分阶段打开**：边界参数先离开 0，随后其内部参数才得到非零梯度。

初始前向等价还需要以下条件：

1. 原版共享权重已成功映射到 Tessera 的继承路径。
2. 新增零边界尚未从 checkpoint 恢复为非零值。
3. 输入和中间值有限；没有 NaN/Inf 穿过 `0 * value`。
4. 比较的是同一模式、同一数值精度和同一算子实现。

所以它是**新构建实例的初始化性质**，不是任意 `iter_500.pth` 的性质。

### 7.1 运行级交叉验证

在 CPU/eval 模式下实际构造了两个 neck，将随机初始化的原版 `state_dict` 以 `strict=False` 载入 Tessera，然后向两者输入相同的 `P3/P4/P5=[16²16², 8²8², 4²4²]` 特征与 5 个文本 token。结果为：

| 验证项 | 实测结果 |
|---|---:|
| 原版 / Tessera 可学习标量 | 21,042,844 / 29,288,453 |
| 原版 / Tessera 参数张量 | 126 / 241 |
| 原版 / Tessera state 条目 | 240 / 355 |
| 非严格加载 | 115 missing / 0 unexpected |
| 三层输出最大绝对误差 | `[0.0, 0.0, 0.0]` |
| 三层 `torch.equal` | `[True, True, True]` |

115 个 missing keys 恰好对应 115 个新增参数张量；这同时交叉验证了映射范围、计数口径和初始前向等价。

## 8. 权重加载兼容性的准确边界

预钩子只重写 neck 第一层根名，并保留根名下面的其余路径。VLG-CSP 通过继承原类保留 `main_conv / blocks / final_conv / attn_block`，所以共享权重能对齐。

但是：

- 原版 checkpoint 不包含 `toa_sag`、`txt_in`、`txt_blocks`、`out_proj`、`cmb_reduce` 和 TIA 参数。
- 严格加载原版权重到完整 Tessera neck 必然报告这些 missing keys；常规迁移应使用非严格加载，并审计 missing/unexpected keys。
- `text_enhancer -> tessera_text_anchor` 只改根名。Dual 的 `projections/query/key/value/proj` 与 TIA 的 `proj/txt_q/txt_in/affinity_k/affinity_v/txt_self/out` 并不一一对应，不能据此宣称 Dual 权重可完整严格加载。
- 钩子检测“旧键与新键同时存在”的歧义并报错；直接对 neck 调用 `load_state_dict` 时还会先剥离可选的 `neck.` 前缀。

准确表述应是：**原版 v2-l 的共享 PAN/CSP 参数可自动重命名复用，Tessera 新参数保持自身初始化；并非全部参数无缺失地无缝加载。**

## 9. 训练配置中的实际参数策略

当前 `tessera_pan_lvis_small_finetune.py` 的 base LR 是 `1e-4`。`custom_keys` 按最长子串优先匹配：

- 继承的 neck 路径只匹配 `neck: lr_mult=0.0`，保持冻结。
- `cmb_reduce`、`toa_sag`、`tessera_text_anchor` 以及四个 VLG 块的 `txt_in/txt_blocks/out_proj` 匹配更长规则，使用 `lr_mult=0.01`，即调度前 LR 为 `1e-6`。
- 全局 `LinearLR` 在前 1000 iter 从 `start_factor=0.1` 线性升到 1。
- `FreezeBatchNormStatsHook` 固定所有 BN running statistics；LR=0 本身不会固定这些 buffer。
- 此快照没有注册旧文档所写的 `TesseraParamwiseWarmup`；当前 custom hooks 是 BN 审计与 Tessera 可训练性审计。

## 10. checkpoint 文件大小不能代表参数量

当前可见文件：

| 文件 | 大小 |
|---|---:|
| 原版 `yolo_world_v2_l...pth` | 441,511,396 B = 421.06 MiB |
| 当前目录 `weights/iter_500.pth` | 915,984,564 B = 873.55 MiB |

约 452.49 MiB 的文件差远大于新增 FP32 参数的 31.45 MiB。Tessera 训练 checkpoint 中还序列化了 optimizer/param groups、配置和训练元数据，而发布版原权重主要是模型 state。文件大小不能用于推出“模型参数翻倍”或“neck 多了 452 MiB”。

## 11. 对旧版说明的勘误摘要

| 旧说法 | 当前代码事实 |
|---|---|
| baseline 有 `text_enhancer` | v2-l baseline 是 `YOLOWorldPAFPN`，没有该模块 |
| 完整拓扑完全相同 | PAN 尺度骨架相同，但新增 CMB/TIA 且 bottom-up guide 改变 |
| CMB gate 初始化为 -10/+10 | 当前是 0/0，初始 gate=0.5 |
| VLG-CSP 直接对最终输出加文本 delta | 默认模式只在 `final_conv` 前乘性门控 attention slice |
| `240/355` 是参数量 | 它们是 state 条目数；可学习标量是 21,042,844/29,288,453 |
| 原权重全部无缝兼容 | 仅共享路径可映射；新参数必然缺失并保留初始化 |
| custom hook 使用 `TesseraParamwiseWarmup` | 当前快照未注册该 hook |

审计日期：2026-09-26。
