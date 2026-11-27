# Tessera-PAN 当前实现：逐算子架构说明

## 1. 文档范围

本文只描述当前快照中的实际代码：

- 实现：`maeovd/models/necks/tessera_pan.py`
- 已解析配置：`configs/tessera_pan_lvis_small_finetune.py`
- 对照：原版 YOLO-World v2-l `YOLOWorldPAFPN`

图示集中在 [tessera_pan_flowchart.md](./tessera_pan_flowchart.md)，参数差异集中在 [neck_comparison_summary.md](./neck_comparison_summary.md)。

## 2. 符号和张量契约

### 2.1 符号

| 符号 | 含义 | 当前值 |
|---|---|---:|
| B | batch size | 运行时决定 |
| L | 文本 token/类别数 | 训练常为 80，LVIS 测试可为 1203 |
| D | 原始文本维度 | 512 |
| H,W | 输入图像高宽 | 运行时决定；示例用 1280×1280 |
| K | ToA-SAG 锚点数 | 8 |
| E | TIA 内部维度 | 256 |
| M | VLG-CSP 中间通道 `out_channels*0.5` | P3 为 128，P4/P5 为 256 |

### 2.2 Neck 输入

```text
img_feats = [P3, P4, P5]
P3: [B, 256, H/8,  W/8 ]
P4: [B, 512, H/16, W/16]
P5: [B, 512, H/32, W/32]

txt_feats: [B, L, 512]
```

当输入为 1280×1280 时，空间尺寸分别是 160×160、80×80、40×40。

顶层 `forward` 在计算前检查：

- 图像层数必须等于 3。
- 每层图像必须是 `[B,C,H,W]`，通道必须匹配，空间维不能为 0。
- 文本必须是 `[B,L,D]`，`L>0` 且 `D=512`。
- 图像与文本 batch 必须相等并位于同一 device。

代码没有显式检查 dtype 一致性；dtype 不兼容时由底层 PyTorch 算子报错。

### 2.3 Neck 输出与文本边界

```text
return (O3, O4, O5)
O3: [B, 256, H/8,  W/8 ]
O4: [B, 512, H/16, W/16]
O5: [B, 512, H/32, W/32]
```

Neck 不返回文本。检测器随后把 `(O3,O4,O5)` 与 backbone 原始 `txt_feats` 一起传给 `YOLOWorldHead`。TIA 产生的 `enhanced_txt` 是 neck 内部临时值，仅引导 bottom-up。

## 3. 顶层前向：每一步的确切操作

### Step 0：验证输入

执行上述层数、rank、通道、batch、device 检查。与原版用单个 `assert len(...)` 相比，Tessera 给出了更严格、可定位的错误。

### Step 1：`embedding_layers`

三层均是 `nn.Identity()`：

```text
R3 = P3
R4 = P4
R5 = P5
```

名称对应原版 `reduce_layers`。YOLOv8-P5 的这三个 reduce layer 同样是 Identity，所以这里没有参数和数值变化。

### Step 2：两个 CMB 串行执行

第一次：

```text
(R3a, R4a) = CMB_0(R3, R4, txt_feats)
```

第二次读取第一次已更新的中间层：

```text
(R4b, R5a) = CMB_1(R4a, R5, txt_feats)
```

最终 top-down 输入是 `[R3a, R4b, R5a]`。这意味着学到非零 scale 后，P4 会先吸收 P3/P4 消息，再吸收 P4/P5 消息；两个 CMB 不是并行的。

### Step 3：top-down 路径

第一段 P5→P4：

```text
U5  = nearest_upsample_x2(R5a)                 # [B,512,H/16,W/16]
C4  = cat([U5, R4b], dim=1)                    # [B,1024,H/16,W/16]
T4  = fuse_td_blocks[0](C4, txt_feats)          # [B,512,H/16,W/16]
```

第二段 P4→P3：

```text
U4  = nearest_upsample_x2(T4)                  # [B,512,H/8,W/8]
C3  = cat([U4, R3a], dim=1)                    # [B,768,H/8,W/8]
T3  = fuse_td_blocks[1](C3, txt_feats)          # [B,256,H/8,W/8]
```

列表插入后的顺序是：

```text
inner_outs = [T3, T4, T5]
T5 = R5a
```

concat 顺序固定为“上采样特征在前、lateral 特征在后”，与原版 `upsample_feats_cat_first=True` 一致。两个 top-down VLG-CSP 都使用原始 `txt_feats`。

### Step 4：TIA 生成局部增强文本

```text
enhanced_txt = TIA(txt_feats, [T3,T4,T5])       # [B,L,512]
```

TIA 的完整内部过程见第 7 节。这个张量不替换检测器持有的 `txt_feats`。

### Step 5：bottom-up 路径

第一段 P3→P4：

```text
D3 = ConvModule(256→256, k3, stride2, pad1)(T3) # [B,256,H/16,W/16]
B4 = cat([D3, T4], dim=1)                       # [B,768,H/16,W/16]
O4 = fuse_bu_blocks[0](B4, enhanced_txt)         # [B,512,H/16,W/16]
O3 = T3
```

第二段 P4→P5：

```text
D4 = ConvModule(512→512, k3, stride2, pad1)(O4) # [B,512,H/32,W/32]
B5 = cat([D4, T5], dim=1)                       # [B,1024,H/32,W/32]
O5 = fuse_bu_blocks[1](B5, enhanced_txt)         # [B,512,H/32,W/32]
```

两个 down projection 都是 Conv2d（无 bias）→ BN → SiLU。

### Step 6：`head_ready_proj`

三层均为 Identity，直接返回：

```text
results = (O3,O4,O5)
```

## 4. 四个 VLG-CSP 实例的尺寸和参数

| 实例 | 位置 | 输入 C | 输出 O | M=O/2 | MaxSigmoid embed/heads | 输出空间 | 原版共享参数 | Tessera 新参数 | 总参数 |
|---|---|---:|---:|---:|---|---|---:|---:|---:|
| `fuse_td_blocks[0]` | P5→P4 | 1024 | 512 | 256 | 256 / 8 | H/16 | 5,576,456 | 1,774,345 | 7,350,801 |
| `fuse_td_blocks[1]` | P4→P3 | 768 | 256 | 128 | 128 / 4 | H/8 | 1,493,892 | 739,721 | 2,233,613 |
| `fuse_bu_blocks[0]` | P3→P4 | 768 | 512 | 256 | 256 / 8 | H/16 | 5,445,384 | 1,774,345 | 7,219,729 |
| `fuse_bu_blocks[1]` | P4→P5 | 1024 | 512 | 256 | 256 / 8 | H/32 | 5,576,456 | 1,774,345 | 7,350,801 |

四个实例权重互不共享。

## 5. VLG-CSP：继承路径与新增路径

`VLGCSP` 继承原版 `MaxSigmoidCSPLayerWithTwoConv`，保留以下共享子模块名：

```text
main_conv
blocks.0 / blocks.1 / blocks.2
final_conv
attn_block
```

并新增：

```text
toa_sag
txt_in
txt_blocks.0
out_proj
```

### 5.1 CSP 视觉主路径

对输入 `x:[B,C,Hs,Ws]`：

1. `main_conv`: 1×1 Conv-BN-SiLU，输出 `[B,2M,Hs,Ws]`。
2. 按通道拆成 `s0,s1`，每个 `[B,M,Hs,Ws]`。
3. `s1` 依次通过 3 个 `DarknetBottleneck`。每个 bottleneck 是两个 3×3 Conv-BN-SiLU；`add_identity=False`，所以内部不做 shortcut。
4. 得到链式切片 `b1,b2,b3`。Python generator 在 `extend` 期间逐个消费，因此后一个 block 读取前一个刚追加的输出。
5. `b3` 同时进入原版 MaxSigmoid attention 和 ToA-SAG residual。
6. 拼接 `[s0,s1,b1,b2,b3,attention_slice]`，共 `6M` 通道。
7. `final_conv`: 1×1 Conv-BN-SiLU，`6M→O`。

### 5.2 原版 MaxSigmoid attention

对视觉 `v=b3:[B,M,Hs,Ws]` 和 guide `g:[B,L,512]`：

```text
G = guide_fc(g)                              # [B,L,E]
G = reshape(G, [B,L,h,E/h])
V = embed_conv(v) 或 v                       # 当前 E=M，所以无 embed_conv
V = reshape(V, [B,h,E/h,Hs,Ws])

score[b,h,y,x,l] = dot(V[b,h,:,y,x], G[b,l,h,:])
score = max(score, dim=text_token_l)          # [B,h,Hs,Ws]
score = sigmoid(score/sqrt(E/h) + bias[h])

P = project_conv(v)                          # 3×3 Conv-BN, [B,M,Hs,Ws]
attn_base = reshape(P by heads) * score
```

这是原版 RepVL-PAN 已有路径。它在每个像素、每个 head 上选择文本 token 的最大相似度，而不是对 L 做 softmax 加权和。

### 5.3 ToA-SAG 并行 residual

```text
t_bar = mean(g, dim=L)                        # [B,512]
A     = anchor_proj(t_bar)                    # [B,K*M]
A     = reshape(A,[B,K,M])                    # K=8
Q     = visual_to_anchor(v)                   # [B,K,Hs,Ws]
Q     = softmax(Q, dim=K)
mod   = bmm(A^T, flatten(Q))                  # [B,M,Hs*Ws]
mod   = reshape(mod,[B,M,Hs,Ws])
r_toa = scale_toa * mod                       # scale_toa 初始为 0
attn  = attn_base + r_toa
```

注意：K 个 anchor 来自**所有文本 token 的均值经过一次线性展开**，不是每个类别 token 各自生成一个 anchor。软分配发生在 K 维。

单个 ToA-SAG 的参数公式：

```text
anchor_proj:       (K*M) * D                  # 无 bias
visual_to_anchor:  K*M + K                    # 1×1 Conv + bias
scale:             1
总计:              K*M*D + K*M + K + 1
```

当前 M=256 时为 1,050,633；M=128 时为 525,321；四个合计 3,677,220。

### 5.4 文本 Transformer 门控流

```text
z = txt_in(g)                                 # Linear 512→M，无 bias
z = TransformerEncoderLayer(z)                # 1 层
z_pool = max(z, dim=L)                        # [B,M]
delta = out_proj(z_pool)[:,:,None,None]
```

Transformer 配置：

- `d_model=M`
- `nhead=4`
- `dim_feedforward=2M`
- GELU
- dropout=0
- `batch_first=True`
- `norm_first=False`

默认 `attention_gated` 模式：

```text
multiplier = 1 + 0.1*tanh(delta)               # 范围 (0.9,1.1)
attention_slice = attn * multiplier            # 只门控注意力切片
y = final_conv(cat([s0,s1,b1,b2,b3,attention_slice]))
```

因此旧描述中的 `y_base + delta` 不是当前默认路径。另两个保留模式是：

```text
gated:    y = y_base * (1 + gain*tanh(delta))  # 门控整个最终输出
additive: y = y_base + delta                   # 不使用 residual_gain
```

在 `gated/additive` 中 `out_proj` 输出 O=2M 通道；默认模式输出 M 通道。

单层文本流在默认模式的参数数：

```text
txt_in                   = D*M
TransformerEncoderLayer  = 8*M^2 + 11*M
out_proj M→M             = M^2
总计                     = 9*M^2 + (D+11)*M
```

## 6. CMB：跨尺度调制桥

### 6.1 两个实例

| 实例 | `(c_a,c_b)` | `(mid_a,mid_b)` | 对齐空间 | 参数 |
|---|---|---|---|---:|
| `cmb_reduce[0]` | (256,512) | (64,128) | P4 尺度 H/16 | 409,794 |
| `cmb_reduce[1]` | (512,512) | (128,128) | P5 尺度 H/32 | 655,618 |
| **合计** | | | | **1,065,412** |

`mid_a=max(c_a/4,8)`，`mid_b=max(c_b/4,8)`。CMB 内的 6 个 1×1 Conv 都无 bias、无 BN、无激活；两个 gate Linear 有 bias。

### 6.2 对齐与双向消息

目标空间取两输入高宽逐维最小值：

```text
target_hw = (min(Ha,Hb), min(Wa,Wb))
```

不在目标空间的输入用 bilinear、`align_corners=False` 缩放。对齐后：

```text
t_bar = mean(text, dim=L)
g_a = sigmoid(gate_low(t_bar))[:, :, None, None]
g_b = sigmoid(gate_high(t_bar))[:, :, None, None]

a_mid = low_to_mid(a_small)
b_mid = high_to_mid(b_small)
ctx_a = high_to_low(b_small)
ctx_b = low_to_high(a_small)

delta_a = fuse_low(cat([a_mid*g_a, ctx_a], dim=1))
delta_b = fuse_high(cat([b_mid*g_b, ctx_b], dim=1))
```

`delta_a/delta_b` 再 bilinear 恢复各自原生空间，最后：

```text
out_a = feat_a + scale[0]*delta_a
out_b = feat_b + scale[1]*delta_b
```

只有本尺度投影 `a_mid/b_mid` 乘文本 gate；来自另一个尺度的 `ctx_a/ctx_b` 不乘 gate。文本仍可通过 gate 间接影响融合结果。

gate 的 weight 和 bias 都初始化为 0，所以未考虑 residual scale 时 `g_a=g_b=0.5`。真正保证初始恒等的是 `scale=[0,0]`，不是关闭 gate。

## 7. TIA：文本-图像亲和聚合

### 7.1 视觉 token 化

三个输入先分别用无 BN、无激活的 1×1 ConvModule 投到 E=256：

| 输入 | 投影 | AdaptiveMaxPool | token 数 |
|---|---|---|---:|
| T3 `[B,256,H/8,W/8]` | 256→256 | 5×5 | 25 |
| T4 `[B,512,H/16,W/16]` | 512→256 | 3×3 | 9 |
| T5 `[B,512,H/32,W/32]` | 512→256 | 2×2 | 4 |

flatten 空间维并 concat：

```text
v_tokens: [B,25+9+4,256] = [B,38,256]
```

### 7.2 文本自注意力

```text
q_txt = txt_q(text)                            # [B,L,256]
k_txt = q_txt                                  # Q/K 共享输入投影结果
v_txt = txt_in(text)                           # [B,L,256]
txt_enhanced = MultiheadAttention(
    q_txt, k_txt, v_txt, heads=8, dropout=0)
```

这里没有额外的外部 residual、LayerNorm 或 FFN；使用的是 `nn.MultiheadAttention` 自身的 QKV/out projection。

### 7.3 跨模态 affinity

```text
k_v = affinity_k(v_tokens)                     # [B,38,256]
v_v = affinity_v(v_tokens)                     # [B,38,256]
v_msg = scaled_dot_product_attention(
    txt_enhanced.unsqueeze(1),
    k_v.unsqueeze(1),
    v_v.unsqueeze(1)
).squeeze(1)                                   # [B,L,256]
delta = out(v_msg)                             # [B,L,512]
enhanced_txt = text + scale_tia*delta
```

一个容易误读的细节：`tia_num_heads=8` 只用于前面的文本 `MultiheadAttention`。跨模态 `scaled_dot_product_attention` 通过 `unsqueeze(1)` 形成一个逻辑 head，代码没有把 256 拆成 8 个 head。

TIA 无 attention mask；padding 文本 token 若存在，会参与文本自注意力和后续 affinity。

### 7.4 TIA 参数

| 组件 | 参数 |
|---|---:|
| 三个视觉 1×1 Conv+bias | 328,448 |
| `txt_q` + `txt_in` | 262,656 |
| `affinity_k` + `affinity_v` | 131,584 |
| 8-head `txt_self` | 263,168 |
| `out` | 131,584 |
| `scale` | 1 |
| **合计** | **1,117,441** |

## 8. 初始化、等价性与梯度开启顺序

### 8.1 初始前向

| 边界 | 初值 | 初始效果 |
|---|---:|---|
| 每个 ToA-SAG `scale` | 0 | ToA correction=0 |
| 每个 CMB 两元素 `scale` | [0,0] | 两个输出均等于输入 |
| 每个 VLG `out_proj.weight` | 0 | 默认 text multiplier=1 |
| TIA `scale` | 0 | `enhanced_txt=txt_feats` |

共享 CSP/MaxSigmoid/下采样权重若从原版 checkpoint 正确恢复，则新增路径不会改变初始前向。

这一点已通过实际前向交叉验证：随机原版共享权重经预钩子映射后，加载结果为 `115 missing / 0 unexpected`；三层输出的最大绝对误差均为 0，`torch.equal` 均为 `True`。该实测使用 eval 模式、有限随机输入和相同数值精度，不放宽上述成立条件。

### 8.2 第一轮反传并非所有新参数都激活

若损失对输出梯度非零且分支内部值非零：

1. ToA-SAG 的 `scale` 先有梯度；`anchor_proj/visual_to_anchor` 因乘 0 暂无梯度。
2. CMB 的两个 `scale` 先有梯度；内部卷积和 gate 因乘 0 暂无梯度。
3. VLG 的 `out_proj` 先有梯度；`txt_in/Transformer` 因零 `out_proj` 暂无梯度。
4. TIA 的 `scale` 先有梯度；TIA 内部因乘 0 暂无梯度。

边界参数离开 0 后，后续反传才进入内部。该行为与当前实现中的 `TesseraTrainabilityHook` 终局审计相配：它检查整个训练期间是否见过非零有限梯度以及参数是否最终改变，而不是要求每个参数在第一个 iteration 就变化。

## 9. 参数量总览

| 指标 | 原版 | Tessera | 差值 |
|---|---:|---:|---:|
| 可学习标量 | 21,042,844 | 29,288,453 | +8,245,609 |
| 参数张量 | 126 | 241 | +115 |
| state 条目 | 240 | 355 | +115 |
| state 元素 | 21,064,130 | 29,309,739 | +8,245,609 |
| 约 FP32 state payload | 80.35 MiB | 111.81 MiB | +31.45 MiB |

新增 8,245,609 个参数由：VLG-CSP 新路径 6,062,756，CMB 1,065,412，TIA 1,117,441 组成。

## 10. 计算与显存热点

参数增加不是唯一成本：

- 原版 MaxSigmoid attention 已包含大约与 `Hs*Ws*L` 成正比的视觉-文本相似度。
- 每个 VLG-CSP 额外运行一层文本 self-attention，复杂度约为 `O(B*L²*M)`；四个块独立执行四次。
- TIA 再运行一次 8-head 文本 self-attention，复杂度约为 `O(B*L²*256)`。
- 因而 LVIS 测试 `L=1203` 时，新增的五次二次文本注意力可能比 `L=80` 训练时昂贵得多；参数量表无法体现这部分激活显存。
- TIA 的跨模态部分把视觉 token 固定到 38 个，复杂度约为 `O(B*L*38*256)`，对图像分辨率不直接二次增长。
- ToA-SAG 在四个融合分辨率上计算 K=8 的空间 affinity；其空间成本约随 `K*Hs*Ws*M` 增长。
- CMB 会执行两次跨尺度对齐、六个 1×1 projection/fusion 以及恢复原尺寸的 bilinear 插值。

如果部署面向大类别词表，应单独 profile `L=1203` 的峰值显存和延迟，不能只依据 31.45 MiB 的静态参数增量判断成本。

## 11. Checkpoint 映射

根键映射为：

```text
reduce_layers      → embedding_layers
upsample_layers    → up_interp
downsample_layers  → down_proj
top_down_layers    → fuse_td_blocks
bottom_up_layers   → fuse_bu_blocks
out_layers         → head_ready_proj
text_enhancer      → tessera_text_anchor
```

预钩子只改根名；共享内部名字由继承关系保证。新参数无法从原版产生，需保持初始化并以非严格方式加载。若同一 state 同时包含映射前后两个键，代码会把它视为歧义并报错。直接调用 neck 的 `load_state_dict` 时，可接受带或不带 `neck.` 前缀。

## 12. 当前训练配置行为

当前已解析配置不是“全 neck 微调”：

- base LR=`1e-4`。
- 继承的 neck 参数匹配 `neck: lr_mult=0`。
- CMB、ToA-SAG、TIA、VLG 的 `txt_in/txt_blocks/out_proj` 匹配更长 custom key，`lr_mult=0.01`，即调度前 LR=`1e-6`。
- 全局 `LinearLR` 前 1000 iter 从 0.1 倍升到 1 倍。
- BN running stats 由 `FreezeBatchNormStatsHook` 每 iter 强制保持 eval 并在结束时审计。
- `TesseraTrainabilityHook` 追踪 ToA-SAG 16 个参数张量、CMB 22 个、VLG 文本流 56 个、TIA 21 个，共 115 个新增参数张量。

当前 custom hooks 中没有 `TesseraParamwiseWarmup`。源代码注释提到它是历史训练方案说明，不代表本配置实际注册了该 hook。

## 13. 实现层面的重要限制与解读

1. **`block_cfg` 当前不生效**：顶层始终构造 `VLGCSP`。
2. **增强文本不会离开 neck**：head 使用原始文本。
3. **TIA 跨模态注意力实际为单逻辑 head**：8 heads 只用于文本 self-attention。
4. **ToA anchor 来自文本均值**：不是每个类别一个 anchor。
5. **CMB 的跨尺度 context 未被文本 gate 直接相乘**：gate 只作用于本尺度分支。
6. **初始恒等依赖零边界仍为 0**：加载训练后 checkpoint 后不成立。
7. **“drop-in”应限定为当前三层、in=out 的 v2-l 配置**：构造器接受更一般列表，但当前连线与 Identity embedding 对通道组合有隐含假设，不能仅凭类型签名保证任意 YOLO neck 配置都兼容。

## 14. 代码索引

| 内容 | 位置 |
|---|---|
| 输入验证 | `tessera_pan.py:53-84, 771-789` |
| ToA-SAG | `tessera_pan.py:90-147` |
| CMB | `tessera_pan.py:153-236` |
| VLG-CSP | `tessera_pan.py:247-407` |
| TIA | `tessera_pan.py:413-510` |
| 顶层构造 | `tessera_pan.py:569-752` |
| 顶层 forward | `tessera_pan.py:771-828` |
| checkpoint remap | `tessera_pan.py:536-567, 836-874` |
| 原版 PAFPN | `yolo_world_pafpn.py:15-146` |
| 原版 MaxSigmoid block | `yolo_bricks.py:16-97, 257-309` |
| 检测器传参边界 | `yolo_world/models/detectors/yolo_world.py:544-577` |

审计日期：2026-09-26。
